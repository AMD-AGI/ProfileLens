# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Observe PyTorch worker launches and map profiling windows to ROCTx counter ranges."""

from __future__ import annotations

import atexit
import builtins
import ctypes
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import sys
import threading
import types
import time
from functools import lru_cache


def _worker_helper(name: str):
    """Resolve helpers relative to this shim to avoid name collisions on sys.path."""
    directory = os.path.dirname(os.path.realpath(__file__))
    spec = importlib.util.spec_from_file_location(name, os.path.join(directory, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_graph = _worker_helper("_pl_graph")
_worker_dtype = lru_cache(maxsize=128)(_worker_helper("_pl_types").normalize_compute_dtype)

_FINALIZED_PID: int | None = None
_FINALIZING_PID: int | None = None

def _profilelens_force_rocprof_finalize() -> None:
    """Flush native exit handlers once, preserving Python's real exit status."""
    global _FINALIZED_PID, _FINALIZING_PID
    if _FINALIZED_PID == os.getpid():
        return
    _FINALIZED_PID = _FINALIZING_PID = os.getpid()
    _write_audit_now()
    _write_dtype_sidecar()
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=False)
        libc.__cxa_finalize.argtypes = [ctypes.c_void_p]
        libc.__cxa_finalize.restype = None
        libc.__cxa_finalize(None)
    except Exception:
        pass
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    _FINALIZING_PID = None


class _ForkFinalizerToken:
    pass


_FORK_FINALIZER_TOKEN = _ForkFinalizerToken()


def _after_fork_finalize_hook(_token) -> None:
    """Reinstall finalizers after multiprocessing clears inherited exit callbacks."""
    from multiprocessing import util

    atexit.register(_profilelens_force_rocprof_finalize)
    # os._exit bypasses atexit, so register a multiprocessing finalizer as well.
    util.Finalize(None, _profilelens_force_rocprof_finalize, exitpriority=-100)


def _install_finalize_hook() -> None:
    mode = os.environ.get("PROFILELENS_ROCPROF_FINALIZE")
    if not _is_phase2() or mode not in {"1", "fork"}:
        return
    if getattr(sys, "_profilelens_finalize_installed", False):
        return
    sys._profilelens_finalize_installed = True  # type: ignore[attr-defined]
    # Forked workers can bypass libc exit handlers.
    if mode == "1":
        atexit.register(_profilelens_force_rocprof_finalize)
    from multiprocessing import util

    util.register_after_fork(_FORK_FINALIZER_TOKEN, _after_fork_finalize_hook)


def _stop_resource_tracker(timeout: float = 5.0) -> "str | None":
    """Stop the resource tracker before ROCprofiler-SDK 1.4.1 waits for child processes."""
    module = sys.modules.get("multiprocessing.resource_tracker")
    tracker = getattr(module, "_resource_tracker", None)
    pid = getattr(tracker, "_pid", None)
    if tracker is None or pid is None:
        return None
    try:
        fd = getattr(tracker, "_fd", None)
        if fd is not None:
            os.close(fd)
            tracker._fd = None
    except OSError:
        pass
    outcome = "exited"
    deadline = time.monotonic() + timeout
    try:
        while True:
            done, _status = os.waitpid(pid, os.WNOHANG)
            if done:
                break
            if time.monotonic() >= deadline:
                import signal

                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                outcome = "killed"
                break
            time.sleep(0.02)
    except (ChildProcessError, ProcessLookupError):
        outcome = "gone"
    except OSError:
        outcome = "error"
    try:
        tracker._pid = None
    except Exception:
        pass
    _AUDIT["resource_tracker_stopped"] = outcome  # type: ignore[assignment]
    _write_audit_now()
    return outcome


def _install_exit_hygiene() -> None:
    if not _is_phase2() or getattr(sys, "_profilelens_exit_hygiene_installed", False):
        return
    sys._profilelens_exit_hygiene_installed = True  # type: ignore[attr-defined]
    # Exit callbacks run in reverse registration order, before native SDK shutdown.
    atexit.register(_stop_resource_tracker)


_AUDIT: dict[str, int] = {
    "torch_profiler_start": 0,
    "torch_profiler_stop": 0,
    "torch_cuda_profiler_start": 0,
    "torch_cuda_profiler_stop": 0,
    "roctx_resume": 0,
    "roctx_pause": 0,
}


_TRACE_PATHS: list[str] = []
_TRACE_EXPORTS: list[dict] = []

_GRAPH_PLAN_STATS = {"hit": 0, "miss": 0, "mismatch": 0}


def _rank_environment() -> dict:
    names = ("RANK", "LOCAL_RANK")
    return {key: os.environ[key] for key in names if key in os.environ}


_START_TICKS: dict = {}


def _start_ticks(pid: int) -> "int | None":
    """Read the process start time in ticks from field 22 of /proc/<pid>/stat."""
    try:
        with open(f"/proc/{pid}/stat") as stream:
            return int(stream.read().rsplit(")", 1)[-1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def _own_start_ticks() -> "int | None":
    pid = os.getpid()
    if pid not in _START_TICKS:
        _START_TICKS.clear()
        _START_TICKS[pid] = _start_ticks(pid)
    return _START_TICKS[pid]


def _write_audit_now() -> None:
    audit_dir = os.environ.get("PROFILELENS_AUDIT_DIR")
    if not audit_dir:
        return
    try:
        globals().get("_check_exit_request", lambda: None)()
        path = os.path.join(audit_dir, f"{os.getpid()}.json")
        payload = {
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "start_ticks": _own_start_ticks(),
            "process": {"executable": sys.executable, "torch_imported": "torch" in sys.modules},
            "environment_hints": _rank_environment(),
            "trace_paths": list(_TRACE_PATHS),
            "trace_exports": list(_TRACE_EXPORTS),
            "region_paths": dict(_REGION_PATHS),
            "graph_plan_stats": dict(_GRAPH_PLAN_STATS),
            **({"kineto": dict(_KINETO_AUDIT), "roi_regions": [dict(region) for region in _ROI_REGIONS]}
               if _kineto_off() else {}),
            **({"observer": {"mode": "observe_only" if _OBSERVE_ONLY else "standalone",
                             "run_id": os.environ.get("PROFILELENS_OBSERVER_RUN_ID"),
                             "export_dir": os.environ.get("PROFILELENS_EXPORT_DIR"),
                             "export_records": int(_OBSERVER_STATE.get("exports") or 0)
                             if _OBSERVER_STATE.get("pid") == os.getpid() else 0}}
               if _OBSERVER_MODE else {}),
            "sitecustomize": {
                "loaded_as": __name__,
                "primary": getattr(sys.modules.get("sitecustomize"), "__file__", None),
                "chained": list(globals().get("_SITE_CHAIN", ())),
            },
            **_AUDIT,
        }
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, path)
    except Exception:
        pass


def _is_phase2() -> bool:
    return os.environ.get("PROFILELENS_PHASE2") == "1"


# Standalone tracing requests shapes. External callers retain their profiler settings.
_TRACE_OBSERVER = None if _is_phase2() else os.environ.get("PROFILELENS_TRACE_OBSERVER")
_OBSERVE_ONLY = _TRACE_OBSERVER == "1"
_OBSERVER_MODE = _OBSERVE_ONLY or _TRACE_OBSERVER == "standalone"


def _kineto_off() -> bool:
    """Use profiler start and stop as counter boundaries without starting Kineto."""
    return os.environ.get("PROFILELENS_KINETO") == "off" and _is_phase2()


_KINETO_AUDIT = {"mode": "off", "backend_calls": 0, "suppressed_starts": 0, "suppressed_stops": 0}
_ROI_REGIONS: list[dict] = []


_ROCTX_LIB: ctypes.CDLL | None = None
_ROCTX_LOAD_TRIED = False
# A missing key means the control call did not complete.
_ROCTX_RESULT: dict = {}


def _load_roctx_lib() -> ctypes.CDLL | None:
    """Use only the selected SDK's ROCTx library when its path is set."""
    global _ROCTX_LIB, _ROCTX_LOAD_TRIED
    if _ROCTX_LOAD_TRIED:
        return _ROCTX_LIB
    _ROCTX_LOAD_TRIED = True

    override = os.environ.get("PROFILELENS_ROCTX_LIB")
    candidates = [override] if override else ["librocprofiler-sdk-roctx.so", "librocprofiler-sdk-roctx.so.1"]

    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
        except OSError as error:
            if override:
                _AUDIT["roctx_library_refused"] = f"{path}: {error}"  # type: ignore[assignment]
            continue
        try:
            lib.roctxProfilerResume.argtypes = [ctypes.c_uint64]
            lib.roctxProfilerResume.restype = ctypes.c_int
            lib.roctxProfilerPause.argtypes = [ctypes.c_uint64]
            lib.roctxProfilerPause.restype = ctypes.c_int
        except AttributeError as error:
            if override:
                _AUDIT["roctx_library_refused"] = f"{path}: {error}"  # type: ignore[assignment]
            continue
        try:
            lib.roctxRangePushA.argtypes = [ctypes.c_char_p]
            lib.roctxRangePushA.restype = ctypes.c_int
            lib.roctxRangePop.argtypes = []
            lib.roctxRangePop.restype = ctypes.c_int
        except AttributeError:
            pass
        _ROCTX_LIB = lib
        return _ROCTX_LIB

    return None


def _emit_roctx(op: str) -> None:
    if _OBSERVER_MODE:
        return
    lib = _load_roctx_lib()
    if lib is None:
        return
    try:
        if op == "resume":
            result = lib.roctxProfilerResume(ctypes.c_uint64(0))
            _AUDIT["roctx_resume"] += 1
            _ROCTX_RESULT[op] = result if type(result) is int else None
        elif op == "pause":
            result = lib.roctxProfilerPause(ctypes.c_uint64(0))
            _AUDIT["roctx_pause"] += 1
            _ROCTX_RESULT[op] = result if type(result) is int else None
    except Exception:
        pass
    _write_audit_now()


_ROCTX_SESSION = [-1]
_REGION_PATHS: dict[str, str] = {}
_PROFILER_RANGE_TLS = threading.local()
# Launch markers are enabled while any thread has an open counter range.
_OPEN_REGIONS = [0]


def _next_region(profile) -> str:
    _ROCTX_SESSION[0] += 1
    profile._profilelens_region_name = f"pl_region_{_ROCTX_SESSION[0]}"
    return profile._profilelens_region_name


def _region_armed() -> bool:
    """Gate server profiling on the caller's arm file to exclude startup sessions."""
    path = os.environ.get("PROFILELENS_ARM_FILE")
    return not path or os.path.exists(path)


def _markers_wanted() -> bool:
    return _is_phase2() and _OPEN_REGIONS[0] > 0


def _roctx_range_push(name: str) -> bool:
    lib = _load_roctx_lib()
    if lib is None:
        return False
    try:
        # ROCTx returns zero for a successful push at the outermost level.
        return int(lib.roctxRangePushA(name.encode())) >= 0
    except Exception:
        return False


def _roctx_range_pop() -> None:
    lib = _load_roctx_lib()
    if lib is None:
        return
    try:
        lib.roctxRangePop()
    except Exception:
        pass


def _profiler_region_push(name: str) -> bool:
    """Open one outer profiler range and coalesce nested trigger APIs."""
    depth = int(getattr(_PROFILER_RANGE_TLS, "depth", 0))
    if depth:
        _PROFILER_RANGE_TLS.depth = depth + 1
        return False
    opened = _roctx_range_push(name)
    if opened:
        _PROFILER_RANGE_TLS.depth = 1
        _OPEN_REGIONS[0] += 1
    return opened


def _profiler_region_pop(opened: bool, pause: bool = True) -> bool:
    """Return whether the outermost range closed. The caller can defer the pause for auditing."""
    depth = int(getattr(_PROFILER_RANGE_TLS, "depth", 0))
    if depth:
        _PROFILER_RANGE_TLS.depth = depth - 1
    if opened:
        _roctx_range_pop()
        _OPEN_REGIONS[0] = max(0, _OPEN_REGIONS[0] - 1)
    due = opened and depth == 1
    if due and pause:
        _emit_roctx("pause")
    return due


_NOT_A_CONTAINER = frozenset((int, float, bool, str, bytes, type(None)))


def _iter_tensor_values(values, seen_containers=None):  # type: ignore[no-untyped-def]
    """Walk tensor arguments in order, skipping cycles but preserving repeated operands."""
    # Avoid recursive generators and per-tensor calls that inflate Python stack traces.
    leaves: list = []
    on_path = set(seen_containers) if seen_containers else None
    stack = None
    iterator, container_id = iter(values), None
    while True:
        descended = False
        for value in iterator:
            try:
                [*value.shape]
            except Exception:
                pass
            else:
                leaves += (value,)
                continue
            kind = type(value)
            if kind in _NOT_A_CONTAINER:
                continue
            if kind is dict:
                nested = value.values()
            elif kind is list or kind is tuple:
                nested = value
            elif isinstance(value, dict):
                nested = value.values()
            elif isinstance(value, (list, tuple)):
                nested = value
            else:
                continue
            nested_id = id(value)
            if on_path is None:
                on_path = set()
            elif nested_id in on_path:
                continue
            on_path.add(nested_id)
            if stack is None:
                stack = []
            stack.append((iterator, container_id))
            iterator, container_id = iter(nested), nested_id
            descended = True
            break
        if descended:
            continue
        if container_id is not None:
            on_path.discard(container_id)
        if not stack:
            return leaves
        iterator, container_id = stack.pop()


def _tensor_summary(values) -> tuple:
    """Collect dtype counts, a launch signature and ordered tensor shapes in one traversal."""
    dtypes: dict = {}
    parts: list = []
    shapes: list = []
    for v in _iter_tensor_values(values):
        try:
            dt = _worker_dtype(str(v.dtype))
        except Exception:
            dt = None
        if dt is not None:
            if dt in dtypes:
                dtypes[dt] += 1
            else:
                dtypes[dt] = 1
        try:
            dims = [int(d) for d in v.shape]
        except Exception:
            continue
        shapes += (dims,)
        # An empty shape is a scalar. A zero-sized dimension is a distinct shape.
        parts += ("x".join(map(str, dims)) if dims else "scalar",)
    return dtypes, "-".join(parts), shapes


def _shape_signature_from_values(values) -> str:
    parts: list[str] = []
    for v in _iter_tensor_values(values):
        try:
            shp = list(v.shape)
        except Exception:
            continue
        parts.append("x".join(str(int(d)) for d in shp) if shp else "scalar")
    return "-".join(parts)


def _emit_shape_marker(stem: str, sig: str) -> None:
    if not (sig and _markers_wanted()):
        return
    name = f"pl_shape_{stem}__{sig}"
    if _roctx_range_push(name):
        _roctx_range_pop()


def _kernel_symbol_key(name: str) -> str:
    """Create a marker-safe key for the exact GPU symbol."""
    name = (name or "").strip()
    if name.startswith("void "):
        name = name[5:]
    if not name:
        return ""
    return hashlib.sha1(
        name.encode("utf-8", errors="replace"), usedforsecurity=False
    ).hexdigest()[:20]


def _emit_graph_shape_marker(kernel_key: str, sig: str) -> None:
    if not (kernel_key and sig and _markers_wanted()):
        return
    if _roctx_range_push(f"pl_graph_shape_{kernel_key}__{sig}"):
        _roctx_range_pop()


def _synchronize_torch_device(device_name: "str | None") -> bool:
    if not device_name:
        return False
    torch_module = sys.modules.get("torch")
    if torch_module is None:
        return False
    device_module = getattr(torch_module, device_name, None)
    synchronize = getattr(device_module, "synchronize", None)
    if not callable(synchronize):
        return False
    synchronize()
    return True


def _synchronize_profiler_device(profile) -> bool:
    inner = getattr(profile, "profiler", None)
    device_name = (
        getattr(profile, "use_device", None)
        or getattr(inner, "use_device", None)
    )
    return _synchronize_torch_device(device_name)


def _worker_rank_hint() -> dict:
    """Prefer the serving worker's rank over a frontend profiler's local rank."""
    fallback = None
    try:
        frame, depth = sys._getframe(1), 0
        while frame is not None and depth < 40:
            owner = frame.f_locals.get("self")
            held = getattr(owner, "__dict__", None) if owner is not None else None
            if isinstance(held, dict):
                for attribute in ("tp_rank", "rank"):
                    if type(held.get(attribute)) is int:
                        return {"rank": held[attribute], "source": f"{type(owner).__name__}.{attribute}"}
                if (fallback is None and type(held.get("local_rank")) is int
                        and "profiler" not in type(owner).__name__.lower()):
                    fallback = {"rank": held["local_rank"], "source": f"{type(owner).__name__}.local_rank"}
            frame, depth = frame.f_back, depth + 1
    except Exception:
        pass
    if fallback is not None:
        return fallback
    for name in ("RANK", "LOCAL_RANK"):
        value = os.environ.get(name, "")
        if value.isdigit():
            return {"rank": int(value), "source": f"environment {name}"}
    return {"rank": None, "source": None}


def _synchronize_roi_device(profile) -> bool:
    """Drain the active device before closing the measured range."""
    if _synchronize_profiler_device(profile):
        return True
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    if cuda is not None and cuda.is_initialized():
        cuda.synchronize()
        return True
    return False


def _native_profiler_enabled():
    """Return None when PyTorch cannot report the backend state."""
    try:
        return bool(sys.modules["torch"].autograd._profiler_enabled())
    except Exception:
        return None


def _roi_open(profile) -> None:
    """Open a counter range without starting Kineto."""
    _KINETO_AUDIT["suppressed_starts"] += 1
    _AUDIT["torch_profiler_start"] += 1
    if getattr(profile, "_profilelens_region_active", False):
        _write_audit_now()
        return
    if not _region_armed():
        profile._profilelens_unarmed = True
        _AUDIT["unarmed_profiler_sessions"] = int(_AUDIT.get("unarmed_profiler_sessions", 0)) + 1
        _write_audit_now()
        return
    profile._profilelens_unarmed = False
    name = _next_region(profile)
    rank = _worker_rank_hint()
    drained = False
    try:
        # Drain queued work before opening the measured interval.
        drained = _synchronize_roi_device(profile)
    except Exception:
        pass
    if not getattr(_PROFILER_RANGE_TLS, "depth", 0):
        _emit_roctx("resume")
    profile._profilelens_region_open = _profiler_region_push(name)
    profile._profilelens_region_active = True
    _ROI_REGIONS.append({
        "name": name, "pid": os.getpid(), "thread": threading.get_ident(),
        "opened": bool(profile._profilelens_region_open), "opened_unix_ns": time.time_ns(),
        "closed_unix_ns": None, "rank": rank["rank"], "rank_source": rank["source"],
        "device_synchronized_at_open": bool(drained),
        "profiler_enabled_at_open": _native_profiler_enabled(),
    })
    _write_audit_now()


def _roi_close(profile) -> None:
    _KINETO_AUDIT["suppressed_stops"] += 1
    _AUDIT["torch_profiler_stop"] += 1
    if not getattr(profile, "_profilelens_region_active", False):
        _write_audit_now()
        return
    sync_error = None
    synchronized = False
    try:
        synchronized = _synchronize_roi_device(profile)
    except BaseException as exc:  # noqa: BLE001 - close the region before raising
        sync_error = exc
    # Record the closed range before the pause call can block.
    pause_due = _profiler_region_pop(bool(getattr(profile, "_profilelens_region_open", False)), pause=False)
    profile._profilelens_region_open = False
    profile._profilelens_region_active = False
    name = getattr(profile, "_profilelens_region_name", None)
    closed = []
    for region in _ROI_REGIONS:
        if region["name"] == name and region["closed_unix_ns"] is None:
            region.update(closed_unix_ns=time.time_ns(), device_synchronized=bool(synchronized),
                          profiler_enabled_at_close=_native_profiler_enabled(),
                          closed_on_opening_thread=region["thread"] == threading.get_ident())
            closed.append(region)
    _write_audit_now()
    if pause_due:
        _roi_terminal_pause(closed)
    # Counter-only windows have no trace export to flush these observations.
    _write_dtype_sidecar()
    if sync_error is not None:
        raise sync_error


def _roi_terminal_pause(regions: list) -> None:
    """Persist the request before calling pause so a hung call leaves evidence."""
    record: dict = {"status": "requested", "requested_unix_ns": time.time_ns(), "returned_unix_ns": None,
                    "result": None, "thread": threading.get_ident()}
    for region in regions:
        region["terminal_pause"] = record
    _write_audit_now()
    issued = int(_AUDIT["roctx_pause"])
    _ROCTX_RESULT.pop("pause", None)
    _emit_roctx("pause")
    record["returned_unix_ns"] = time.time_ns()
    if int(_AUDIT["roctx_pause"]) == issued:
        record.update(status="failed", reason="the ROCTx pause call was not made (no ROCTx library) or raised")
    else:
        record["result"] = _ROCTX_RESULT.get("pause")
        if record["result"] != 0 or type(record["result"]) is not int:
            # The ROCTx ABI reports success as integer zero.
            record.update(status="failed", reason=f"roctxProfilerPause returned {record['result']!r}, not 0")
        else:
            record["status"] = "paused"
    _write_audit_now()


def _kineto_backend_guard(name: str, original):  # type: ignore[no-untyped-def]
    def _refused(*args, **kwargs):  # type: ignore[no-untyped-def]
        _KINETO_AUDIT["backend_calls"] += 1
        _write_audit_now()
        raise RuntimeError("ProfileLens counter-only run: Kineto must not start")

    _refused._profilelens_kineto_guard = name  # type: ignore[attr-defined]
    _refused.__wrapped__ = original  # type: ignore[attr-defined]
    return _refused


def _patch_kineto_backend_guard() -> bool:
    """Count and reject Kineto backend calls during counter collection."""
    if not _kineto_off():
        return True
    guarded = False
    for module_name in ("torch.autograd", "torch.autograd.profiler", "torch.autograd.profiler_legacy"):
        module = sys.modules.get(module_name)
        if module is None:
            continue
        for attribute in ("_enable_profiler", "_prepare_profiler", "_enable_profiler_legacy"):
            original = getattr(module, attribute, None)
            if not callable(original):
                continue
            if not getattr(original, "_profilelens_kineto_guard", None):
                setattr(module, attribute, _kineto_backend_guard(attribute, original))
            guarded = guarded or module_name == "torch.autograd.profiler"
    if guarded:
        _AUDIT["kineto_backend_guard"] = "installed"  # type: ignore[assignment]
    return guarded


_RECORDING_ACTIONS = ("RECORD", "RECORD_AND_SAVE")


def _counter_schedule(profile, event: str) -> None:
    """Advance the PyTorch schedule without invoking Kineto or trace callbacks."""
    previous = getattr(profile, "_profilelens_counter_action", None)
    if event == "stop":
        current = None
    else:
        if not callable(getattr(profile, "schedule", None)):
            raise RuntimeError("scheduled counter capture requires native selected regions and a torch schedule")
        step = getattr(profile, "step_num", 0)
        if event == "start":
            action = getattr(profile, "current_action", None)
            if action is None:
                action = profile.schedule(step)
        else:
            if previous is None:
                return
            step += 1
            action = profile.schedule(step)
        current = getattr(action, "name", None)
        if current not in ("NONE", "WARMUP", *_RECORDING_ACTIONS):
            raise ValueError(f"unsupported torch profiler schedule action: {action!r}")
        profile.step_num, profile.current_action = step, action
        if hasattr(profile, "_prev_schedule_action"):
            profile._prev_schedule_action = action

    profile._profilelens_counter_action = current
    if previous == "RECORD_AND_SAVE" or (previous == "RECORD" and current not in _RECORDING_ACTIONS):
        _roi_close(profile)
    if current in _RECORDING_ACTIONS and previous != "RECORD":
        _roi_open(profile)


def _patch_torch_profiler_profile() -> bool:
    tp = sys.modules.get("torch.profiler")
    cls = getattr(tp, "profile", None)
    if cls is None or not isinstance(cls, type):
        return False
    if getattr(cls, "_profilelens_patched", False):
        return True

    orig_start = cls.start
    orig_stop = cls.stop
    orig_export_chrome_trace = getattr(cls, "export_chrome_trace", None)
    orig_export_stacks = getattr(cls, "export_stacks", None)
    orig_key_averages = getattr(cls, "key_averages", None)

    def _start(self, *a, **kw):  # type: ignore[no-untyped-def]
        if _kineto_off():
            if getattr(self, "record_steps", False):
                return _counter_schedule(self, "start")
            return _roi_open(self)
        scheduled = bool(getattr(self, "record_steps", False))
        action = getattr(self, "current_action", None)
        scheduled = scheduled or getattr(action, "name", "RECORD") != "RECORD"
        if (_is_phase2() and scheduled
                and not getattr(self, "_profilelens_native_trace_hooks", False)):
            raise RuntimeError(
                "scheduled counter capture requires native SDK 1.4.1+ and compatible "
                "Torch trace hooks; legacy schedules are unsupported"
            )
        if _OBSERVER_MODE and _PENDING_PATCHES:
            _run_pending_patches()
        orig_start(self, *a, **kw)
        if (_OBSERVER_MODE and not getattr(self, "_profilelens_observer_trace_hooks", False)
                and (not scheduled or getattr(action, "name", None) in _RECORDING_ACTIONS)):
            _observer_window_begin(self)
        _AUDIT["torch_profiler_start"] += 1
        _write_audit_now()
        if (getattr(self, "_profilelens_observer_trace_hooks", False)
                or getattr(self, "_profilelens_native_trace_hooks", False)):
            return
        if _is_phase2() and not _region_armed():
            self._profilelens_unarmed = True  # type: ignore[attr-defined]
            _AUDIT["unarmed_profiler_sessions"] = int(_AUDIT.get("unarmed_profiler_sessions", 0)) + 1
            return
        self._profilelens_unarmed = False  # type: ignore[attr-defined]
        if not getattr(self, "_profilelens_emitted_via_step", False):
            _emit_roctx("resume")
        if scheduled and getattr(action, "name", None) not in _RECORDING_ACTIONS:
            return
        _next_region(self)
        if _is_phase2():
            self._profilelens_region_open = _profiler_region_push(  # type: ignore[attr-defined]
                self._profilelens_region_name  # type: ignore[attr-defined]
            )
            self._profilelens_region_active = True  # type: ignore[attr-defined]

    def _stop(self, *a, **kw):  # type: ignore[no-untyped-def]
        if _kineto_off():
            if getattr(self, "record_steps", False):
                return _counter_schedule(self, "stop")
            return _roi_close(self)
        _AUDIT["torch_profiler_stop"] += 1
        _write_audit_now()
        if _OBSERVER_MODE and not getattr(self, "_profilelens_observer_trace_hooks", False):
            _observer_window_end(self)
        if getattr(self, "_profilelens_native_trace_hooks", False):
            return orig_stop(self, *a, **kw)
        if getattr(self, "_profilelens_unarmed", False):
            return orig_stop(self, *a, **kw)
        phase2 = _is_phase2()
        if not getattr(self, "_profilelens_emitted_via_step", False):
            if not phase2:
                _emit_roctx("pause")
        if not phase2:
            return orig_stop(self, *a, **kw)

        sync_error = None
        try:
            _synchronize_profiler_device(self)
        except BaseException as exc:
            sync_error = exc
        region_open = bool(getattr(self, "_profilelens_region_open", False))
        if getattr(self, "_profilelens_region_active", region_open):
            _profiler_region_pop(region_open)
            self._profilelens_region_open = False  # type: ignore[attr-defined]
            self._profilelens_region_active = False  # type: ignore[attr-defined]

        try:
            result = orig_stop(self, *a, **kw)
        except BaseException as stop_error:
            if sync_error is not None:
                raise stop_error from sync_error
            raise
        if sync_error is not None:
            raise sync_error
        return result

    def _export_chrome_trace(self, path, *a, **kw):  # type: ignore[no-untyped-def]
        if _kineto_off() or (_is_phase2() and os.environ.get("PROFILELENS_EXPORT_PHASE2_TRACE") != "1"):
            return None
        result = orig_export_chrome_trace(self, path, *a, **kw)
        if getattr(self, "_profilelens_unarmed", False):
            return result  # Ignore profiler sessions that started before arming.
        try:
            ap = os.path.abspath(path)
            _TRACE_PATHS.append(ap)
            region_name = getattr(
                self,
                "_profilelens_region_name",
                f"pl_region_{_ROCTX_SESSION[0]}",
            )
            _REGION_PATHS[region_name] = ap
            digest = hashlib.sha256()
            with open(ap, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            export = {"process_id": str(os.getpid()), "region_name": region_name,
                      "trace_path": ap, "sha256": digest.hexdigest(), "phase2": _is_phase2()}
            _TRACE_EXPORTS.append(export)
            if _OBSERVER_MODE:
                _observer_record_export(self, export)
            _write_audit_now()
        except Exception:
            pass
        if not _OBSERVE_ONLY:
            _write_dtype_sidecar()
        return result

    def _export_stacks(self, *a, **kw):  # type: ignore[no-untyped-def]
        if _is_phase2():
            return None
        return orig_export_stacks(self, *a, **kw)

    def _key_averages(self, *a, **kw):  # type: ignore[no-untyped-def]
        if _is_phase2():
            class _EmptyAvgs(list):  # type: ignore[type-arg]
                def table(self, *_a, **_kw):
                    return ""
            return _EmptyAvgs()
        return orig_key_averages(self, *a, **kw)

    cls.start = _start
    cls.stop = _stop
    orig_export_memory_timeline = getattr(cls, "export_memory_timeline", None)
    if orig_export_memory_timeline is not None:
        def _export_memory_timeline(self, *a, **kw):  # type: ignore[no-untyped-def]
            if _kineto_off():
                return None
            return orig_export_memory_timeline(self, *a, **kw)

        cls.export_memory_timeline = _export_memory_timeline
    if orig_export_chrome_trace is not None:
        cls.export_chrome_trace = _export_chrome_trace
    if orig_export_stacks is not None:
        cls.export_stacks = _export_stacks
    if orig_key_averages is not None:
        cls.key_averages = _key_averages
    cls._profilelens_patched = True  # type: ignore[attr-defined]
    return True


def _patch_kineto_profile() -> bool:
    try:
        from torch.profiler import ProfilerAction  # type: ignore[import-not-found]
        from torch.profiler import profile as _PublicProfile  # type: ignore[import-not-found]
        from torch.profiler.profiler import _KinetoProfile  # type: ignore[import-not-found]
    except Exception:
        return False

    if getattr(_KinetoProfile, "_profilelens_kineto_patched", False):
        return True

    orig_init = _KinetoProfile.__init__
    # PyTorch 2.1+ defines step on the public subclass.
    step_owner = _PublicProfile if "step" in _PublicProfile.__dict__ else _KinetoProfile
    orig_step = step_owner.step
    orig_start_trace = getattr(_KinetoProfile, "start_trace", None)
    orig_stop_trace = getattr(_KinetoProfile, "stop_trace", None)
    orig_prepare_trace = getattr(_KinetoProfile, "prepare_trace", None)
    can_hook_trace = callable(orig_start_trace) and callable(orig_stop_trace)

    def _patched_init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        self._profilelens_observer_trace_hooks = _OBSERVER_MODE and can_hook_trace
        if not _OBSERVE_ONLY and not _kineto_off():
            if kwargs.get("record_shapes") is False:
                sys.stderr.write(
                    "[profilelens] forced record_shapes=True on _KinetoProfile "
                    "(was False) — needed for dtype inference\n"
                )
            kwargs["record_shapes"] = True
        if (_is_phase2() and kwargs.get("with_stack")
                and os.environ.get("PROFILELENS_KEEP_PYTHON_STACKS") != "1"):
            # Stack data grows with replay duration and is unused by counter analysis.
            kwargs["with_stack"] = False
            _AUDIT["with_stack_disabled"] = int(_AUDIT.get("with_stack_disabled", 0)) + 1

        self._profilelens_emitted_via_step = False
        self._profilelens_native_trace_hooks = can_hook_trace and _is_phase2()
        orig_init(self, *args, **kwargs)

    def _prepare_trace(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        if _kineto_off():
            return None
        return orig_prepare_trace(self, *args, **kwargs)

    def _start_trace(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        if _kineto_off():
            return _roi_open(self)
        result = orig_start_trace(self, *args, **kwargs)
        if _OBSERVER_MODE:
            _next_region(self)
            _observer_window_begin(self)
            return result
        if not getattr(self, "_profilelens_native_trace_hooks", False):
            return result
        if not getattr(self, "_profilelens_region_active", False) and not _region_armed():
            self._profilelens_unarmed = True
            _AUDIT["unarmed_profiler_sessions"] = int(_AUDIT.get("unarmed_profiler_sessions", 0)) + 1
            return result
        if not getattr(self, "_profilelens_region_active", False):
            self._profilelens_unarmed = False
            _next_region(self)
            if not getattr(_PROFILER_RANGE_TLS, "depth", 0):
                _emit_roctx("resume")
            self._profilelens_region_open = _profiler_region_push(
                self._profilelens_region_name
            )
            self._profilelens_region_active = True
        return result

    def _stop_trace(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        if _kineto_off():
            return _roi_close(self)
        if _OBSERVER_MODE:
            _observer_window_end(self)
            return orig_stop_trace(self, *args, **kwargs)
        sync_error = None
        if (getattr(self, "_profilelens_native_trace_hooks", False)
                and getattr(self, "_profilelens_region_active", False)):
            try:
                _synchronize_profiler_device(self)
            except BaseException as exc:
                sync_error = exc
            _profiler_region_pop(bool(getattr(self, "_profilelens_region_open", False)))
            self._profilelens_region_open = False
            self._profilelens_region_active = False
        try:
            result = orig_stop_trace(self, *args, **kwargs)
        except BaseException as stop_error:
            if sync_error is not None:
                raise stop_error from sync_error
            raise
        if sync_error is not None:
            raise sync_error
        return result

    RECORD_ACTIONS = (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE)

    def _patched_step(self):  # type: ignore[no-untyped-def]
        if _kineto_off():
            if getattr(self, "record_steps", False):
                return _counter_schedule(self, "step")
            if hasattr(self, "step_num"):
                self.step_num += 1  # The default schedule records continuously.
            return None
        if (getattr(self, "_profilelens_native_trace_hooks", False)
                or getattr(self, "_profilelens_observer_trace_hooks", False)):
            return orig_step(self)
        if _is_phase2() and getattr(self, "record_steps", False):
            raise RuntimeError("legacy scheduled counter capture is unsupported")
        prev_action = getattr(self, "current_action", None)
        if _OBSERVER_MODE and prev_action == ProfilerAction.RECORD_AND_SAVE:
            _observer_window_end(self)
        orig_step(self)
        new_action = getattr(self, "current_action", None)

        was_recording = prev_action in RECORD_ACTIONS
        is_recording = new_action in RECORD_ACTIONS
        # Assign the next region ID after on_trace_ready exports the completed cycle.
        if (not _is_phase2() and getattr(self, "record_steps", False) and is_recording
                and prev_action != ProfilerAction.RECORD):
            _next_region(self)
            if _OBSERVER_MODE:
                _observer_window_begin(self)
        if is_recording and not was_recording:
            _emit_roctx("resume")
            self._profilelens_emitted_via_step = True
        elif was_recording and not is_recording:
            # Only the range owner can close the selected counter window.
            if not _is_phase2():
                _emit_roctx("pause")

    _KinetoProfile.__init__ = _patched_init
    if can_hook_trace:
        _KinetoProfile.start_trace = _start_trace
        _KinetoProfile.stop_trace = _stop_trace
        if callable(orig_prepare_trace):
            _KinetoProfile.prepare_trace = _prepare_trace
    step_owner.step = _patched_step
    _KinetoProfile._profilelens_kineto_patched = True  # type: ignore[attr-defined]
    return True


def _patch_torch_cuda_profiler() -> bool:
    tcp = sys.modules.get("torch.cuda.profiler")
    if getattr(tcp, "_profilelens_patched", False):
        return True
    if not (hasattr(tcp, "start") and hasattr(tcp, "stop")):
        return False

    orig_start = tcp.start
    orig_stop = tcp.stop
    region_stack: list[bool] = []

    def _start(*a, **kw):  # type: ignore[no-untyped-def]
        phase2 = _is_phase2()
        if not phase2:
            result = orig_start(*a, **kw)
        else:
            result = None
        _AUDIT["torch_cuda_profiler_start"] += 1
        _write_audit_now()
        _emit_roctx("resume")
        _ROCTX_SESSION[0] += 1
        if phase2:
            region_stack.append(
                _profiler_region_push(f"pl_region_{_ROCTX_SESSION[0]}")
            )
        return result

    def _stop(*a, **kw):  # type: ignore[no-untyped-def]
        _AUDIT["torch_cuda_profiler_stop"] += 1
        _write_audit_now()
        if not _is_phase2():
            _emit_roctx("pause")
            return orig_stop(*a, **kw)

        started = bool(region_stack)
        region_open = region_stack.pop() if started else False
        sync_error = None
        if started:
            try:
                _synchronize_torch_device("cuda")
            except BaseException as exc:
                sync_error = exc
        if started:
            _profiler_region_pop(region_open)
        if sync_error is not None:
            raise sync_error
        return None

    tcp.start = _start
    tcp.stop = _stop
    tcp._profilelens_patched = True  # type: ignore[attr-defined]
    return True


def _patch_torch_profiler_both() -> bool:
    a = _patch_torch_profiler_profile()
    b = _patch_kineto_profile()
    c = _patch_kineto_backend_guard()
    return a and b and c


_DTYPE_OBS: dict[str, dict] = {
    "triton": {},
    "capture_graphs": {},
    "flydsl": {},
    "flydsl_args": {},
}
_DTYPE_LOCK = threading.Lock()
_DTYPE_DIRTY = [0]
# Limit how often kernel launches trigger a full inventory write.
_DTYPE_LAST_FLUSH = [0.0]
_SIDECAR_WRITE_FAILURES = [0]


def _sidecar_flush_interval() -> float:
    try:
        return max(0.0, float(os.environ.get("PROFILELENS_SIDECAR_FLUSH_SECONDS", "300")))
    except ValueError:
        return 300.0


def _dtype_dir() -> "str | None":
    return os.environ.get("PROFILELENS_DTYPE_DIR")


def _write_dtype_sidecar() -> None:
    d = _dtype_dir()
    if not d:
        return
    try:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{os.getpid()}.json")
        with _DTYPE_LOCK:
            graphs, op_lists, kernel_names = _sidecar_graphs()
            payload = {
                "pid": os.getpid(),
                "triton": _DTYPE_OBS["triton"],
                "capture_graphs": graphs,
                "capture_op_lists": op_lists,
                "capture_kernel_names": kernel_names,
                "graph_plan_stats": dict(_GRAPH_PLAN_STATS),
                "flydsl": _DTYPE_OBS["flydsl"],
                "flydsl_args": _DTYPE_OBS["flydsl_args"],
            }
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(payload, f)
            os.replace(tmp, path)
            _DTYPE_DIRTY[0] = 0
            _DTYPE_LAST_FLUSH[0] = time.monotonic()
    except Exception as error:
        # Apply the same interval to failed writes to avoid a retry on every launch.
        _DTYPE_LAST_FLUSH[0] = time.monotonic()
        _SIDECAR_WRITE_FAILURES[0] += 1
        if _SIDECAR_WRITE_FAILURES[0] == 1:
            try:
                sys.stderr.write(
                    f"[profilelens] dtype sidecar of pid {os.getpid()} was not written: "
                    f"{type(error).__name__}: {error}\n")
            except Exception:
                pass
        try:
            os.unlink(os.path.join(d, f"{os.getpid()}.json.tmp"))
        except Exception:
            pass


_OPS_BY_DIGEST: dict[str, list] = {}


def _share_graph_ops(gid: "str | None") -> None:
    """Deduplicate completed operation lists by digest."""
    if gid is None:
        return
    with _DTYPE_LOCK:
        graph = _DTYPE_OBS["capture_graphs"].get(gid)
        if not graph or not graph.get("ops"):
            return
        digest = _graph.ops_digest(graph["ops"])
        graph["ops"] = _OPS_BY_DIGEST.setdefault(digest, graph["ops"])
        graph["ops_ref"] = digest
        if _OBSERVER_MODE:
            _observer_store_op_list(digest, graph["ops"])


def _sidecar_graphs() -> "tuple[dict, dict, dict]":
    """Store shared operation lists and kernel symbols once per worker."""
    graphs: dict = {}
    op_lists: dict = {}
    kernel_names: dict = {}
    for gid, graph in _DTYPE_OBS["capture_graphs"].items():
        digest = graph.get("ops_ref")
        if digest and _OPS_BY_DIGEST.get(digest) is graph.get("ops"):
            if digest not in op_lists:
                op_lists[digest] = _graph.compact_ops(graph["ops"], kernel_names)
            graphs[gid] = {"ops_ref": digest, "replays": graph.get("replays", 0)}
        else:  # An unfinished capture still owns its inline operation list.
            graphs[gid] = {
                "ops": _graph.compact_ops(graph.get("ops", []), kernel_names),
                "replays": graph.get("replays", 0),
            }
    return graphs, op_lists, kernel_names


def _bump_dirty() -> None:
    """Periodically persist observations in case the worker exits abruptly."""
    if _OBSERVER_MODE:
        # Observer mode persists each operation list and export independently.
        return
    _DTYPE_DIRTY[0] += 1
    if (
        _DTYPE_DIRTY[0] >= 512
        and time.monotonic() - _DTYPE_LAST_FLUSH[0] >= _sidecar_flush_interval()
    ):
        _write_dtype_sidecar()


_OBSERVER_STATE: dict = {"pid": None, "exports": 0, "failures": 0}
_OBSERVER_OPLISTS: dict = {"pid": None, "digests": set(), "keys": set(), "failures": 0}
_OBSERVER_LOG_LIMIT = 50000
_ACTIVE_WINDOWS: dict[int, dict] = {}
if _OBSERVER_MODE and hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_ACTIVE_WINDOWS.clear)


def _observer_store_op_list(digest: str, ops: list) -> None:
    """Append a completed operation list while holding _DTYPE_LOCK."""
    directory = _dtype_dir()
    if not directory:
        return
    state = _OBSERVER_OPLISTS
    pid = os.getpid()
    if state["pid"] != pid:  # A forked worker starts a separate store.
        state.update(pid=pid, digests=set(), keys=set(), failures=0)
    if digest in state["digests"]:
        return
    try:
        names: dict = {}
        compact = _graph.compact_ops(ops, names)
        fresh = {key: name for key, name in names.items() if key not in state["keys"]}
        line = json.dumps({"digest": digest, "ops": compact, "kernel_names": fresh}, separators=(",", ":"))
        os.makedirs(directory, exist_ok=True)
        # Terminate any partial line left by an interrupted append.
        with open(os.path.join(directory, f"{pid}.oplists.jsonl"), "a") as stream:
            stream.write("\n" + line + "\n")
        state["digests"].add(digest)
        state["keys"].update(fresh)
    except Exception as error:
        state["failures"] += 1
        _AUDIT["observer_oplist_failures"] = state["failures"]
        if state["failures"] == 1:
            try:
                sys.stderr.write(
                    f"[profilelens] an operation list of pid {pid} was not stored: "
                    f"{type(error).__name__}: {error}\n")
            except Exception:
                pass


def _observer_window_begin(profile) -> None:
    window = {"triton": {}, "flydsl": {}, "graph_replays": {},
              "events": {"graph_replays": [], "dropped": 0}}
    with _DTYPE_LOCK:
        profile._profilelens_window = _ACTIVE_WINDOWS[id(profile)] = {
            "observations": {"graphs": {}}, "window": window,
        }


def _observer_window_end(profile) -> None:
    """Keep the completed window on the profiler until its trace is exported."""
    with _DTYPE_LOCK:
        _ACTIVE_WINDOWS.pop(id(profile), None)


def _record_operands(backend, symbol, observed):
    """Record eager operands under _DTYPE_LOCK. Graph operands are counted on replay."""
    def add(dest):
        bucket = dest[backend].setdefault(symbol, {})
        for dtype, count in observed.items():
            bucket[dtype] = bucket.get(dtype, 0) + count

    if not _OBSERVE_ONLY:
        add(_DTYPE_OBS)
    if not getattr(_CAPTURE_TLS, "stack", None):
        for record in _ACTIVE_WINDOWS.values():
            add(record["window"])


def _observer_write_once(path: str, text: str) -> None:
    """Publish a complete export record without replacing an existing one."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as stream:
        stream.write(text)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise
        except OSError:
            # Exclusive creation prevents replacement on filesystems without hard links.
            with open(path, "x") as stream:
                stream.write(text)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _observer_record_export(profile, export: dict) -> None:
    directory = os.environ.get("PROFILELENS_EXPORT_DIR")
    if not directory:
        return
    pid = os.getpid()
    if _OBSERVER_STATE["pid"] != pid:
        _OBSERVER_STATE.update(pid=pid, exports=0, failures=0)
    order = _OBSERVER_STATE["exports"]
    try:
        observed = getattr(profile, "_profilelens_window", None)
        if id(profile) in _ACTIVE_WINDOWS:
            # An export before stop starts a fresh interval without mutating the snapshot.
            _observer_window_begin(profile)
        record = {
            "schema": "profilelens-trace-export/1",
            "run_id": os.environ.get("PROFILELENS_OBSERVER_RUN_ID"),
            "pid": pid, "export_order": order, "region_name": export["region_name"],
            "trace_path": export["trace_path"], "trace_sha256": export["sha256"],
            "exported_unix": time.time(), "environment_hints": _rank_environment(),
            **(observed or {"observations": {"graphs": {}}, "window": None}),
        }
        os.makedirs(directory, exist_ok=True)
        _observer_write_once(os.path.join(directory, f"{pid}-{order}.json"), json.dumps(record))
        _OBSERVER_STATE["exports"] += 1
    except Exception as error:
        _OBSERVER_STATE["failures"] += 1
        _AUDIT["observer_export_failures"] = _OBSERVER_STATE["failures"]
        if _OBSERVER_STATE["failures"] == 1:
            sys.stderr.write(f"[profilelens] could not write export record of pid {pid}: {error}\n")


_CAPTURE_TLS = threading.local()
_GRAPH_SEQ = [0]


class _HipDim3(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_uint),
        ("y", ctypes.c_uint),
        ("z", ctypes.c_uint),
    ]


class _HipKernelNodeParams(ctypes.Structure):
    _fields_ = [
        # HIP's hipKernelNodeParams field order differs from CUDA's.
        ("blockDim", _HipDim3),
        ("extra", ctypes.POINTER(ctypes.c_void_p)),
        ("func", ctypes.c_void_p),
        ("gridDim", _HipDim3),
        ("kernelParams", ctypes.POINTER(ctypes.c_void_p)),
        ("sharedMemBytes", ctypes.c_uint),
    ]


_GRAPH_RUNTIME: "dict | None" = None
_GRAPH_RUNTIME_TRIED = False
_DEMANGLE_LIB: "ctypes.CDLL | None" = None
_DEMANGLE_TRIED = False
_GRAPH_NODE_NAME_CACHE: dict[tuple[int, int], str] = {}
_GRAPH_NODE_CACHE_KEYS: dict[str, set[tuple[int, int]]] = {}


def _clear_graph_node_name_cache(gid: "str | None") -> None:
    if gid is None:
        return
    for cache_key in _GRAPH_NODE_CACHE_KEYS.pop(gid, ()):
        _GRAPH_NODE_NAME_CACHE.pop(cache_key, None)


def _canonical_kernel_symbol(name: str) -> str:
    """Match Kineto and rocprof spellings of the same kernel."""
    name = (name or "").strip()
    if name.startswith("void "):
        name = name[5:]
    name = name.rstrip()
    if not name:
        return ""
    for suffix in (" [clone .kd]", "[clone .kd]"):
        if name.endswith(suffix):
            return name[: -len(suffix)].rstrip()
    if name.endswith(".kd"):
        return name[:-3].rstrip()
    return name


def _demangle_kernel_symbol(name: str) -> str:
    global _DEMANGLE_LIB, _DEMANGLE_TRIED
    if not name.startswith("_Z"):
        return name
    if not _DEMANGLE_TRIED:
        _DEMANGLE_TRIED = True
        try:
            lib = ctypes.CDLL("libstdc++.so.6")
            fn = getattr(lib, "__cxa_demangle")
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            ]
            fn.restype = ctypes.c_void_p
            _DEMANGLE_LIB = lib
        except Exception:
            _DEMANGLE_LIB = None
    if _DEMANGLE_LIB is None:
        return name
    ptr = None
    try:
        status = ctypes.c_int(-1)
        ptr = _DEMANGLE_LIB.__cxa_demangle(  # type: ignore[attr-defined]
            name.encode(), None, None, ctypes.byref(status)
        )
        if ptr and status.value == 0:
            return ctypes.string_at(ptr).decode("utf-8", errors="replace")
    except Exception:
        pass
    finally:
        if ptr:
            try:
                libc = ctypes.CDLL("libc.so.6")
                libc.free.argtypes = [ctypes.c_void_p]
                libc.free(ptr)
            except Exception:
                pass
    return name


def _loaded_runtime_paths(stem: str) -> list[str]:
    """Find the runtime already mapped by PyTorch."""
    paths = set()
    try:
        with open("/proc/self/maps") as stream:
            for line in stream:
                parts = line.rstrip().split(maxsplit=5)
                if len(parts) != 6:
                    continue
                path = parts[5]
                if path.startswith("/") and os.path.basename(path).startswith(stem):
                    paths.add(os.path.realpath(path))
    except OSError:
        return []
    return sorted(paths)


def _load_graph_runtime() -> "dict | None":
    global _GRAPH_RUNTIME, _GRAPH_RUNTIME_TRIED
    if _GRAPH_RUNTIME_TRIED:
        return _GRAPH_RUNTIME
    _GRAPH_RUNTIME_TRIED = True

    torch = sys.modules.get("torch")
    is_hip = bool(getattr(getattr(torch, "version", None), "hip", None))
    if is_hip:
        # RTLD_NOLOAD avoids introducing a second HIP runtime into the worker.
        candidates = _loaded_runtime_paths("libamdhip64.so")
        if len(candidates) != 1:
            return None
        prefix = "hip"
    else:
        candidates = ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0")
        prefix = "cuda"

    for candidate in candidates:
        try:
            if is_hip:
                lib = ctypes.CDLL(candidate, mode=os.RTLD_LOCAL | os.RTLD_NOLOAD)
            else:
                lib = ctypes.CDLL(candidate)
            capture_info = getattr(lib, f"{prefix}StreamGetCaptureInfo_v2")
            graph_nodes = getattr(lib, f"{prefix}GraphGetNodes")
            node_type = getattr(lib, f"{prefix}GraphNodeGetType")
        except (OSError, AttributeError):
            continue
        capture_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        capture_info.restype = ctypes.c_int
        graph_nodes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        graph_nodes.restype = ctypes.c_int
        node_type.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        node_type.restype = ctypes.c_int

        runtime: dict = {
            "lib": lib,
            "capture_info": capture_info,
            "graph_nodes": graph_nodes,
            "node_type": node_type,
            "is_hip": is_hip,
        }
        if is_hip:
            try:
                node_params = lib.hipGraphKernelNodeGetParams
                node_params.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_HipKernelNodeParams),
                ]
                node_params.restype = ctypes.c_int
                name_ref = lib.hipKernelNameRef
                name_ref.argtypes = [ctypes.c_void_p]
                name_ref.restype = ctypes.c_char_p
                name_ref_by_ptr = lib.hipKernelNameRefByPtr
                name_ref_by_ptr.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                name_ref_by_ptr.restype = ctypes.c_char_p
                runtime.update({
                    "node_params": node_params,
                    "name_ref": name_ref,
                    "name_ref_by_ptr": name_ref_by_ptr,
                })
            except AttributeError:
                pass
        _GRAPH_RUNTIME = runtime
        return runtime
    return None


def _captured_kernel_nodes() -> "list[dict] | None":
    """Snapshot kernel nodes and device symbols from the active stream capture."""
    gid = _active_capture_gid()
    if gid is None:
        return None
    runtime = _load_graph_runtime()
    torch = sys.modules.get("torch")
    if runtime is None or torch is None:
        return None
    try:
        stream = int(torch.cuda.current_stream().cuda_stream)
        status = ctypes.c_int(0)
        capture_id = ctypes.c_ulonglong(0)
        graph = ctypes.c_void_p()
        dependencies = ctypes.POINTER(ctypes.c_void_p)()
        n_dependencies = ctypes.c_size_t(0)
        rc = runtime["capture_info"](
            ctypes.c_void_p(stream), ctypes.byref(status), ctypes.byref(capture_id),
            ctypes.byref(graph), ctypes.byref(dependencies), ctypes.byref(n_dependencies),
        )
        if rc != 0 or status.value != 1 or not graph.value:
            return None

        count = ctypes.c_size_t(0)
        if runtime["graph_nodes"](graph, None, ctypes.byref(count)) != 0:
            return None
        raw_nodes = (ctypes.c_void_p * count.value)()
        if count.value and runtime["graph_nodes"](
            graph, raw_nodes, ctypes.byref(count)
        ) != 0:
            return None

        out: list[dict] = []
        for raw_node in raw_nodes[:count.value]:
            if not raw_node:
                continue
            kind = ctypes.c_int(-1)
            if runtime["node_type"](
                ctypes.c_void_p(raw_node), ctypes.byref(kind)
            ) != 0 or kind.value != 0:  # hipGraphNodeTypeKernel = 0
                continue
            handle = int(raw_node)
            cache_key = (int(capture_id.value), handle)
            _GRAPH_NODE_CACHE_KEYS.setdefault(gid, set()).add(cache_key)
            cached = cache_key in _GRAPH_NODE_NAME_CACHE
            name = _GRAPH_NODE_NAME_CACHE.get(cache_key, "")
            if not cached and runtime.get("is_hip") and runtime.get("node_params"):
                params = _HipKernelNodeParams()
                if runtime["node_params"](
                    ctypes.c_void_p(raw_node), ctypes.byref(params)
                ) == 0 and params.func:
                    raw_name = runtime["name_ref_by_ptr"](
                        params.func, ctypes.c_void_p(stream)
                    )
                    if not raw_name:
                        raw_name = runtime["name_ref"](params.func)
                    if raw_name:
                        name = _demangle_kernel_symbol(
                            raw_name.decode("utf-8", errors="replace")
                        )
            if not cached:
                _GRAPH_NODE_NAME_CACHE[cache_key] = name
            out.append({
                "handle": handle,
                "name": name,
                "key": _kernel_symbol_key(_canonical_kernel_symbol(name)),
            })
        return out
    except Exception:
        return None


_GRAPH_PLAN: "dict | None" = None


def _graph_plan_dir() -> "str | None":
    return os.environ.get("PROFILELENS_GRAPH_PLAN")


def _op_fingerprint(ops: list) -> str:
    """Hash the operation sequence and shapes independently of kernel assignment."""
    parts = []
    for e in ops or ():
        e = e or {}
        parts.append(
            f"{e.get('op') or ''}|{e.get('stem') or ''}|{e.get('sig') or ''}"
        )
    blob = "\n".join(parts)
    return hashlib.sha1(
        blob.encode("utf-8", errors="replace"), usedforsecurity=False
    ).hexdigest()


def _op_structure_fingerprint(ops: list) -> str:
    """Match operation sequences independently of operand shapes."""
    parts = []
    for e in ops or ():
        e = e or {}
        parts.append(f"{e.get('op') or ''}|{e.get('stem') or ''}")
    blob = "\n".join(parts)
    return hashlib.sha1(
        blob.encode("utf-8", errors="replace"), usedforsecurity=False
    ).hexdigest()


def _load_graph_plan() -> dict:
    """Index the original capture by operation fingerprint."""
    global _GRAPH_PLAN
    if _GRAPH_PLAN is not None:
        return _GRAPH_PLAN
    plan: dict = {"exact": {}, "structural": {}}
    d = _graph_plan_dir()
    if d and os.path.isdir(d):
        for entry in sorted(os.listdir(d)):
            if not entry.endswith(".json"):
                continue
            try:
                with open(os.path.join(d, entry)) as f:
                    payload = json.load(f)
            except Exception:
                continue
            for graph in (_graph.expand_capture_graphs(payload).get("capture_graphs") or {}).values():
                ops = graph.get("ops") or []
                if not any("kernels" in (e or {}) for e in ops):
                    continue
                fp = _op_fingerprint(ops)
                kernels = [list((e or {}).get("kernels") or ()) for e in ops]
                ordered_keys = [
                    str((node or {}).get("key") or "")
                    for per_op in kernels
                    for node in per_op
                ]
                candidate = {
                    "kernels": kernels,
                    "ordered_keys": ordered_keys,
                }
                for index, key in (
                    (plan["exact"], fp),
                    (plan["structural"], _op_structure_fingerprint(ops)),
                ):
                    entry = index.setdefault(key, {"candidates": []})
                    if not any(c["kernels"] == kernels for c in entry["candidates"]):
                        entry["candidates"].append(candidate)
    _GRAPH_PLAN = plan
    return plan


def _graph_plan_available() -> bool:
    plan = _load_graph_plan()
    return bool(plan.get("exact") or plan.get("structural"))


def _captured_kernel_key_sequence() -> "list[str] | None":
    nodes = _captured_kernel_nodes()
    if nodes is None:
        return None
    return [str((node or {}).get("key") or "") for node in nodes]


def _permutation_is_harmless(per_op_kernels) -> bool:
    """Check that reordering kernel nodes preserves their owning operations."""
    key_sets = {
        tuple(sorted(str((node or {}).get("key") or "") for node in per_op))
        for per_op in per_op_kernels or ()
    }
    return len(key_sets) <= 1


def _select_graph_plan_candidate(candidates: list, observed: list[str]) -> "dict | None":
    exact = [c for c in candidates if observed == c.get("ordered_keys")]
    if len(exact) == 1:
        return exact[0]
    if exact:
        return None
    compatible = [
        c for c in candidates
        if sorted(observed) == sorted(c.get("ordered_keys") or ())
        and _permutation_is_harmless(c.get("kernels") or ())
    ]
    return compatible[0] if len(compatible) == 1 else None


def _apply_graph_plan(gid: str) -> None:
    plan = _load_graph_plan()
    if not (plan.get("exact") or plan.get("structural")):
        return
    with _DTYPE_LOCK:
        graph = _DTYPE_OBS["capture_graphs"].get(gid)
        ops = list(graph.get("ops") or ()) if graph else []
    if not graph or not ops:
        return

    with _DTYPE_LOCK:
        for op_entry in graph.get("ops") or ():
            if isinstance(op_entry, dict):
                op_entry.pop("kernels", None)

    exact_entry = plan["exact"].get(_op_fingerprint(ops))
    structural_entry = plan["structural"].get(_op_structure_fingerprint(ops))

    def _eligible(entry):
        return [
            c for c in ((entry or {}).get("candidates") or ())
            if len(c.get("kernels") or ()) == len(ops)
        ]

    exact_candidates = _eligible(exact_entry)
    structural_candidates = _eligible(structural_entry)
    if not exact_candidates and not structural_candidates:
        _GRAPH_PLAN_STATS["miss"] += 1
        return

    observed = _captured_kernel_key_sequence()
    if observed is None:
        _GRAPH_PLAN_STATS["mismatch"] += 1
        return
    candidate = _select_graph_plan_candidate(exact_candidates, observed)
    if candidate is None:
        candidate = _select_graph_plan_candidate(structural_candidates, observed)
    if candidate is None:
        _GRAPH_PLAN_STATS["mismatch"] += 1
        return

    with _DTYPE_LOCK:
        for op_entry, kernels in zip(graph.get("ops") or (), candidate["kernels"]):
            op_entry["kernels"] = [
                {"name": str((n or {}).get("name") or ""),
                 "key": str((n or {}).get("key") or "")}
                for n in kernels
            ]
    _GRAPH_PLAN_STATS["hit"] += 1
    _bump_dirty()


def _claim_state(gid: str) -> dict:
    state = getattr(_CAPTURE_TLS, "claim_state", None)
    if state is None or state.get("gid") != gid:
        state = {"gid": gid, "count": 0, "tail": None, "handles": set(), "graph": None, "stream": None,
                 "capture_id": 0}
        _CAPTURE_TLS.claim_state = state
    return state


def _fresh_node_handles(state: dict, handles: list) -> list:
    """Track newly appended nodes and handle graphs that reorder existing nodes."""
    known = state["count"]
    if known and known <= len(handles) and handles[known - 1] == state["tail"]:
        fresh = handles[known:]
    else:
        seen = state["handles"]
        fresh = [h for h in handles if h not in seen]
    state["handles"].update(fresh)
    state["count"] = len(handles)
    state["tail"] = handles[-1] if handles else None
    return fresh


def _new_captured_kernel_nodes() -> "list[dict] | None":
    """Inspect only nodes added since the previous observation."""
    gid = _active_capture_gid()
    if gid is None:
        return None
    runtime = _load_graph_runtime()
    torch = sys.modules.get("torch")
    if runtime is None or torch is None:
        return None
    state = _claim_state(gid)
    try:
        if state["graph"] is None:
            stream = int(torch.cuda.current_stream().cuda_stream)
            status = ctypes.c_int(0)
            capture_id = ctypes.c_ulonglong(0)
            graph = ctypes.c_void_p()
            dependencies = ctypes.POINTER(ctypes.c_void_p)()
            n_dependencies = ctypes.c_size_t(0)
            rc = runtime["capture_info"](
                ctypes.c_void_p(stream), ctypes.byref(status), ctypes.byref(capture_id),
                ctypes.byref(graph), ctypes.byref(dependencies), ctypes.byref(n_dependencies),
            )
            if rc != 0 or status.value != 1 or not graph.value:
                return None
            state["graph"], state["stream"] = graph, stream
            state["capture_id"] = int(capture_id.value)
        graph, stream = state["graph"], state["stream"]
        count = ctypes.c_size_t(0)
        if runtime["graph_nodes"](graph, None, ctypes.byref(count)) != 0:
            return None
        total = int(count.value)
        if total == state["count"]:
            return []
        raw_nodes = (ctypes.c_void_p * total)()
        if runtime["graph_nodes"](graph, raw_nodes, ctypes.byref(count)) != 0:
            return None
        handles = [int(h) for h in raw_nodes[:int(count.value)] if h]
        out: list[dict] = []
        for handle in _fresh_node_handles(state, handles):
            kind = ctypes.c_int(-1)
            if runtime["node_type"](ctypes.c_void_p(handle), ctypes.byref(kind)) != 0:
                continue
            if kind.value == _GRAPH_NODE_MEMSET and runtime.get("is_hip"):
                out.append({"name": _HIP_MEMSET_KERNEL,
                            "key": _kernel_symbol_key(_canonical_kernel_symbol(_HIP_MEMSET_KERNEL))})
                continue
            if kind.value != 0:  # hipGraphNodeTypeKernel = 0
                continue
            cache_key = (state["capture_id"], handle)
            _GRAPH_NODE_CACHE_KEYS.setdefault(gid, set()).add(cache_key)
            name = _GRAPH_NODE_NAME_CACHE.get(cache_key)
            if name is None:
                name = ""
                if runtime.get("is_hip") and runtime.get("node_params"):
                    params = _HipKernelNodeParams()
                    if runtime["node_params"](
                        ctypes.c_void_p(handle), ctypes.byref(params)
                    ) == 0 and params.func:
                        raw_name = runtime["name_ref_by_ptr"](
                            params.func, ctypes.c_void_p(stream)
                        )
                        if not raw_name:
                            raw_name = runtime["name_ref"](params.func)
                        if raw_name:
                            name = _demangle_kernel_symbol(
                                raw_name.decode("utf-8", errors="replace")
                            )
                _GRAPH_NODE_NAME_CACHE[cache_key] = name
            out.append({
                "name": name,
                "key": _kernel_symbol_key(_canonical_kernel_symbol(name)),
            })
        return out
    except Exception:
        return None


def _claim_captured_kernel_nodes() -> "list[dict] | None":
    """None defers ownership to the graph plan or signals unavailable capture data."""
    if _active_capture_gid() is None:
        return None
    nodes = _new_captured_kernel_nodes()
    if _graph_plan_available():
        return None
    return nodes


_UNHOOKED_OP = "unhooked::launch"
# HIP replays hipGraphNodeTypeMemset (2) through the ROCclr fill kernel.
_GRAPH_NODE_MEMSET = 2
_HIP_MEMSET_KERNEL = "__amd_rocclr_fillBufferUnAligned"


def _record_unhooked_nodes() -> None:
    """Claim pending nodes before the next hooked call can misattribute them."""
    if _active_capture_gid() is None:
        return
    nodes = _new_captured_kernel_nodes()
    if not nodes:
        return
    enclosing = getattr(_CAPTURE_DISPATCH_TLS, "enclosing", None)
    if enclosing:
        # PyTorch removes the dispatch mode while the enclosing operator runs.
        try:
            op, values = enclosing[-1]
            seen, signature, shapes = _tensor_summary(values)
            _capture_record(op, "", signature, seen, shapes,
                            None if _graph_plan_available() else nodes)
            return
        except Exception:
            pass
    _capture_record(
        _UNHOOKED_OP, "", "", {}, [], None if _graph_plan_available() else nodes
    )


def _next_graph_id() -> str:
    _GRAPH_SEQ[0] += 1
    return f"g{os.getpid()}_{_GRAPH_SEQ[0]}"


def _active_capture_gid() -> "str | None":
    stack = getattr(_CAPTURE_TLS, "stack", None)
    return stack[-1] if stack else None


def _capture_push(gid: str) -> None:
    stack = getattr(_CAPTURE_TLS, "stack", None)
    if stack is None:
        stack = []
        _CAPTURE_TLS.stack = stack
    stack.append(gid)


def _capture_pop() -> None:
    stack = getattr(_CAPTURE_TLS, "stack", None)
    if stack:
        stack.pop()


def _capture_record(
    op: str,
    stem: str,
    sig: str,
    dtypes: dict,
    shapes: list,
    kernels: "list[dict] | None" = None,
) -> None:
    """Record a captured operation. None means unknown kernels and [] means no kernel."""
    gid = _active_capture_gid()
    if gid is None:
        return
    with _DTYPE_LOCK:
        g = _DTYPE_OBS["capture_graphs"].setdefault(gid, {"ops": [], "replays": 0})
        entry = {
            "op": op,
            "stem": stem or "",
            "sig": sig or "",
            "dtypes": dict(dtypes or {}),
            "shapes": [list(s) for s in (shapes or [])],
        }
        if kernels is not None:
            entry["kernels"] = [
                {"name": str(n.get("name") or ""), "key": str(n.get("key") or "")}
                for n in kernels
            ]
        g["ops"].append(entry)
    _bump_dirty()


def _select_replay_markers(ops: list) -> list:
    """Prefer exact kernel keys over launcher stems for graph replay markers."""
    markers: list = []
    for e in ops or ():
        e = e or {}
        stem = e.get("stem") or ""
        sig = e.get("sig") or ""
        if not sig:
            continue
        kernels = e.get("kernels")
        if kernels is not None:
            for node in kernels or ():
                key = (node or {}).get("key") or ""
                if key:
                    markers.append(("exact", key, sig))
                elif stem:
                    markers.append(("stem", stem, sig))
        elif stem:
            markers.append(("stem", stem, sig))
    return markers


_REPLAY_MARKER_CACHE: dict = {}


def _discard_graph_state(gid: "str | None") -> None:
    if gid is None:
        return
    with _DTYPE_LOCK:
        _DTYPE_OBS["capture_graphs"].pop(gid, None)
    _REPLAY_MARKER_CACHE.pop(gid, None)
    _clear_graph_node_name_cache(gid)


def _observer_replayed(gid: str) -> None:
    """Keep graph identity across a reset between replay and trace export."""
    graph = _DTYPE_OBS["capture_graphs"].get(gid)
    if graph is None:
        return
    graph["replays"] += 1
    if not _ACTIVE_WINDOWS:
        return
    now = time.time_ns()
    with _DTYPE_LOCK:
        for record in _ACTIVE_WINDOWS.values():
            window = record["window"]
            counts, events = window["graph_replays"], window["events"]
            counts[gid] = counts.get(gid, 0) + 1
            if graph.get("ops_ref"):
                record["observations"]["graphs"][gid] = [graph["ops_ref"], counts[gid]]
            if len(events["graph_replays"]) < _OBSERVER_LOG_LIMIT:
                events["graph_replays"].append([now, gid])
            else:
                events["dropped"] += 1


def _emit_graph_replay_markers(gid: str) -> None:
    phase2 = _is_phase2()
    with _DTYPE_LOCK:
        g = _DTYPE_OBS["capture_graphs"].get(gid)
        if not g:
            return
        g["replays"] += 1
        if phase2:
            pairs = _REPLAY_MARKER_CACHE.get(gid)
            if pairs is None:
                try:
                    pairs = _select_replay_markers(g["ops"])
                except Exception:
                    pairs = []
                _REPLAY_MARKER_CACHE[gid] = pairs
        else:
            pairs = ()

    if not phase2:
        _bump_dirty()
        return
    for kind, owner, sig in pairs:
        if kind == "exact":
            _emit_graph_shape_marker(owner, sig)
        else:
            _emit_shape_marker(owner, sig)


def _triton_kernel_name(fn) -> "str | None":
    name = getattr(fn, "__name__", None)
    if not name:
        inner = getattr(fn, "fn", None)
        name = getattr(inner, "__name__", None)
    return name


def _compiled_kernel_name(compiled) -> "str | None":
    """Triton specializations can use device symbols distinct from their Python names."""
    name = getattr(compiled, "name", None)
    if not isinstance(name, str):
        name = getattr(getattr(compiled, "metadata", None), "name", None)
    if not isinstance(name, str):
        return None
    name = name.strip().lstrip("@")
    return name or None


def _record_triton(fn, args, kwargs, kernels: "list[dict] | None" = None, compiled=None) -> None:
    if _OBSERVE_ONLY and not _ACTIVE_WINDOWS and not getattr(_CAPTURE_TLS, "stack", None):
        return
    name = _triton_kernel_name(fn)
    if not name:
        return
    vals = list(args) + (list(kwargs.values()) if kwargs else [])
    seen, sig, shapes = _tensor_summary(vals)
    device_name = _compiled_kernel_name(compiled)
    capturing = getattr(_CAPTURE_TLS, "stack", None)
    if not _OBSERVER_MODE:
        _emit_shape_marker(device_name or name, sig)

    if kernels != [] and capturing:
        _capture_record(f"triton::{name}", name, sig, seen, shapes, kernels)

    if not seen and not sig:
        return
    with _DTYPE_LOCK:
        if seen:
            for owner in dict.fromkeys((name, device_name or name)):
                _record_operands("triton", owner, seen)
    _bump_dirty()


def _triton_observation_count() -> int:
    """Track nested Triton launches per thread to avoid double counting."""
    return int(getattr(_CAPTURE_TLS, "triton_observations", 0))


def _observe_triton_launch(fn, args, kwargs, compiled=None) -> None:
    try:
        _record_triton(fn, args, kwargs,
                       _claim_captured_kernel_nodes() if getattr(_CAPTURE_TLS, "stack", None) else None, compiled)
    finally:
        _CAPTURE_TLS.triton_observations = _triton_observation_count() + 1


def _patch_triton_jit() -> bool:
    if not (_dtype_dir() or _is_phase2()):
        return True
    jit_mod = sys.modules.get("triton.runtime.jit")
    JITFunction = getattr(jit_mod, "JITFunction", None) if jit_mod else None
    if JITFunction is None:
        return False
    if not getattr(JITFunction, "_profilelens_dtype_patched", False):
        orig_run = JITFunction.run

        def _run(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            if not _OBSERVER_MODE or getattr(_CAPTURE_TLS, "stack", None):
                _record_unhooked_nodes()
            result = orig_run(self, *args, **kwargs)
            try:
                _observe_triton_launch(self, args, kwargs, result)
            except Exception:
                pass
            return result

        JITFunction.run = _run
        JITFunction._profilelens_dtype_patched = True  # type: ignore[attr-defined]
    return True


def _patch_triton_autotuner() -> bool:
    if not (_dtype_dir() or _is_phase2()):
        return True
    auto_mod = sys.modules.get("triton.runtime.autotuner")
    Autotuner = getattr(auto_mod, "Autotuner", None) if auto_mod else None
    if Autotuner is None:
        return False
    if not getattr(Autotuner, "_profilelens_dtype_patched", False):
        orig_arun = Autotuner.run

        def _arun(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            observations_before = _triton_observation_count()
            _record_unhooked_nodes()
            result = orig_arun(self, *args, **kwargs)
            if _triton_observation_count() == observations_before:
                try:
                    _observe_triton_launch(getattr(self, "fn", self), args, kwargs)
                except Exception:
                    pass
            return result

        Autotuner.run = _arun
        Autotuner._profilelens_dtype_patched = True  # type: ignore[attr-defined]
    return True


class _NamedKernel:
    """Carry the compiled device name through the Triton launch hook."""

    __slots__ = ("__name__",)

    def __init__(self, name: str) -> None:
        self.__name__ = name


def _inductor_kernel_name(tuner) -> "str | None":
    meta = getattr(tuner, "inductor_meta", None)
    name = meta.get("kernel_name") if isinstance(meta, dict) else None
    return name or _triton_kernel_name(getattr(tuner, "fn", None))


def _patch_inductor_launcher() -> bool:
    """Inductor's static launchers can bypass Triton's JIT and autotuner hooks."""
    if not (_dtype_dir() or _is_phase2()):
        return True
    mod = sys.modules.get("torch._inductor.runtime.triton_heuristics")
    tuner_cls = getattr(mod, "CachingAutotuner", None) if mod else None
    if tuner_cls is None:
        return False
    if not getattr(tuner_cls, "_profilelens_dtype_patched", False):
        orig_run = tuner_cls.run

        def _run(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            if kwargs.get("benchmark_run"):
                return orig_run(self, *args, **kwargs)
            observations_before = _triton_observation_count()
            _record_unhooked_nodes()
            result = orig_run(self, *args, **kwargs)
            if _triton_observation_count() == observations_before:
                try:
                    name = _inductor_kernel_name(self)
                    if name:
                        launch_kwargs = {k: v for k, v in kwargs.items() if k != "stream"}
                        _observe_triton_launch(_NamedKernel(name), args, launch_kwargs)
                except Exception:
                    pass
            return result

        tuner_cls.run = _run
        tuner_cls._profilelens_dtype_patched = True  # type: ignore[attr-defined]
    return True


def _flydsl_fn_name(fn) -> "str | None":
    inner = getattr(fn, "func", None)
    return getattr(inner, "__name__", None) or getattr(fn, "__name__", None)


def _flydsl_named_args(fn, args, kwargs) -> list:
    """Bind launch arguments to the wrapped function's parameter names."""
    func = getattr(fn, "func", None) or fn
    try:
        import inspect
        sig = inspect.signature(func)
        bound = sig.bind(*args, **(kwargs or {}))
        bound.apply_defaults()
        out: list = []
        for pname, val in bound.arguments.items():
            kind = sig.parameters[pname].kind
            if kind == inspect.Parameter.VAR_POSITIONAL:
                out.extend((f"{pname}[{i}]", v) for i, v in enumerate(val))
            elif kind == inspect.Parameter.VAR_KEYWORD:
                out.extend((str(k), v) for k, v in val.items())
            else:
                out.append((pname, val))
        return out
    except Exception:
        return ([(f"arg{i}", v) for i, v in enumerate(args)]
                + [(str(k), v) for k, v in (kwargs or {}).items()])


def _flydsl_shape_signature(per_arg: list) -> str:
    class _S:
        __slots__ = ("shape",)
        def __init__(self, s): self.shape = s
    return _shape_signature_from_values(
        _S(shp) for _name, _label, shp in per_arg if shp is not None
    )


_FLYDSL_PTR_PATHS: dict = {}


def _flydsl_kernel_symbols(artifact) -> tuple:
    """Extract exact device symbols from the compiled FlyDSL module."""
    if artifact is None:
        return ()
    cached = getattr(artifact, "_profilelens_kernels", None)
    if cached is not None:
        return cached
    names: list = []
    try:
        import re

        text = getattr(artifact, "_ir_text", None) or ""
        names = re.findall(r'gpu\.kernel_metadata<"([^"]+)"', text)
        if not names:
            for quoted, bare in re.findall(
                r'gpu\.launch_func[^\n@]*@[\w.$-]+::@(?:"([^"]+)"|([\w.$]+))', text
            ):
                names.append(quoted or bare)
    except Exception:
        names = []
    result = tuple(dict.fromkeys(n for n in names if n))
    try:
        artifact._profilelens_kernels = result
    except Exception:
        pass
    return result


def _flydsl_pointer_value(v) -> "int | None":
    """Unwrap device pointers passed as raw integers, c_void_p or PointerJitArg."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if v >= (1 << 32) else None
    inner = getattr(v, "pointer", None)
    if inner is not None:
        v = inner
    if isinstance(v, ctypes.c_void_p):
        return int(v.value) if v.value else None
    return None


def _flydsl_follow(root, path):
    value = root
    for kind, key in path:
        if kind == "attr":
            value = vars(value)[key]
        else:
            value = value[key]
    return value


def _flydsl_resolve_pointers(ptrs: set, cache_key, first_frame: int = 2) -> dict:
    """Match raw launch addresses to live tensors in caller frames by exact data_ptr()."""
    found: dict = {}
    torch = sys.modules.get("torch")
    tensor_cls = getattr(torch, "Tensor", None)
    if not ptrs or tensor_cls is None:
        return found
    own = os.path.dirname(os.path.abspath(__file__))
    marker = f"{os.sep}flydsl{os.sep}compiler{os.sep}"
    frames = []
    try:
        frame = sys._getframe(first_frame)
    except ValueError:
        return found
    while frame is not None and len(frames) < 6:
        filename = frame.f_code.co_filename
        if not (filename.startswith(own) or marker in filename):
            frames.append(frame)
        frame = frame.f_back
    key = (cache_key, tuple(id(f.f_code) for f in frames))
    cached = _FLYDSL_PTR_PATHS.get(key)
    if cached:
        try:
            for index, name, path in cached:
                value = _flydsl_follow(frames[index].f_locals[name], path)
                address = value.data_ptr()
                if address in ptrs:
                    found[address] = value
        except Exception:
            found.clear()
        if len(found) == len(ptrs):
            return found
        found.clear()
    paths: list = []
    budget = [6000]

    def visit(value, index, name, path, depth):
        if budget[0] <= 0 or len(found) == len(ptrs):
            return
        budget[0] -= 1
        if isinstance(value, tensor_cls):
            try:
                address = value.data_ptr()
            except Exception:
                return
            if address in ptrs and address not in found:
                found[address] = value
                paths.append((index, name, path))
        elif depth >= 2:
            return
        elif isinstance(value, (list, tuple)):
            if len(value) <= 256:
                for i, item in enumerate(value):
                    visit(item, index, name, path + (("item", i),), depth + 1)
        elif isinstance(value, dict):
            if len(value) <= 256:
                for k, item in value.items():
                    visit(item, index, name, path + (("item", k),), depth + 1)
        elif depth == 0 and not isinstance(value, (type, str, bytes, int, float)):
            attrs = getattr(value, "__dict__", None)
            if isinstance(attrs, dict) and len(attrs) <= 512:
                for k, item in attrs.items():
                    visit(item, index, name, path + (("attr", k),), depth + 1)

    for index, frame in enumerate(frames):
        try:
            local_items = list(frame.f_locals.items())
        except Exception:
            continue
        for name, value in local_items:
            visit(value, index, name, (), 0)
        if len(found) == len(ptrs):
            break
    if paths and len(_FLYDSL_PTR_PATHS) < 4096:
        _FLYDSL_PTR_PATHS[key] = paths
    return found


def _record_flydsl(fn, named, kernels, artifact) -> None:
    if _OBSERVE_ONLY and not _ACTIVE_WINDOWS and not getattr(_CAPTURE_TLS, "stack", None):
        return
    symbols = _flydsl_kernel_symbols(artifact)
    stems = list(symbols) or [_graph.flydsl_stem(_flydsl_fn_name(fn))]
    stems = [stem for stem in stems if stem]
    if not stems:
        return
    pointers = {}
    for name, v in named:
        if not (hasattr(v, "dtype") and hasattr(v, "shape")):
            address = _flydsl_pointer_value(v)
            if address is not None:
                pointers[name] = address
    resolved = {}
    if pointers:
        try:
            resolved = _flydsl_resolve_pointers(set(pointers.values()), id(fn))
        except Exception:
            resolved = {}
    seen: dict = {}
    shapes: list = []
    per_arg: list = []
    for name, v in named:
        if name in pointers:
            v = resolved.get(pointers[name])
            if v is None:
                continue
        raw = str(getattr(v, "dtype", ""))
        dt = _worker_dtype(raw)
        try:
            # Convert FlyDSL dimension objects to plain integers before serialization.
            shp = [int(d) for d in v.shape]
        except Exception:
            shp = None
        if dt is not None:
            seen[dt] = seen.get(dt, 0) + 1
            if shp is not None:
                shapes.append(shp)
        if shp is not None:
            per_arg.append((name, dt or raw.replace("torch.", "") or "?", shp))
    if not seen and not per_arg:
        return

    try:
        sig = _flydsl_shape_signature(per_arg)
    except Exception:
        sig = ""

    if kernels != []:
        _capture_record(f"flydsl::{stems[0]}", stems[0], sig, seen, shapes, kernels)

    with _DTYPE_LOCK:
        for stem in stems:
            _record_operands("flydsl", stem, seen)
            if _OBSERVE_ONLY:
                continue
            abucket = _DTYPE_OBS["flydsl_args"].setdefault(stem, {})
            for name, label, shp in per_arg:
                e = abucket.get(name)
                if e is None:
                    e = {"dtype": label, "shapes": [], "count": 0}
                    abucket[name] = e
                e["count"] += 1
                if shp not in e["shapes"] and len(e["shapes"]) < 64:
                    e["shapes"].append(shp)
    _bump_dirty()

    if _OBSERVER_MODE:
        return
    for stem in stems:
        _emit_shape_marker(stem, sig)


def _patch_flydsl_jit() -> bool:
    """Observe both direct FlyDSL launches and cached compiled callables."""
    mod = sys.modules.get("flydsl.compiler.jit_function")
    jit = getattr(mod, "JitFunction", None)
    compiled = getattr(mod, "CompiledFunction", None)
    if jit is None:
        return False
    if getattr(jit, "_profilelens_dtype_patched", False):
        return True

    def before():
        try:
            _record_unhooked_nodes()
        except Exception:
            pass

    def observe(fn, args, kwargs, *, artifact=None, cached=False):
        try:
            if cached:
                names = getattr(artifact, "_profilelens_args", ())
                named = [(names[i] if i < len(names) else f"arg{i}", arg) for i, arg in enumerate(args)]
                named.extend(kwargs.items())
            else:
                named = _flydsl_named_args(fn, args, kwargs)
                cache = getattr(fn, "_mem_cache", None)
                if artifact is None and isinstance(cache, dict) and len(cache) == 1:
                    artifact = next(iter(cache.values()))
                # Keeping the compiled callable alive would also retain its GPU module.
                if artifact is not None:
                    try:
                        artifact._profilelens_args = tuple(name for name, _ in named)
                    except AttributeError:
                        pass
            _record_flydsl(fn, named, _claim_captured_kernel_nodes(), artifact)
        except Exception:
            pass

    dispatch = getattr(jit, "_compile_or_execute", None)
    if dispatch is not None:
        # JIT and compile-with-execution share this dispatch path.
        def dispatch_call(self, args, kwargs, *, execute, return_compiled=False):
            if execute:
                before()
            result = dispatch(self, args, kwargs, execute=execute, return_compiled=return_compiled)
            if execute and (not return_compiled or getattr(result, "_call_state", None) is not None):
                observe(self, args, kwargs, artifact=getattr(result, "_keepalive", None))
            return result

        jit._compile_or_execute = dispatch_call
    else:
        direct = jit.__call__

        def jit_call(self, *args, **kwargs):
            before()
            result = direct(self, *args, **kwargs)
            observe(self, args, kwargs)
            return result

        jit.__call__ = jit_call

    if compiled is not None:
        launch = compiled.__call__

        def cached_call(self, *args, **kwargs):
            before()
            result = launch(self, *args, **kwargs)
            observe(self, args, kwargs, artifact=getattr(self, "_keepalive", None), cached=True)
            return result

        compiled.__call__ = cached_call

    jit._profilelens_dtype_patched = True
    return True


_CAPTURE_DISPATCH_TLS = threading.local()


def _record_extension_call(op: str, args, kwargs) -> bool:
    """Associate kernels launched outside the PyTorch dispatcher with their extension call."""
    if _active_capture_gid() is None:
        return False
    kernels = _claim_captured_kernel_nodes()
    if kernels == []:
        return False
    values = list(args) + (list(kwargs.values()) if kwargs else [])
    seen, signature, shapes = _tensor_summary(values)
    _capture_record(op, "", signature, seen, shapes, kernels)
    return True


def _hook_extension_function(wrapped, op: str):
    """Record extension inputs even when called inside a PyTorch operator."""
    import functools

    @functools.wraps(wrapped)
    def _call(*args, **kwargs):  # type: ignore[no-untyped-def]
        if _OBSERVER_MODE:
            if not getattr(_CAPTURE_TLS, "stack", None):
                return wrapped(*args, **kwargs)
        elif _active_capture_gid() is None:
            return wrapped(*args, **kwargs)
        try:
            _record_unhooked_nodes()
        except Exception:
            pass
        result = wrapped(*args, **kwargs)
        try:
            _record_extension_call(op, args, kwargs)
        except Exception:
            pass
        return result

    _call._profilelens_extension_hook = True  # type: ignore[attr-defined]
    return _call


def _patch_aiter_compile_ops() -> bool:
    """Patch AITER's compile_ops decorator before modules bind their compiled functions."""
    if not (_dtype_dir() or _is_phase2()):
        return True
    core = sys.modules.get("aiter.jit.core")
    original = getattr(core, "compile_ops", None) if core is not None else None
    if original is None:
        return False  # Retry after module initialization.
    if getattr(original, "_profilelens_patched", False):
        return True

    def compile_ops(*decorator_args, **decorator_kwargs):  # type: ignore[no-untyped-def]
        decorator = original(*decorator_args, **decorator_kwargs)

        def _decorate(func):  # type: ignore[no-untyped-def]
            compiled = decorator(func)
            name = getattr(func, "__name__", None) or "operation"
            try:
                return _hook_extension_function(compiled, f"aiter::{name}")
            except Exception:
                return compiled

        return _decorate

    compile_ops._profilelens_patched = True  # type: ignore[attr-defined]
    compile_ops.__wrapped__ = original  # type: ignore[attr-defined]
    core.compile_ops = compile_ops
    return True


_TEMPLATE_OPERATION_PACKAGE = "csrc.cpp_itfs."


def _hook_aiter_template_module(module, executed: bool = False) -> int:
    """Hook template entry points that bypass AITER's compile_ops decorator."""
    name = getattr(module, "__name__", "") or ""
    if not name.startswith(_TEMPLATE_OPERATION_PACKAGE):
        return 0
    if getattr(module, "_profilelens_template_hooked", False):
        return 0
    if not executed and getattr(getattr(module, "__spec__", None), "_initializing", False):
        return 0
    if not callable(getattr(module, "compile", None)):
        return 0
    hooked = 0
    for attr, value in list(vars(module).items()):
        if attr.startswith("_") or attr == "compile":
            continue
        if not isinstance(value, types.FunctionType) or value.__module__ != name:
            continue
        if getattr(value, "_profilelens_extension_hook", False):
            continue
        try:
            setattr(module, attr, _hook_extension_function(value, f"aiter::{attr}"))
            hooked += 1
        except Exception:
            pass
    try:
        module._profilelens_template_hooked = True
    except Exception:
        pass
    return hooked


def _hook_imported_template_modules(name: str, module, fromlist) -> None:
    """Patch imported template functions before the caller binds their names."""
    found = getattr(module, "__name__", "") or ""
    if not (
        name.startswith(_TEMPLATE_OPERATION_PACKAGE)
        or found.startswith(_TEMPLATE_OPERATION_PACKAGE)
        or (found + ".") == _TEMPLATE_OPERATION_PACKAGE
    ):
        return
    candidates = [module, sys.modules.get(name)]
    for item in fromlist or ():
        candidates.append(sys.modules.get(f"{found}.{item}"))
    for candidate in candidates:
        if candidate is not None:
            _hook_aiter_template_module(candidate)


def _tilelang_kernel_name(kernel) -> str:
    func = getattr(kernel, "prim_func", None)
    try:
        symbol = func.attrs["global_symbol"]
        if symbol:
            return str(symbol)
    except Exception:
        pass
    return str(getattr(func, "__name__", "") or "kernel")


def _compiled_graph_call(original, *, tilelang=False):
    """Attribute graph nodes once per TileLang or TVM call across nested wrappers."""
    def __call__(self, *args, **kwargs):
        if _active_capture_gid() is None:
            return original(self, *args, **kwargs)
        depth = getattr(_CAPTURE_TLS, "extension_depth", 0)
        if not tilelang:
            try:
                launches = not depth and bool(_shape_signature_from_values(args))
            except Exception:
                launches = False
            if not launches:
                return original(self, *args, **kwargs)
        try:
            _record_unhooked_nodes()
        except Exception:
            pass
        _CAPTURE_TLS.extension_depth = depth + 1
        try:
            result = original(self, *args, **kwargs)
        finally:
            _CAPTURE_TLS.extension_depth = depth
        try:
            op = (f"tilelang::{_tilelang_kernel_name(self)}" if tilelang
                  else "tvm_ffi::" + (_TVM_FFI_FUNCTION_NAMES.get(id(self)) or "function"))
            _record_extension_call(op, args, kwargs)
        except Exception:
            pass
        return result

    __call__.__wrapped__ = original
    return __call__


def _patch_tilelang_kernel() -> bool:
    module = sys.modules.get("tilelang.jit.kernel")
    kernel_class = getattr(module, "JITKernel", None) if module is not None else None
    if kernel_class is None:
        return False
    if getattr(kernel_class, "_profilelens_patched", False):
        return True
    kernel_class.__call__ = _compiled_graph_call(kernel_class.__call__, tilelang=True)
    kernel_class._profilelens_patched = True  # type: ignore[attr-defined]
    return True


# TVM FFI callables expose their names only at lookup.
_TVM_FFI_FUNCTION_NAMES: dict = {}


def _patch_tvm_ffi_functions() -> bool:
    """Observe TVM graph launches outside the PyTorch dispatcher."""
    core = sys.modules.get("tvm_ffi.core")
    module = sys.modules.get("tvm_ffi.module")
    function_class = getattr(core, "Function", None) if core is not None else None
    module_class = getattr(module, "Module", None) if module is not None else None
    if function_class is None or module_class is None:
        return False
    if getattr(function_class, "_profilelens_patched", False):
        return True
    original_get = getattr(module_class, "get_function", None)
    try:
        function_class.__call__ = _compiled_graph_call(function_class.__call__)
        function_class._profilelens_patched = True  # type: ignore[attr-defined]
    except (TypeError, AttributeError):
        return True  # Some extension types disallow attribute assignment.
    if original_get is not None:
        def get_function(self, name, *args, **kwargs):  # type: ignore[no-untyped-def]
            function = original_get(self, name, *args, **kwargs)
            try:
                _TVM_FFI_FUNCTION_NAMES[id(function)] = str(name)
            except Exception:
                pass
            return function

        try:
            module_class.get_function = get_function
        except (TypeError, AttributeError):
            pass
    return True


def _make_capture_dtype_mode():
    from torch.utils._python_dispatch import TorchDispatchMode  # type: ignore[import-not-found]

    class _CaptureDtypeMode(TorchDispatchMode):  # type: ignore[misc]
        # Mark this observer as infrastructure so torch.compile stays active.
        @classmethod
        def is_infra_mode(cls):  # PyTorch through 2.11
            return True

        @classmethod
        def ignore_compile_internals(cls):  # Newer PyTorch releases
            return True

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            for tensor_type in types:
                if tensor_type.__name__ == "FakeTensor":
                    # Symbolic tracing launches no GPU work.
                    return func(*args, **(kwargs or {}))
            if getattr(self, "_profilelens_retired", False):
                return func(*args, **(kwargs or {}))
            _record_unhooked_nodes()
            # Track dispatch depth so nested graph boundaries defer changes to the mode stack.
            depth = int(getattr(_CAPTURE_DISPATCH_TLS, "depth", 0))
            _CAPTURE_DISPATCH_TLS.depth = depth + 1
            gid_before = _active_capture_gid()
            enclosing = getattr(_CAPTURE_DISPATCH_TLS, "enclosing", None)
            if enclosing is None:
                enclosing = _CAPTURE_DISPATCH_TLS.enclosing = []
            try:
                running = getattr(func, "_overloadpacket", func)
                enclosing.append((
                    str(getattr(running, "_qualified_op_name", None) or f"aten::{getattr(running, '__name__', running)}"),
                    list(args) + (list(kwargs.values()) if kwargs else [])))
                pushed = True
            except Exception:
                pushed = False
            try:
                result = func(*args, **(kwargs or {}))
            finally:
                _CAPTURE_DISPATCH_TLS.depth = depth
                if pushed:
                    enclosing.pop()
            if _active_capture_gid() != gid_before:
                # A kernel between capture segments is an eager launch.
                return result
            try:
                kernels = _claim_captured_kernel_nodes()
                pkt = getattr(func, "_overloadpacket", func)
                opname = str(getattr(pkt, "__name__", pkt))
                qualified = getattr(pkt, "_qualified_op_name", None) or f"aten::{opname}"
                vals = list(args) + (list(kwargs.values()) if kwargs else [])
                seen, signature, shapes = _tensor_summary(vals)
                if kernels and not signature:
                    # For tensor factories, the output supplies the launch shape.
                    of_result, signature, shapes = _tensor_summary([result])
                    for dt, cnt in of_result.items():
                        seen[dt] = seen.get(dt, 0) + cnt
                _capture_record(str(qualified), "", signature, seen, shapes, kernels)
            except Exception:
                pass
            return result

    return _CaptureDtypeMode


def _patch_graph_capture() -> bool:
    """Collect inputs at capture and associate them with replayed nodes."""
    if not (_dtype_dir() or _is_phase2()):
        return True
    if "torch.cuda" not in sys.modules:
        return False
    torch = sys.modules.get("torch")
    cg_cls = getattr(getattr(torch, "cuda", None), "CUDAGraph", None)
    if cg_cls is None:
        return False

    if getattr(cg_cls, "_profilelens_dtype_patched", False):
        return True
    try:
        mode_cls = _make_capture_dtype_mode()
    except Exception:
        return False

    orig_begin = cg_cls.capture_begin
    orig_end = cg_cls.capture_end
    orig_replay = getattr(cg_cls, "replay", None)
    orig_reset = getattr(cg_cls, "reset", None)
    active: dict = {}

    def _begin(self, *a, **k):  # type: ignore[no-untyped-def]
        _discard_graph_state(getattr(self, "_profilelens_gid", None))
        gid = _next_graph_id()
        self._profilelens_gid = gid  # type: ignore[attr-defined]
        _capture_push(gid)
        with _DTYPE_LOCK:
            _DTYPE_OBS["capture_graphs"].setdefault(gid, {"ops": [], "replays": 0})
        try:
            parked = getattr(_CAPTURE_DISPATCH_TLS, "parked", None)
            _CAPTURE_DISPATCH_TLS.parked = None
            if parked is not None and int(getattr(_CAPTURE_DISPATCH_TLS, "depth", 0)) > 0:
                # Reuse the parked mode when a single operator crosses capture boundaries.
                active[id(self)] = parked
            else:
                if parked is not None:
                    parked._profilelens_retired = True  # type: ignore[attr-defined]
                m = mode_cls()
                m.__enter__()
                active[id(self)] = m
        except Exception:
            pass
        try:
            return orig_begin(self, *a, **k)
        except BaseException:
            m = active.pop(id(self), None)
            if m is not None and int(getattr(_CAPTURE_DISPATCH_TLS, "depth", 0)) > 0:
                _CAPTURE_DISPATCH_TLS.parked = m
            elif m is not None:
                try:
                    m.__exit__(*sys.exc_info())
                except Exception:
                    pass
            _capture_pop()
            _discard_graph_state(gid)
            try:
                del self._profilelens_gid
            except Exception:
                pass
            raise

    def _end(self, *a, **k):  # type: ignore[no-untyped-def]
        gid = getattr(self, "_profilelens_gid", None)
        if gid is not None:
            try:
                _record_unhooked_nodes()
            except Exception:
                pass
            try:
                _apply_graph_plan(gid)
            except Exception:
                pass
        end_exc = (None, None, None)
        try:
            res = orig_end(self, *a, **k)
        except BaseException:
            end_exc = sys.exc_info()
            if gid is not None:
                _discard_graph_state(gid)
                try:
                    del self._profilelens_gid
                except Exception:
                    pass
            raise
        finally:
            m = active.pop(id(self), None)
            if m is not None and int(getattr(_CAPTURE_DISPATCH_TLS, "depth", 0)) > 0:
                # PyTorch restores the mode when this operator returns.
                _CAPTURE_DISPATCH_TLS.parked = m
            elif m is not None:
                try:
                    m.__exit__(*end_exc)
                except Exception:
                    pass
            _clear_graph_node_name_cache(gid)
            _capture_pop()
            if end_exc[0] is None:
                _share_graph_ops(gid)
        return res

    def _replay(self, *a, **k):  # type: ignore[no-untyped-def]
        result = orig_replay(self, *a, **k)
        gid = getattr(self, "_profilelens_gid", None)
        if gid is not None:
            if _OBSERVER_MODE:
                _observer_replayed(gid)
                return result
            try:
                _emit_graph_replay_markers(gid)
            except Exception:
                pass
        return result

    def _reset(self, *a, **k):  # type: ignore[no-untyped-def]
        result = orig_reset(self, *a, **k)
        gid = getattr(self, "_profilelens_gid", None)
        _discard_graph_state(gid)
        try:
            del self._profilelens_gid
        except Exception:
            pass
        return result

    cg_cls.capture_begin = _begin
    cg_cls.capture_end = _end
    if orig_replay is not None:
        cg_cls.replay = _replay
    if orig_reset is not None:
        cg_cls.reset = _reset
    cg_cls._profilelens_dtype_patched = True  # type: ignore[attr-defined]
    return True


def _install_dtype_hooks() -> None:
    if _kineto_off() and os.environ.get("PROFILELENS_ARM_FILE") and not _dtype_dir():
        # Caller-managed replay uses the original trace's operands and needs only boundary hooks.
        return
    if not (_dtype_dir() or _is_phase2()):
        return
    if getattr(sys, "_profilelens_dtype_installed", False):
        return
    sys._profilelens_dtype_installed = True  # type: ignore[attr-defined]
    for mod_key, patch_fn in (
        ("triton.runtime.jit", _patch_triton_jit),
        ("triton.runtime.autotuner", _patch_triton_autotuner),
        ("torch._inductor.runtime.triton_heuristics", _patch_inductor_launcher),
        ("flydsl.compiler.jit_function", _patch_flydsl_jit),
        ("aiter.jit.core", _patch_aiter_compile_ops),
        ("tilelang.jit.kernel", _patch_tilelang_kernel),
        ("tvm_ffi.module", _patch_tvm_ffi_functions),
        ("torch.cuda", _patch_graph_capture),
    ):
        if not (mod_key in sys.modules and patch_fn()):
            _PENDING_PATCHES[mod_key] = patch_fn
    _TEMPLATE_HOOKS[0] = True
    for loaded in list(sys.modules.values()):
        try:
            _hook_aiter_template_module(loaded)
        except Exception:
            pass
    _install_import_hook()
    if not _OBSERVE_ONLY:
        atexit.register(_write_dtype_sidecar)


_TEMPLATE_HOOKS = [False]
_PENDING_PATCHES: dict[str, callable] = {  # type: ignore[type-arg]
    "torch.profiler": _patch_torch_profiler_both,
    "torch.cuda.profiler": _patch_torch_cuda_profiler,
}


def _run_pending_patches(ready=None) -> None:
    """Defer patches for modules still initializing during a nested import."""
    for name, patch in list(_PENDING_PATCHES.items()):
        module = sys.modules.get(name)
        importing = getattr(getattr(module, "__spec__", None), "_initializing", False)
        if module is None or (module is not ready and importing):
            continue
        try:
            if patch():
                _PENDING_PATCHES.pop(name, None)
        except Exception:
            _PENDING_PATCHES.pop(name, None)


class _HookLoader:
    """Patch a watched module before callers bind its functions."""

    def __init__(self, loader):  # type: ignore[no-untyped-def]
        self._profilelens_loader = loader

    def __getattr__(self, name):  # type: ignore[no-untyped-def]
        return getattr(self._profilelens_loader, name)

    def create_module(self, spec):  # type: ignore[no-untyped-def]
        create = getattr(self._profilelens_loader, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module):  # type: ignore[no-untyped-def]
        self._profilelens_loader.exec_module(module)
        try:
            if module.__name__.startswith(_TEMPLATE_OPERATION_PACKAGE):
                _hook_aiter_template_module(module, executed=True)
            else:
                _run_pending_patches(ready=module)
        except Exception:
            pass


class _ImportWatch:
    """Watch first imports without adding frames to repeated imports in the measured loop."""

    _busy = threading.local()

    @classmethod
    def find_spec(cls, name, path=None, target=None):  # type: ignore[no-untyped-def]
        if getattr(cls._busy, "on", False):
            return None
        cls._busy.on = True
        try:
            if _PENDING_PATCHES:
                _run_pending_patches()
            if name in ("torch.profiler", "torch.cuda.profiler") or (
                    _TEMPLATE_HOOKS[0] and name.startswith(_TEMPLATE_OPERATION_PACKAGE)):
                spec = importlib.machinery.PathFinder.find_spec(name, path)
                loader = getattr(spec, "loader", None)
                if spec is not None and loader is not None and hasattr(loader, "exec_module"):
                    spec.loader = _HookLoader(loader)
                    return spec
        except Exception:
            pass
        finally:
            cls._busy.on = False
        return None


def _install_import_hook() -> None:
    if getattr(sys, "_profilelens_import_hook_installed", False):
        return
    sys._profilelens_import_hook_installed = True  # type: ignore[attr-defined]
    if _OBSERVER_MODE:
        # Preserve custom import finders.
        index = next((i for i, finder in enumerate(sys.meta_path)
                      if finder is importlib.machinery.PathFinder), len(sys.meta_path))
        sys.meta_path.insert(index, _ImportWatch)
        return

    orig_import = builtins.__import__
    tls = threading.local()

    def _wrapped(name, globals=None, locals=None, fromlist=(), level=0):
        module = orig_import(name, globals, locals, fromlist, level)
        if _TEMPLATE_HOOKS[0] and ("cpp_itfs" in name or "cpp_itfs" in (getattr(module, "__name__", "") or "")):
            try:
                _hook_imported_template_modules(name, module, fromlist)
            except Exception:
                pass
        if not _PENDING_PATCHES:
            return module
        if getattr(tls, "in_hook", False):
            return module
        tls.in_hook = True
        try:
            _run_pending_patches()
        finally:
            tls.in_hook = False
        return module

    _wrapped.__wrapped__ = orig_import  # type: ignore[attr-defined]
    builtins.__import__ = _wrapped  # type: ignore[assignment]


# Delay SIGKILL only for verified workers while the profiler flushes counter files.
_EXIT_REQUEST = "exit_request_signal"
_EXIT_HANDLER: dict = {}
_LEAVING_PID: "int | None" = None


def _signal_handler_address(signum: int) -> "int | None":
    """Read the native handler pointer from the first field of struct sigaction."""
    try:
        if "libc" not in _EXIT_HANDLER:
            _EXIT_HANDLER["libc"] = ctypes.CDLL(None)
        found = ctypes.create_string_buffer(256)
        if _EXIT_HANDLER["libc"].sigaction(int(signum), None, found) != 0:
            return None
        return int.from_bytes(found.raw[:ctypes.sizeof(ctypes.c_void_p)], sys.byteorder)
    except Exception:
        return None


def _check_exit_request() -> None:
    """Withdraw exit support if the worker's handler has been replaced."""
    installed = _EXIT_HANDLER.get("address")
    if installed is None or not _AUDIT.get(_EXIT_REQUEST):
        return
    import signal

    number = int(_AUDIT[_EXIT_REQUEST])
    if _signal_handler_address(number) != installed or signal.getsignal(number) is not _on_exit_request:
        _AUDIT.pop(_EXIT_REQUEST, None)
        _AUDIT["exit_request_handler"] = (  # type: ignore[assignment]
            "replaced by another handler of the signal: no request is sent to this process")


def _mark_leaving() -> None:
    """Mark normal shutdown before any other shim exit callback runs."""
    global _LEAVING_PID
    _LEAVING_PID = os.getpid()


def _on_exit_request(_signum, _frame) -> None:  # type: ignore[no-untyped-def]
    if _LEAVING_PID == os.getpid() or _FINALIZING_PID == os.getpid():
        # Avoid reentering finalizers or interrupting a pending audit write.
        return
    _AUDIT["exit_requests"] = int(_AUDIT.get("exit_requests", 0)) + 1
    _profilelens_force_rocprof_finalize()
    os._exit(0)


def _install_exit_request() -> None:
    """Claim SIGUSR2 only when the process still uses its default handler."""
    import signal

    try:
        if signal.getsignal(signal.SIGUSR2) is not signal.SIG_DFL:
            return
        signal.signal(signal.SIGUSR2, _on_exit_request)
    except (ValueError, OSError, AttributeError):
        return
    atexit.register(_mark_leaving)
    _EXIT_HANDLER["address"] = _signal_handler_address(int(signal.SIGUSR2))
    _AUDIT[_EXIT_REQUEST] = int(signal.SIGUSR2)
    _write_audit_now()


def _exit_seconds(name: str) -> float:
    try:
        return max(0.0, float(os.environ.get(name, "0") or 0))
    except ValueError:
        return 0.0


def _exit_work(pid: int) -> "dict | None":
    """Verify the worker opened a region in this run and its PID has not been reused."""
    audit_dir = os.environ.get("PROFILELENS_AUDIT_DIR")
    if not audit_dir:
        return None
    try:
        with open(os.path.join(audit_dir, f"{pid}.json")) as stream:
            audit = json.load(stream)
    except (OSError, ValueError):
        return None
    if not isinstance(audit, dict) or not (audit.get("torch_profiler_start") or audit.get("torch_cuda_profiler_start")):
        return None
    born = audit.get("start_ticks")
    return audit if type(born) is int and born == _start_ticks(pid) else None


def _worker_handle(pid: int, born: int) -> "tuple[int | None, str]":
    """Recheck process start time after opening the pidfd to detect PID reuse."""
    import signal

    opener = getattr(os, "pidfd_open", None)
    if opener is None or not hasattr(signal, "pidfd_send_signal"):
        return None, "no handle"
    try:
        handle = opener(pid)
    except ProcessLookupError:
        return None, "gone"
    except OSError:
        return None, "no handle"
    if _start_ticks(pid) != born:
        os.close(handle)
        return None, "gone"
    return handle, ""


def _install_exit_grace() -> None:
    if not _is_phase2():
        return
    grace, wait = _exit_seconds("PROFILELENS_EXIT_GRACE_SECONDS"), _exit_seconds("PROFILELENS_EXIT_WAIT_SECONDS")
    if grace <= 0 and wait <= 0:
        return
    if grace > 0:
        _install_exit_request()
    if getattr(os.kill, "_profilelens_exit_grace", False):
        return
    import errno
    import select
    import signal

    original, bound, clock = os.kill, (grace if grace > 0 else wait), {}

    def record(entry: dict) -> None:
        if clock.get("recorded_by") != os.getpid():
            clock["recorded_by"], _AUDIT["exit_waits"] = os.getpid(), []  # type: ignore[assignment]
        _AUDIT["exit_waits"].append(entry)  # type: ignore[attr-defined]
        _write_audit_now()

    def kill(pid, sig):  # type: ignore[no-untyped-def]
        try:
            audit = _exit_work(pid) if sig == signal.SIGKILL and pid > 0 and pid != os.getpid() else None
        except Exception:
            audit = None
        if audit is None:
            return original(pid, sig)
        born, began = audit["start_ticks"], time.monotonic()
        entry = {"pid": pid, "start_ticks": born, "asked_to_leave": False, "bound_seconds": bound, "waited_seconds": 0.0}
        # Use the verified pidfd for every delayed signal to avoid PID reuse.
        handle, why = _worker_handle(pid, born)
        if handle is None and why == "no handle":
            # Without a pidfd, preserve the caller's original signal timing and result.
            try:
                return original(pid, sig)
            finally:
                try:
                    record({**entry, "ended": "not held back (this system gives no handle of a process): killed at once"})
                except Exception:
                    pass
        if handle is None:
            # The worker exited or its PID was reused. Preserve the missing-process error.
            try:
                record({**entry, "ended": "gone, or its PID is another process's now: nothing was signalled"})
            except Exception:
                pass
            raise ProcessLookupError(errno.ESRCH, os.strerror(errno.ESRCH))
        try:
            exited = False
            try:
                if grace > 0 and audit.get(_EXIT_REQUEST):
                    signal.pidfd_send_signal(handle, int(audit[_EXIT_REQUEST]))
                    entry["asked_to_leave"] = True
                seconds = 0.0
                if grace <= 0 or entry["asked_to_leave"]:
                    # One deadline covers all workers in this process.
                    until = clock.setdefault(os.getpid(), began + bound)
                    seconds = max(0.0, until - time.monotonic())
                waiting = select.poll()
                waiting.register(handle, select.POLLIN)  # A pidfd becomes readable on process exit.
                exited = bool(waiting.poll(seconds * 1000.0))
                entry["waited_seconds"] = round(time.monotonic() - began, 3)
                if not exited:
                    signal.pidfd_send_signal(handle, signal.SIGKILL)
            except ProcessLookupError:
                exited = True
            entry["ended"] = ("exited" if exited else
                              "not asked (its audit names no handler of the request): killed at once"
                              if grace > 0 and not entry["asked_to_leave"] else "bound reached: killed")
        finally:
            os.close(handle)
        if entry["waited_seconds"] >= 0.2:
            _AUDIT["exit_grace_waits"] = int(_AUDIT.get("exit_grace_waits", 0)) + 1
        try:
            record(entry)
        except Exception:
            pass
        return None

    kill._profilelens_exit_grace = True  # type: ignore[attr-defined]
    kill.__wrapped__ = original  # type: ignore[attr-defined]
    os.kill = kill  # type: ignore[assignment]


def _install_trigger_hook() -> None:
    audit_dir = os.environ.get("PROFILELENS_AUDIT_DIR")
    if not audit_dir:
        return
    if getattr(sys, "_profilelens_trigger_installed", False):
        return
    sys._profilelens_trigger_installed = True  # type: ignore[attr-defined]
    try:
        os.makedirs(audit_dir, exist_ok=True)
    except OSError:
        pass
    if "torch.profiler" in sys.modules and _patch_torch_profiler_both():
        _PENDING_PATCHES.pop("torch.profiler", None)
    if "torch.cuda.profiler" in sys.modules and _patch_torch_cuda_profiler():
        _PENDING_PATCHES.pop("torch.cuda.profiler", None)
    if _kineto_off() and not _patch_kineto_backend_guard():
        # Guard autograd even when the application never imports torch.profiler.
        _PENDING_PATCHES["torch.autograd.profiler"] = _patch_kineto_backend_guard
    if _PENDING_PATCHES:
        _install_import_hook()
    _write_audit_now()
    atexit.register(_write_audit_now)


_SITE_CHAIN: list[dict] = []
_SITE_CHAIN_ENV = ("ROCPROFILER_REGISTER_LIBRARY", "ROCP_TOOL_LIBRARIES", "LD_PRELOAD")


def _other_sitecustomize_files() -> list[str]:
    own = os.path.realpath(__file__)
    skip = {own}
    primary = getattr(sys.modules.get("sitecustomize"), "__file__", None)
    if primary:
        skip.add(os.path.realpath(primary))
    found: list[str] = []
    for entry in sys.path:
        try:
            directory = os.path.realpath(entry or os.getcwd())
        except (OSError, ValueError):
            continue
        for candidate in (
            os.path.join(directory, "sitecustomize.py"),
            os.path.join(directory, "sitecustomize", "__init__.py"),
        ):
            if os.path.isfile(candidate):
                real = os.path.realpath(candidate)
                if real not in skip:
                    skip.add(real)
                    found.append(candidate)
                break
    return found


def _chain_caller_sitecustomize() -> None:
    """Run each remaining sitecustomize once and propagate the first failure after chaining."""
    if getattr(sys, "_profilelens_site_chained", False):
        return
    own_dir = os.path.realpath(os.path.dirname(__file__))
    on_path = any(
        os.path.realpath(entry or os.getcwd()) == own_dir for entry in sys.path
    )
    if __name__ != "sitecustomize" and not on_path:
        return  # The shim was loaded explicitly outside Python startup.
    sys._profilelens_site_chained = True  # type: ignore[attr-defined]
    before = {name: os.environ.get(name) for name in _SITE_CHAIN_ENV}
    first_error: "BaseException | None" = None
    for index, path in enumerate(_other_sitecustomize_files()):
        record = {"path": path, "status": "ok"}
        _SITE_CHAIN.append(record)
        try:
            spec = importlib.util.spec_from_file_location(
                "sitecustomize" if __name__ == "sitecustomize" else f"_profilelens_chained_site_{index}",
                path,
                submodule_search_locations=(
                    [os.path.dirname(path)] if path.endswith("__init__.py") else None
                ),
            )
            if spec is None or spec.loader is None:
                record["status"] = "not_loadable"
                continue
            module = importlib.util.module_from_spec(spec)
            original = sys.modules.get("sitecustomize")
            if __name__ == "sitecustomize":
                sys.modules["sitecustomize"] = module
            try:
                spec.loader.exec_module(module)
            finally:
                if __name__ == "sitecustomize":
                    if original is not None:
                        sys.modules["sitecustomize"] = original
                    else:
                        sys.modules.pop("sitecustomize", None)
        except BaseException as exc:  # noqa: BLE001
            record["status"] = "failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            sys.stderr.write(
                f"[profilelens] chained sitecustomize failed: {path}: {record['error']}\n"
            )
            if first_error is None:
                first_error = exc
    changed = {
        name: {"before": before[name], "after": os.environ.get(name)}
        for name in _SITE_CHAIN_ENV
        if os.environ.get(name) != before[name]
    }
    if changed:
        _SITE_CHAIN.append({"path": "", "status": "environment_changed", "environment": changed})
        if _is_phase2():
            sys.stderr.write(
                "[profilelens] a chained sitecustomize changed the profiler environment: "
                + ", ".join(sorted(changed)) + "\n"
            )
    if first_error is not None:
        raise first_error


try:
    _chain_caller_sitecustomize()
finally:
    _install_exit_hygiene()
    _install_finalize_hook()
    _install_trigger_hook()
    _install_dtype_hooks()
    _install_exit_grace()
