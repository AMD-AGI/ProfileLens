# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Monitor GPU workers and wait for them to flush counters before exit."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

from profilelens.profile._proc_utils import (
    cause_line, end_survivors, group_members, process_identity, session_handles, write_server_identity,
)
from profilelens.profile.capture_analysis import (
    RUN_RECORD, pause_settled, rank_counts, roi_audits, roi_region, write_run_record,
)
from profilelens.profile.capture import tensor_parallel_of
from profilelens.serving.adapters import Launch, ServerAdapter, adapter_for

# Reserve space for vLLM's ZMQ filenames within Linux's 107-byte Unix socket path limit.
_MAX_TMPDIR_LENGTH = 64
SYSTEM_SCRATCH = ("/tmp", "/var/tmp")
_SCRATCH_PREFIX = "profilelens-"
FROM_TMPDIR, IN_WORKSPACE, IN_SYSTEM_SCRATCH = "TMPDIR", "workspace", "system scratch"
_UNRESPONSIVE_GRACE_SECONDS = 20.0
RUN_SCHEMA = "profilelens-capture-run/4"
KINETO_ENV = "PROFILELENS_KINETO"
_ROI_CLOSE_SECONDS = 120.0


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {message}", flush=True)


def hinted_family_coverage(hints: list[str], counters: list[str], selection: str | None) -> dict:
    """Report which requested matrix families fit the selected counter set."""
    from profilelens.profile.dtype_detect import mfma_counter_for_dtype

    measured, unmeasured, no_family = [], [], []
    for hint in hints:
        counter = mfma_counter_for_dtype(str(hint))
        if not counter:
            no_family.append(hint)
        elif counter in counters:
            measured.append(hint)
        else:
            unmeasured.append(hint)
    record: dict = {"hinted_dtypes": list(hints), "hinted_dtypes_measured": measured,
                    "hinted_dtypes_without_family_counter_in_set": unmeasured}
    if no_family:
        record["hinted_dtypes_without_mfma_family"] = no_family
    if unmeasured:
        record["hint_coverage_note"] = (
            f"the {selection or 'selected'} counter set has no MFMA family counter for "
            f"{', '.join(unmeasured)}: matrix work in these types is not measured in this capture")
    return record


def _shutdown_deadline(finish: Path) -> float:
    """Reserve time for recording the capture within the shared shutdown deadline."""
    try:
        seconds = int(os.environ.get("PROFILELENS_SHUTDOWN_SECONDS", "360"))
    except ValueError:
        seconds = 360
    if seconds <= 0:
        seconds = 360
    try:
        elapsed = max(0.0, time.time() - finish.stat().st_mtime)
    except OSError:
        elapsed = 0.0
    return time.monotonic() + max(0.0, seconds - min(15.0, seconds / 10) - elapsed)


def _stop_server(server: subprocess.Popen, grace: float, deadline: float) -> dict:
    """Signal the leader first and allow workers to exit before terminating the group."""
    evidence = {"signal": "SIGTERM to the leader", "grace_seconds": grace, "forced": False}
    started = time.monotonic()
    os.kill(server.pid, signal.SIGTERM)
    until = min(deadline, started + grace)
    while time.monotonic() < until:
        server.poll()
        try:
            os.killpg(server.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(min(1.0, max(0.0, until - time.monotonic())))
    else:
        evidence["forced"] = True
        try:
            os.killpg(server.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    server.wait(timeout=min(60.0, max(0.0, deadline - time.monotonic())))
    evidence.update(returncode=server.returncode, seconds=round(time.monotonic() - started, 1))
    return evidence


def _port_in_use(port: int) -> bool:
    """Probe the loopback port by binding without connecting to an existing server."""
    import socket

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
    except OSError:
        return True
    finally:
        probe.close()
    return False


# /proc/net/tcp{,6} encodes loopback, wildcard and IPv4-mapped listeners in host-order words.
_LOOPBACK_LISTENERS = frozenset({"0100007F", "00000000", "0" * 32, "0000000000000000FFFF00000100007F"})


def _endpoint_of_the_life(port: int, leader: int) -> "bool | None":
    """Wait for a listener and verify that every listener belongs to the server session."""
    reached = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            try:
                address, number = fields[1].rsplit(":", 1)
                if (len(fields) > 9 and fields[3] == "0A" and int(number, 16) == port
                        and address.upper() in _LOOPBACK_LISTENERS):
                    reached.add(f"socket:[{fields[9]}]")
            except (ValueError, IndexError):
                continue
    if not reached:
        return None
    held = set()
    for entry in Path("/proc").glob("[0-9]*"):
        identity = process_identity(int(entry.name))
        if identity is None or identity["sid"] != leader:
            continue
        try:
            held.update(link for link in (os.readlink(handle) for handle in (entry / "fd").iterdir())
                        if link in reached)
        except OSError:
            continue
    return reached <= held


_EXIT_WAIT_ENV, _EXIT_REQUEST_ENV = "PROFILELENS_EXIT_WAIT_SECONDS", "PROFILELENS_EXIT_GRACE_SECONDS"


def _worker_exit_wait(env: dict) -> dict | None:
    """Read the worker exit timeout, preferring an explicit flush request over a passive wait."""
    for name, form in ((_EXIT_REQUEST_ENV, "asked to write and leave, then waited for"), (_EXIT_WAIT_ENV, "waited for")):
        try:
            seconds = float(env.get(name) or 0)
        except ValueError:
            seconds = 0.0
        if math.isfinite(seconds) and seconds > 0:
            return {"variable": name, "seconds": seconds, "form": form}
    return None


def _prepare_life(
    record: dict, launch: Launch, adapter: ServerAdapter, out: Path,
    env: dict[str, str], *, dtype_hints: list[str], run_roofline: bool,
    roi: dict, targets: list[str], ranks: int, log: Callable[[str], None],
) -> dict:
    from profilelens.profile.capture import build_capture_command, prepare_capture

    life, capture_dir, trace_dir = (Path(record[key]) for key in ("dir", "capture_dir", "trace_dir"))
    server_argv = list(launch.argv) if launch.command else adapter.roi_server_command(
        port=launch.port, trace_dir=trace_dir, roi=roi)
    log(f"Preparing a shared counter plan for {ranks} rank(s)")
    started = time.monotonic()
    metadata = prepare_capture(
        capture_dir, counter_dtype_hints=dtype_hints, run_roofline=run_roofline,
        pythonpath=env.get("PYTHONPATH", ""), kineto_collection=False,
    )
    record["prepare_seconds"] = round(time.monotonic() - started, 1)
    record["counters"] = metadata["counters"]
    record["counter_set_name"] = metadata["counter_set_name"]
    log(f"Profiler executable: {metadata['rocprofv3_path']}")
    record["counter_selection"] = metadata.get("counter_selection") or "automatic"
    if metadata.get("counter_selection_note"):
        record["counter_selection_note"] = metadata["counter_selection_note"]
        log(metadata["counter_selection_note"])
    log(f"counter set {record['counter_set_name']} ({len(record['counters'])} counters, "
        f"{record['counter_selection']})")
    wrapped = build_capture_command(metadata, server_argv, kernel_names=targets)
    arm_file = (life if launch.command else out) / "armed"
    server_env = {**env, **metadata["worker_environment"], "PROFILELENS_ARM_FILE": str(arm_file),
                  KINETO_ENV: "off"}
    for key in ("PROFILELENS_HOME", "PROFILELENS_DTYPE_DIR", "PROFILELENS_TRACE_OBSERVER"):
        server_env.pop(key, None)
    hooks = []
    if launch.command:
        why = {}
        for name, (value, reason) in adapter.command_hooks().items():
            if name not in server_env:
                server_env[name], why[name] = value, reason
        if not {_EXIT_WAIT_ENV, _EXIT_REQUEST_ENV} & server_env.keys():
            form, seconds = adapter.command_exit
            name = _EXIT_REQUEST_ENV if form == "request" else _EXIT_WAIT_ENV
            server_env[name] = f"{seconds:g}"
            why[name] = f"allow up to {seconds:g} s for workers to flush their counters at shutdown"
        hooks = [{"variable": name,
                  "change": "added" if name not in env else "removed" if name not in server_env else "changed",
                  **({"why": why[name]} if name in why else {})}
                 for name in sorted(env.keys() | server_env.keys()) if env.get(name) != server_env.get(name)]
    else:
        # The supervisor owns shutdown for a served workload.
        for name in (_EXIT_WAIT_ENV, _EXIT_REQUEST_ENV, "PROFILELENS_SHUTDOWN_SECONDS"):
            server_env.pop(name, None)
    record["kineto"] = "off"
    return {"wrapped": wrapped, "env": server_env, "life": life, "capture_dir": capture_dir,
            "arm_file": arm_file, "hooks": hooks}


def _serve_life(
    record: dict, made: dict, *, launch: Launch, adapter: ServerAdapter, out: Path,
    roi: dict, ranks: int, timeout: float, log: Callable[[str], None],
) -> None:
    from profilelens.profile.rocprofv3 import ProfilerScratch

    life, capture_dir, port = made["life"], made["capture_dir"], launch.port
    if _port_in_use(port):
        raise RuntimeError(f"port {port} of this host is already held by another listener")
    scratch = ProfilerScratch(Path(launch.cwd) / ".rocprofv3", life / ".rocprofv3",
                              (capture_dir / ".profilelens_audit",))
    with (life / "server.log").open("w") as stream:
        server = subprocess.Popen(made["wrapped"], env=made["env"], stdout=stream, stderr=subprocess.STDOUT,
                                  start_new_session=True, cwd=launch.cwd)
    record["pid"] = server.pid
    handles: dict[int, int] = {}
    try:
        write_server_identity(life, server.pid)
        scratch.launched(server.pid)
        boot_started = time.monotonic()
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"server exited before it was ready (code {server.returncode}); see {life / 'server.log'}")
            if (out / "finish").exists():
                raise RuntimeError("the launcher ended before the server was ready")
            owned = _endpoint_of_the_life(port, server.pid)
            if owned is False:
                raise RuntimeError(f"the listener on port {port} does not belong to this server")
            if owned and server.poll() is None:
                break
            if time.monotonic() - boot_started > timeout:
                raise TimeoutError(f"server not ready after {timeout:.0f} s; see {life / 'server.log'}")
            time.sleep(2)
        handles.update(session_handles(server.pid))
        record["boot_seconds"] = round(time.monotonic() - boot_started, 1)
        _caller_window(out, made, server, record, roi, ranks, timeout, log)
        record["status"] = "served"
    except BaseException as error:
        record["error"] = f"{type(error).__name__}: {error}"
        if not isinstance(error, Exception):
            record["interrupted"] = True
            raise
    finally:
        try:
            deadline = made.get("shutdown_deadline") or _shutdown_deadline(out / "finish")
            if server.poll() is None and record.get("interrupted"):
                record["shutdown"] = _stop_server(server, _UNRESPONSIVE_GRACE_SECONDS, deadline)
            elif server.poll() is None:
                shutdown = None
                try:
                    shutdown = adapter.stop_server(server, capture_dir=capture_dir, deadline=deadline, log=log)
                except Exception as error:  # noqa: BLE001 - continue shutdown
                    record["stop_server_error"] = f"{type(error).__name__}: {error}"
                if server.poll() is None:
                    if shutdown is None:
                        log("Stopping the server and waiting for workers to exit")
                        shutdown = _stop_server(server, adapter.shutdown_grace_seconds, deadline)
                    else:
                        shutdown["after_adapter_stop"] = _stop_server(server, 30.0, deadline)
                record["shutdown"] = shutdown or {"returncode": server.returncode, "note": "server had already exited"}
            else:
                # Signal only workers identified before the leader exited.
                record["shutdown"] = {"returncode": server.returncode, "note": "server had already exited",
                                      **end_survivors(server.pid, handles, _UNRESPONSIVE_GRACE_SECONDS, deadline=deadline)}
        except Exception as trouble:  # noqa: BLE001 - preserve the original error
            record["cleanup_error"] = f"{type(trouble).__name__}: {trouble}"
            record.setdefault("shutdown", {"returncode": server.poll(),
                                           "note": "the end of the server was not completed (see cleanup_error)"})
            if "error" not in record:
                record["error"], record["status"] = record["cleanup_error"], "failed"
        for handle in handles.values():
            try:
                os.close(handle)
            except OSError:
                pass
        scratch.collect()


def _command_life(
    record: dict, made: dict, *, launch: Launch, adapter: ServerAdapter, roi: dict,
    ranks: int, timeout: float, log: Callable[[str], None],
) -> None:
    """Wait for the caller's native command to finish, including work after its own stop trigger."""
    from profilelens.profile.rocprofv3 import profiler_scratch_in

    life, capture_dir = made["life"], made["capture_dir"]
    label = roi["label"]
    entry = {**roi, "ranks_expected": ranks, "terminal_pause": {"requested": True},
             "workload": {"kind": "command", "warmup": {"requests": 0},
                          "profiler_calls_issued_by": "the workload command (its own native start and stop)",
                          "profiler_hooks": made["hooks"]}}
    record["windows"].append(entry)
    made["arm_file"].write_text(label + "\n")  # Native commands control their own profiling boundaries.
    entry["opened_unix"] = time.time()
    started = time.monotonic()
    exit_wait = _worker_exit_wait(made["env"])
    with profiler_scratch_in(life, launch.cwd, audit_dirs=(capture_dir / ".profilelens_audit",)) as scratch, \
            (life / "server.log").open("w") as stream:
        command = subprocess.Popen(made["wrapped"], env=made["env"], stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True, cwd=launch.cwd)
        record["pid"] = command.pid
        try:
            scratch.launched(command.pid)
            write_server_identity(life, command.pid)
            # Allow for delayed worker exits when enforcing the workload timeout.
            bound = timeout + (exit_wait["seconds"] if exit_wait else 0.0)
            log(f"the workload command started (pid {command.pid}) in {launch.cwd}; waiting for it "
                f"to end (at most {bound:.0f} s)")
            try:
                command.wait(timeout=bound)
            except subprocess.TimeoutExpired:
                pass
            if command.poll() is None:
                record["error"] = (f"the workload command did not end within {bound:.0f} s (what it runs after "
                                   f"its profiler stop did not complete, or it hangs); see {life / 'server.log'}")
            elif command.returncode:
                record["error"] = (f"the workload command exited with code {command.returncode}; see "
                                   f"{life / 'server.log'}")
        except BaseException as error:  # noqa: BLE001 - always stop the process group
            record["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            ended = time.monotonic()
            seconds = round(ended - started, 1)
            unfinished = command.poll() is None
            if unfinished:
                try:
                    os.kill(command.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            # Workers need time to flush their counter files on exit.
            members = set(group_members(command.pid))
            remaining, left = set(members), {}
            grace = (_UNRESPONSIVE_GRACE_SECONDS if unfinished
                     else adapter.shutdown_grace_seconds)
            deadline = time.monotonic() + grace
            while remaining and time.monotonic() < deadline:
                time.sleep(0.25)
                command.poll()
                alive = set(group_members(command.pid))
                left.update({pid: round(time.monotonic() - ended, 1) for pid in remaining - alive})
                remaining &= alive
            if remaining:
                try:
                    os.killpg(command.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                command.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass

            def how(pid: int) -> str:
                return ("killed after the grace" if pid in remaining else
                        f"by itself, {left[pid]} s after the command's own process" if pid in left and pid != command.pid
                        else "the command's own process" if pid == command.pid else "before the command's own process")

            audits, held = roi_audits(capture_dir), {}
            for audit in audits:
                for wait in audit.get("exit_waits") or []:
                    if isinstance(wait, dict):
                        held.setdefault((wait.get("pid"), wait.get("start_ticks")), []).append({
                            "by_pid": audit["pid"], **{key: wait.get(key) for key in (
                                "asked_to_leave", "waited_seconds", "bound_seconds", "ended")}})
            record["shutdown"] = {
                "command": ("did not end within the bound: SIGTERM to its own process" if unfinished
                            else "ended by itself"),
                "returncode": command.returncode, "grace_seconds": grace,
                "processes_of_the_group_then": sorted(members), "killed_after_the_grace": sorted(remaining),
                "forced": bool(remaining),
                "worker_exit_wait": ({**exit_wait, "set_by": "this capture (see profiler_hooks)" if any(
                    hook["variable"] == exit_wait["variable"] for hook in made["hooks"]) else "the caller",
                    "the_commands_own_bound_was_extended_by_seconds": exit_wait["seconds"]} if exit_wait else None),
                # A worker audit may survive even if its counter files never flush.
                "workers": [{"pid": audit["pid"], "left": how(int(audit["pid"])),
                             "asked_to_write_and_leave": int(audit.get("exit_requests") or 0),
                             "held_back_kills": held.get((audit["pid"], audit.get("start_ticks")), []),
                             "sdk_files": {kind: sum(path.stat().st_size for path in
                                                     capture_dir.rglob(f"{audit['pid']}_{kind}.csv"))
                                           for kind in ("kernel_trace", "counter_collection", "marker_api_trace")}}
                            for audit in audits if roi_region(audit) is not None]}
            entry["workload"]["command"] = {"returncode": command.returncode, "seconds": seconds}
    # Leftover profiler scratch files can indicate an incomplete flush.
    try:
        moved = json.loads((life / "profiler_scratch.json").read_text()).get("moved") or []
    except (OSError, ValueError, AttributeError):
        moved = []
    for worker in record["shutdown"]["workers"]:
        worker["profiler_scratch_files"] = sorted(str(name) for name in moved if f"-{worker['pid']}-" in str(name))
    opened, closed = rank_counts(audits)
    entry.update(ranks_opened=opened, ranks_closed=closed, closed_unix=time.time(),
                 status="captured" if closed else "not_captured")
    if "error" not in record:
        record["status"] = "served"
    log(f"the workload command ended after {seconds} s with code {command.returncode}; ROI {label} "
        f"opened on {opened} and closed on {closed} of {ranks} rank(s)")


def _caller_window(out: Path, made: dict, server, record: dict, roi: dict, ranks: int,
                   timeout: float, log: Callable[[str], None]) -> None:
    arm, finish = made["arm_file"], out / "finish"
    (out / "ready").touch(exist_ok=False)
    deadline = time.monotonic() + timeout
    while not finish.exists():
        if server.poll() is not None:
            raise RuntimeError(f"server exited before the caller finished (exit {server.returncode})")
        if time.monotonic() >= deadline:
            raise TimeoutError("the caller did not finish its workload")
        time.sleep(0.2)
    made["shutdown_deadline"] = _shutdown_deadline(finish)
    if not arm.is_file():
        raise RuntimeError("the caller ended without arming the counter window")
    opened = arm.stat().st_mtime
    entry = {
        **roi, "ranks_expected": ranks, "opened_unix": opened,
        "terminal_pause": {"requested": True},
        "client_pass_seconds": max(0.0, finish.stat().st_mtime - opened),
        "workload": {"profiler_calls_issued_by": "the caller", "warmup": {"by": "the caller"}},
    }
    record["windows"].append(entry)
    _wait_for_close(entry, made["capture_dir"], server, ranks, log, made["shutdown_deadline"])


def _wait_for_close(entry, capture_dir, server, ranks, log, shutdown_deadline):
    """Wait for the final worker pauses before server shutdown."""
    deadline = min(shutdown_deadline, time.monotonic() + _ROI_CLOSE_SECONDS)
    while not pause_settled(capture_dir, ranks) and time.monotonic() < deadline:
        if server is not None and server.poll() is not None:
            entry["server_exited_during_the_close_wait"] = server.returncode
            log(f"The server exited (code {server.returncode}) during the wait for counter closure")
            break
        time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
    opened, closed = rank_counts(roi_audits(capture_dir))
    entry.update(ranks_opened=opened, ranks_closed=closed, closed_unix=time.time(),
                 status="captured" if closed else "not_captured")
    if not closed:
        entry["error"] = f"no worker closed an ROI range ({opened} opened one)"
    log(f"ROI {entry['label']} closed on {closed} of {ranks} rank(s)")


def _scratch_base() -> Path:
    for base in SYSTEM_SCRATCH:
        resolved = Path(base).resolve()
        if (resolved.is_dir() and os.access(resolved, os.W_OK | os.X_OK)
                and len(str(resolved / _SCRATCH_PREFIX)) + 8 <= _MAX_TMPDIR_LENGTH):
            return resolved
    raise ValueError(
        f"TMPDIR is not set and none of {', '.join(SYSTEM_SCRATCH) or 'the system scratch directories'} is a "
        f"writable directory short enough for the server's unix sockets ({_MAX_TMPDIR_LENGTH} characters); "
        "set TMPDIR to a short, writable directory")


def server_tmpdir(out: Path, tmpdir: Path | None = None) -> tuple[Path, str]:
    """Allocate a private directory for the server's Unix sockets."""
    name = hashlib.sha1(str(out).encode()).hexdigest()[:8]
    if tmpdir is not None:
        base = Path(tmpdir).resolve()
        made, kind = base / name, FROM_TMPDIR
        if len(str(made)) > _MAX_TMPDIR_LENGTH:
            raise ValueError(
                f"server TMPDIR {made} is longer than {_MAX_TMPDIR_LENGTH} characters (the server binds unix "
                "sockets under it); set TMPDIR to a short, writable directory")
        if not (base.is_dir() and os.access(base, os.W_OK | os.X_OK)):
            raise ValueError(
                f"server TMPDIR {tmpdir} cannot be used: it is not an existing directory this user can write "
                "in, and none is made for a TMPDIR that is set; make it first or set TMPDIR to a short, writable directory")
    else:
        made, kind = (Path(out) / "tmp").resolve() / name, IN_WORKSPACE
        if len(str(made)) > _MAX_TMPDIR_LENGTH:
            return Path(tempfile.mkdtemp(prefix=_SCRATCH_PREFIX, dir=_scratch_base())), IN_SYSTEM_SCRATCH
    while True:
        try:
            made.mkdir(parents=kind == IN_WORKSPACE)
            break
        except FileExistsError:
            # On collision, keep the replacement path the same length.
            made = made.with_name(os.urandom(4).hex())
    return made, kind


def capture_roi(
    *,
    launch: Launch,
    out: Path,
    roi: dict,
    targets: list[str],
    expected_ranks: int,
    timeout: float,
    dtype_hints: dict | None = None,
    tmpdir: Path | None = None,
    run_roofline: bool = True,
    log: Callable[[str], None] = _log,
) -> dict:
    """Instrument one live command or supervise a server with caller-controlled profiling boundaries."""
    out = Path(out).resolve()
    if not launch.workload_run_id:
        raise ValueError("a live capture requires a run ID")
    if not launch.argv or launch.workload_kind not in ("served", "command"):
        raise ValueError("expected a live server or native GPU command")
    if launch.command and roi["boundary"] != "profiler_start_stop":
        raise ValueError("a native workload command must use its own profiler start and stop")
    if type(expected_ranks) is not int or expected_ranks < 1:
        raise ValueError("a live capture needs the positive rank count from the request")
    if not launch.command:
        stated = tensor_parallel_of(launch.argv)
        if stated["state"] == "malformed" or stated["size"] not in (None, expected_ranks):
            raise ValueError("the server tensor-parallel size disagrees with the request")
    if not targets or any(not isinstance(name, str) or not name for name in targets):
        raise ValueError("a live capture requires nonempty kernel names")
    if any((out / name).exists() for name in (RUN_RECORD, "life0", "ready", "armed", "finish")):
        raise FileExistsError("the caller's counter directory contains a previous launch")

    adapter = adapter_for(launch)
    life = out / "life0"
    trace_dir = (life if launch.command else out) / "torch_trace"
    life.mkdir(parents=True)
    trace_dir.mkdir(exist_ok=True)
    if any(trace_dir.iterdir()):
        raise FileExistsError("The counter trace directory must be empty before launch")
    record = {"life": 0, "dir": str(life), "capture_dir": str(life / "capture"),
              "trace_dir": str(trace_dir), "windows": [], "status": "failed"}
    pending = {**roi, "targets": list(targets), "pending_analysis": True,
               "closure": {"ranks_expected": expected_ranks}}
    run = {
        "schema": RUN_SCHEMA, "launch": {"file": launch.path.name, "sha256": launch.sha256},
        "run_id": launch.workload_run_id, "request_sha256": launch.caller_request_sha256, "caller_protocol": "files",
        "framework": launch.framework,
        **({"workload": {"kind": "command", "cwd": launch.cwd}} if launch.command else {"port": launch.port}),
        "lives": [record], "roi": pending, "counter_dtype_hints": dtype_hints or {},
    }
    scratch = None
    try:
        env = os.environ.copy()
        if not launch.command:
            scratch, kind = server_tmpdir(out, tmpdir)
            env["TMPDIR"] = str(scratch)
            run["server_tmpdir"] = {"path": str(scratch), "kind": kind}
            adapter.configure_server(env, trace_dir)
        hints = list((dtype_hints or {}).get("hints") or [])
        made = _prepare_life(record, launch, adapter, out, env, dtype_hints=hints,
                             run_roofline=run_roofline, roi=roi, targets=targets, ranks=expected_ranks, log=log)
        run["counter_plan"] = {
            "selected_for_life": 0, "name": record["counter_set_name"], "selection": record["counter_selection"],
            "counters": record["counters"],
            **({"note": record["counter_selection_note"]} if record.get("counter_selection_note") else {}),
        }
        run["counter_hint_coverage"] = hinted_family_coverage(hints, record["counters"], record["counter_selection"])
        if launch.command:
            _command_life(record, made, launch=launch, adapter=adapter, roi=roi, ranks=expected_ranks,
                          timeout=timeout, log=log)
        else:
            _serve_life(record, made, launch=launch, adapter=adapter, out=out, roi=roi, ranks=expected_ranks,
                        timeout=timeout, log=log)
    except BaseException as error:
        record.setdefault("error", f"{type(error).__name__}: {error}")
        record["status"] = "failed"
        if not isinstance(error, Exception):
            record["interrupted"] = True
            raise
    finally:
        try:
            if record.get("error"):
                pending["gaps"] = [{"code": "not_captured", "reason": cause_line(record["error"])}]
            write_run_record(out, run)
            if record.get("error"):
                log(f"Counter capture failed: {pending['gaps'][0]['reason']}")
        finally:
            if scratch is not None:
                shutil.rmtree(scratch, ignore_errors=True)
    return run
