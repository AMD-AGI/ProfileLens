# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Prepare same-pass capture, then analyze immutable window data without replay."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import math
import os
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from profilelens.dtypes import ProfilingResult
from profilelens.profile.dtype_detect import (
    UNKNOWN_DTYPE,
    format_unresolved_dtype_warning,
    normalize_dtype,
)
from profilelens.profile.rocprofv3 import GpuInfo
from profilelens.profile._worker_shim._pl_graph import expand_capture_graphs
from profilelens.profile.kernel_names import (
    add_canonical_aliases,
    boundary_kernel_name,
    canonical_kernel_name,
    lookup_kernel,
)
from profilelens.profile.trace_observer import sha256_of

CAPTURE_SCHEMA = 4


def _read_json_object(path: str | Path, label: str) -> dict:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt") as stream:
            payload = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid {label} JSON at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"invalid {label} JSON at {path}: expected an object")
    return payload


_TRACE_CHUNK = 1 << 22
_TRACE_EVENTS_KEY = re.compile(r'"traceEvents"\s*:\s*\[')
_UNUSED_TRACE_CATEGORIES = frozenset({"python_function"})


def _iter_trace_events(stream):
    decoder = json.JSONDecoder()
    buffer = ""
    while True:
        chunk = stream.read(_TRACE_CHUNK)
        if not chunk:
            raise ValueError("no traceEvents array")
        buffer += chunk
        found = _TRACE_EVENTS_KEY.search(buffer)
        if found:
            buffer = buffer[found.end():]
            break
        buffer = buffer[-32:]
    position = 0
    while True:
        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n,":
                position += 1
            if position < len(buffer):
                break
            buffer, position = stream.read(_TRACE_CHUNK), 0
            if not buffer:
                raise ValueError("traceEvents array is not closed")
        if buffer[position] == "]":
            return
        try:
            event, position = decoder.raw_decode(buffer, position)
        except json.JSONDecodeError:
            chunk = stream.read(_TRACE_CHUNK)
            if not chunk:
                raise
            buffer, position = buffer[position:] + chunk, 0
            continue
        yield event


def _read_trace_payload(path: str | Path) -> dict:
    """Filter unused event categories while streaming the Torch trace."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt") as stream:
            events = [
                event for event in _iter_trace_events(stream)
                if not (isinstance(event, dict) and event.get("cat") in _UNUSED_TRACE_CATEGORIES)
            ]
    except (OSError, ValueError):
        payload = _read_json_object(path, "Torch trace")
        events = payload.get("traceEvents", [])
    if not isinstance(events, list) or any(not isinstance(event, dict) for event in events):
        raise ValueError(f"invalid Torch trace JSON at {path}: traceEvents must be an array of objects")
    return {"traceEvents": events}


def _audit_payloads(directory: Path):
    for path in sorted(directory.glob("*.json")):
        try:
            yield _read_json_object(path, "worker audit")
        except ValueError as exc:
            # Ignore unrelated audit failures here. Ownership is verified separately.
            warnings.warn(str(exc), UserWarning, stacklevel=2)


def _names_symbol(library: Path, symbol: str) -> bool:
    """Check for a symbol without loading the shared library."""
    import mmap

    if library.stat().st_size == 0:  # mmap requires a nonempty file.
        return False
    with library.open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return data.find(b"\0" + symbol.encode() + b"\0") != -1


def checked_roi(roi: dict) -> dict:
    """A positive delay with no step limit runs until the client stops profiling."""
    if not isinstance(roi, dict):
        raise ValueError("roi must be a JSON object")
    label = roi.get("label") or "roi"
    if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", label):
        raise ValueError("roi.label must be a label of 1 to 64 characters A-Z a-z 0-9 _ . -")
    boundary = roi.get("boundary", "profiler_start_stop")
    if boundary not in ("profiler_start_stop", "iteration_bounds"):
        raise ValueError("roi.boundary must be one of profiler_start_stop, iteration_bounds")
    delay, steps = roi.get("delay_steps", 0), roi.get("steps")
    if type(delay) is not int or delay < 0:
        raise ValueError("roi.delay_steps must be an integer >= 0")
    if steps is not None and (type(steps) is not int or steps < 1):
        raise ValueError("roi.steps must be an integer >= 1")
    if boundary == "iteration_bounds" and not delay and steps is None:
        raise ValueError("roi.boundary iteration_bounds needs roi.steps or a positive roi.delay_steps")
    return {**roi, "label": label, "boundary": boundary, "delay_steps": delay, "steps": steps}


def tensor_parallel_of(argv) -> dict:
    """Read the last explicit tensor-parallel size, distinguishing missing and invalid values."""
    argv = [str(arg) for arg in argv] if isinstance(argv, (list, tuple)) else []
    seen, value = False, None
    for index, arg in enumerate(argv):
        name, separator, attached = arg.partition("=")
        if name in ("--tensor-parallel-size", "--tp-size", "--tp", "-tp"):
            seen, value = True, attached if separator else (argv[index + 1] if index + 1 < len(argv) else None)
    if not seen:
        return {"state": "omitted", "size": None}
    try:
        size = int(value)
    except (TypeError, ValueError):
        size = 0
    return {"state": "stated", "size": size} if size >= 1 else {"state": "malformed", "size": None, "text": value}


def worker_shim_dir() -> Path:
    return Path(__file__).parent / "_worker_shim"


def order_worker_pythonpath(pythonpath: str) -> str:
    """Prepend the worker shim while preserving the existing Python path."""
    shim = str(worker_shim_dir())
    paths = (p for p in pythonpath.split(os.pathsep) if p and os.path.realpath(p) != os.path.realpath(shim))
    return os.pathsep.join(dict.fromkeys([shim, *paths]))


def phase2_worker_environment(
    audit_dir: str | Path, *, pythonpath: str, kineto_collection: bool,
) -> dict[str, str]:
    """Translate profiler calls into native ROCTx ranges even when Kineto is off."""
    env = {
        "PYTHONPATH": order_worker_pythonpath(pythonpath),
        "PROFILELENS_PHASE2": "1",
        "PROFILELENS_ROCPROF_FINALIZE": "fork",
        "PROFILELENS_AUDIT_DIR": str(audit_dir),
    }
    if not kineto_collection:
        env.update(PROFILELENS_KINETO="off", PROFILELENS_EXPORT_PHASE2_TRACE="0")
    return env


def prepare_capture(
    output_dir: str | Path,
    *,
    rocprofv3_path: str = "",
    dtype: str | None = None,
    observed_dtypes: tuple[str, ...] | list[str] = (),
    counter_dtype_hints: tuple[str, ...] | list[str] = (),
    run_roofline: bool = True,
    roofline_cache_dir: str | None = None,
    custom_counters: tuple[str, ...] | list[str] | None = None,
    device_index: int = 0,
    kineto_collection: bool = True,
    pythonpath: str | None = None,
) -> dict[str, Any]:
    """Prepare a shared counter plan and calibration without changing device placement."""
    from profilelens.profile.counter_sets import explicit_counters
    from profilelens.profile.planning import prepare_counter_plan, prepare_roofline
    from profilelens.profile.rocprofv3 import find_rocprofv3, gpu_info, roctx_environment

    if type(device_index) is not int or device_index < 0:
        raise ValueError("device_index must be a nonnegative integer")
    custom_counters = explicit_counters(custom_counters)
    if custom_counters is not None and "GRBM_COUNT" not in custom_counters:
        raise ValueError("capture requires GRBM_COUNT to validate counted dispatches")

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    metadata_path = out / "capture_metadata.json"
    audit = out / ".profilelens_audit"
    if metadata_path.exists() or audit.exists() or any(out.rglob("*.csv")):
        raise FileExistsError(f"capture already prepared or contains artifacts: {out}")

    profiler = find_rocprofv3(rocprofv3_path or None)
    gpu = gpu_info(profiler, device_index)
    observed = [*observed_dtypes, *([dtype] if dtype else [])]
    plan = prepare_counter_plan(
        profiler, observed_dtypes=observed, counter_dtype_hints=counter_dtype_hints,
        custom_counters=custom_counters, device_index=device_index,
        gpu_arch=gpu.arch, allow_partial=not kineto_collection,
    )
    cset = plan.counter_set
    if "GRBM_COUNT" not in cset.counters:
        raise ValueError("capture requires GRBM_COUNT to validate counted dispatches")
    roof = None
    if run_roofline:
        roof = prepare_roofline(gpu, counter_plan=plan, cache_dir=roofline_cache_dir, device_index=device_index)

    env = {
        **roctx_environment(profiler),
        **phase2_worker_environment(
            audit, pythonpath=os.environ.get("PYTHONPATH", "") if pythonpath is None else pythonpath,
            kineto_collection=kineto_collection,
        ),
    }
    backend = "off"
    if kineto_collection:
        kineto = _own_kineto_library()
        backend = "rocprofiler-sdk" if _names_symbol(kineto, "rocprofiler_configure") else "roctracer"
        if backend == "rocprofiler-sdk":
            existing = os.environ.get("ROCP_TOOL_LIBRARIES", "")
            env["ROCP_TOOL_LIBRARIES"] = os.pathsep.join(filter(None, (str(kineto), existing)))
        dtype_dir = out / ".profilelens_dtype"
        dtype_dir.mkdir(exist_ok=True)
        env.update(PROFILELENS_EXPORT_PHASE2_TRACE="1", PROFILELENS_DTYPE_DIR=str(dtype_dir))

    audit.mkdir()
    metadata = {
        "schema_version": CAPTURE_SCHEMA,
        "mode": "same_pass" if kineto_collection else "counter_only",
        "rocprofv3_path": profiler,
        "capture_dir": str(out),
        "device_index": device_index,
        "gpu_info": asdict(gpu),
        "counter_dtype_hints": list(plan.dtype_hints),
        "counter_dtypes": list(plan.dtype_coverage),
        "counter_set_name": cset.name,
        "counter_selection": plan.selection,
        **({"counter_selection_note": plan.selection_note} if plan.selection_note else {}),
        "counters": list(cset.counters),
        "roofline_peaks": asdict(roof.peaks) if roof else None,
        "roofline_reference_dtype": roof.peaks.detected_dtype if roof else None,
        "peaks_by_dtype": {key: asdict(value) for key, value in roof.peaks_by_dtype.items()} if roof else {},
        "kineto_gpu_backend": backend,
        "observed_dtypes": observed,
        "worker_environment": env,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def _own_kineto_library() -> Path:
    """Locate the workload's Kineto library without importing PyTorch."""
    spec = importlib.util.find_spec("torch")
    if not spec or not spec.origin:
        raise RuntimeError("same-pass capture requires a torch installation")
    library = Path(spec.origin).parent / "lib" / "libtorch_cpu.so"
    if not library.is_file():
        raise RuntimeError(f"Kineto SDK client library not found: {library}")
    return library


def build_capture_command(metadata: dict[str, Any], user_command: list[str], *,
                          kernel_names: list[str] | tuple[str, ...] | None = None) -> list[str]:
    """Build a launch that filters counters by kernel while tracing all dispatches."""
    from profilelens.profile.rocprofv3 import build_command, build_kernel_regex

    counters = metadata.get("counters")
    if metadata.get("schema_version") != CAPTURE_SCHEMA or not metadata.get("capture_dir"):
        raise ValueError("use metadata returned by prepare_capture")
    if (
        not isinstance(counters, list)
        or not counters
        or any(not isinstance(name, str) or not name or name.startswith("-") for name in counters)
    ):
        raise ValueError("capture metadata has invalid counter names")
    if (
        not isinstance(user_command, (list, tuple))
        or not user_command
        or any(not isinstance(arg, str) for arg in user_command)
    ):
        raise ValueError("user_command must be a nonempty argument list")
    capture = Path(metadata["capture_dir"])
    if any(capture.rglob("*counter_collection*.csv")) or any(capture.rglob("*kernel_trace*.csv")):
        raise FileExistsError(f"capture already contains workload artifacts: {capture}")
    return build_command(
        metadata["rocprofv3_path"],
        metadata["capture_dir"],
        tuple(counters),
        build_kernel_regex(list(kernel_names)) if kernel_names else "",
        user_command,
        process_sync=False,
        kernel_trace=True,
        marker_trace=True,
        selected_regions=True,
    )


def _trace_export(capture_dir: Path, trace: Path, audit_dir: str | Path | None) -> dict:
    digest = sha256_of(trace)
    exports = []
    for payload in _audit_payloads(Path(audit_dir or capture_dir / ".profilelens_audit")):
        exports.extend(
            e
            for e in payload.get("trace_exports", [])
            if e.get("sha256") == digest and e.get("phase2") is True
        )
    matches = {(str(e["process_id"]), e["region_name"]): e for e in exports}
    if len(matches) != 1:
        hint = ""
        if not matches:
            hint = (
                ". No worker audit names this trace: the ProfileLens worker shim did not run in the "
                "process that exported it. Check that no other sitecustomize precedes "
                f"{worker_shim_dir()} on that process's PYTHONPATH (order_worker_pythonpath)"
            )
        raise ValueError(
            f"trace requires one successful same-pass export mapping; found {len(matches)}{hint}"
        )
    return next(iter(matches.values()))


def _fork_pid_overrides(capture: Path, pid: str, audit_dir: str | Path | None) -> dict[str, str]:
    """Map a worker's file PID to the SDK-cached ancestor PID in its CSV rows."""
    ancestry = {}
    for payload in _audit_payloads(Path(audit_dir or capture / ".profilelens_audit")):
        if payload.get("pid") is not None and payload.get("ppid") is not None:
            ancestry[str(payload["pid"])] = str(payload["ppid"])
    ancestors = set()
    current = pid
    while current in ancestry and ancestry[current] not in ancestors:
        current = ancestry[current]
        ancestors.add(current)
    raw_pids = set()
    for path in capture.rglob(f"{pid}_*.csv"):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                raw_pid = row.get("Process_Id") or row.get("Process_ID") or row.get("process-id")
                if raw_pid:
                    raw_pids.add(str(raw_pid))
    if len(raw_pids) != 1 or not raw_pids <= ancestors:
        raise ValueError(
            "CSV PID mismatch is not explained by the exporting worker's audited ancestry"
        )
    return {pid: next(iter(raw_pids))}


def _dispatch_identity(dispatch) -> tuple[str, str, str, str]:
    identity = (dispatch.process_id, dispatch.agent_id, dispatch.queue_id, dispatch.dispatch_id)
    if not all(identity):
        raise ValueError("same-pass capture requires process, agent, queue and dispatch IDs")
    return identity


def _unique_dispatches(dispatches, label):
    result = {}
    for dispatch in dispatches:
        key = _dispatch_identity(dispatch)
        if key in result:
            raise ValueError(f"duplicate {label} dispatch identity: {key}")
        result[key] = dispatch
    return result


def captured_agent(capture: Path, pid: str, agent: str) -> dict[str, str]:
    match = re.fullmatch(r"(?:Agent\s+)?(\d+)", agent)
    if not match:
        raise ValueError(f"invalid captured GPU agent {agent!r}")
    node = match[1]
    identities = set()
    for path in capture.rglob(f"{pid}_agent_info.csv"):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("Node_Id") == node and row.get("Agent_Type") == "GPU" and row.get("Gpu_Id"):
                    identities.add(row["Gpu_Id"])
    if len(identities) != 1:
        raise ValueError(f"worker {pid} agent_info.csv does not identify one GPU for {agent}")
    return {"agent_id": agent, "node_id": node, "gpu_id": identities.pop()}


def _prepared_roofline_references(metadata: dict, gpu: GpuInfo, metadata_path: Path):
    from profilelens.profile.roofline import load_roofline_peaks

    source = str(metadata_path)
    raw_reference = metadata.get("roofline_peaks")
    declared_dtype = metadata.get("roofline_reference_dtype")
    reference = None
    if raw_reference is not None:
        if "roofline_reference_dtype" in metadata and declared_dtype is None:
            raise ValueError(f"{source}: roofline reference is missing its declared dtype")
        reference = load_roofline_peaks(
            raw_reference, gpu_model=gpu.model, expected_dtype=declared_dtype,
            source=f"{source} roofline_peaks",
        )
    elif declared_dtype is not None:
        raise ValueError(f"{source}: roofline dtype is declared without a reference")
    raw_by_dtype = metadata.get("peaks_by_dtype", {})
    if not isinstance(raw_by_dtype, dict):
        raise ValueError(f"{source}: roofline peaks_by_dtype must be an object")
    peaks_by_dtype = {
        key: load_roofline_peaks(
            value, gpu_model=gpu.model, expected_dtype=key,
            source=f"{source} peaks_by_dtype[{key!r}]",
        )
        for key, value in raw_by_dtype.items()
    }
    return reference, peaks_by_dtype


def terminal_pause_native(controls: list, pid: str, start: int, end: int) -> dict:
    """Verify an uninterrupted resume-to-pause interval around the range with no later resume."""
    own = [row for row in controls if row[3] in (pid, "")]
    malformed = [row for row in own if row[1] is None or row[2] is None]
    inverted = [row for row in own if row not in malformed and row[2] < row[1]]
    mine = sorted((row for row in own if row not in malformed and row not in inverted),
                  key=lambda row: (row[1], row[2]))
    resumes = [row for row in mine if row[0] == "roctxProfilerResume"]
    pauses = [row for row in mine if row[0] == "roctxProfilerPause"]
    problems: list[str] = []
    if malformed:
        problems.append(f"{len(malformed)} control row(s) of this worker with a missing or non-integer timestamp ("
                        + ", ".join(f"{row[0]} {row[1]!r}..{row[2]!r}" for row in malformed[:4])
                        + "): when they ran is not known, so a later resume is not excluded")
    if inverted:
        problems.append(f"{len(inverted)} control row(s) of this worker that end before they start ("
                        + ", ".join(f"{row[0]} {row[1]}..{row[2]}" for row in inverted[:4]) + ")")
    before = [row for row in resumes if row[2] <= start]
    resume = before[-1] if before else None
    if resume is None:
        problems.append("no roctxProfilerResume row of this worker ends before its range starts")
    # Include control calls already in progress when the resume began.
    opened = resume[1] if resume else start
    between = [row for row in mine if row is not resume and row[1] < end and row[2] > opened]
    if between:
        problems.append(f"{len(between)} control row(s) of this worker between its resume and the end of its range ("
                        + ", ".join(f"{row[0]} {row[1]}..{row[2]}" for row in between[:4]) + ")")
    after = [row for row in pauses if row[1] >= end]
    pause = after[0] if after else None
    if pause is None:
        problems.append("no roctxProfilerPause row of this worker starts after its range ends"
                        + (f" ({len(pauses)} pause row(s) of it are earlier)" if pauses else "")
                        + (f"; {sum(1 for row in controls if row[3] not in (pid, '') and row[0] == 'roctxProfilerPause')}"
                           " pause row(s) of other processes do not count"
                           if any(row[3] not in (pid, "") and row[0] == "roctxProfilerPause" for row in controls)
                           else ""))
    else:
        across = [row for row in mine if row is not pause and row not in between
                  and row[1] < pause[2] and pause[1] < row[2]]
        if across:
            problems.append(f"{len(across)} control row(s) of this worker overlap its pause row ("
                            + ", ".join(f"{row[0]} {row[1]}..{row[2]}" for row in across[:4]) + ")")
    reopened = [row for row in resumes if row[1] >= end]
    if reopened:
        problems.append(f"{len(reopened)} roctxProfilerResume row(s) of this worker after the end of its range (at "
                        + ", ".join(str(row[1]) for row in reopened[:4]) + "): collection was re-opened")
    return {
        "verified": not problems, "process_id": pid, "range_ns": [start, end],
        "resume_row_ns": list(resume[1:3]) if resume else None, "pause_row_ns": list(pause[1:3]) if pause else None,
        "pause_after_range_end_ns": pause[1] - end if pause else None,
        "control_rows_of_this_worker": len(own),
        "control_rows_of_other_processes": len(controls) - len(own),
        **({"control_rows_rejected": len(malformed) + len(inverted)} if malformed or inverted else {}),
        "problems": problems,
        "source": "the roctxProfilerResume / roctxProfilerPause rows of the worker's marker_api_trace.csv (SDK "
                  "clock), read in the pass that reads its range"}


def analyze_capture_window(
    capture_dir: str | Path,
    trace_file: str | Path,
    *,
    kernel_names: list[str] | tuple[str, ...] | None = None,
    output_dir: str | Path | None = None,
    per_kernel_dtype: dict[str, tuple[str, str]] | None = None,
    audit_dir: str | Path | None = None,
) -> tuple[ProfilingResult, dict[str, Any]]:
    """Validate and analyze one completed same-pass capture window."""
    from profilelens.profile.dtype_detect import (
        dtype_from_kernel_name,
        refine_dtype_with_measurement,
        operand_sources,
        summarize_operands,
    )
    from profilelens.profile.kernel_names import _demangle_symbol
    from profilelens.profile.kernel_context import _normalize_trace_dtype
    from profilelens.profile.metrics import compute_kernel_metrics
    from profilelens.profile.planning import missing_families
    from profilelens.profile.roofline import kernel_roofline_peaks
    from profilelens.profile.parser import (
        aggregate_window_dispatches,
        parse_counter_collection,
        parse_graph_shape_ranges,
        parse_kernel_trace,
        parse_marker_ranges,
        parse_shape_ranges,
    )

    capture = Path(capture_dir).resolve()
    trace_path = Path(trace_file).resolve()
    metadata = _read_json_object(capture / "capture_metadata.json", "capture metadata")
    if metadata.get("schema_version") != CAPTURE_SCHEMA or metadata.get("mode") != "same_pass":
        raise ValueError("capture metadata must declare same_pass mode")
    requested = metadata.get("counters")
    if (
        not isinstance(requested, list)
        or not requested
        or any(not isinstance(name, str) or not name for name in requested)
        or len(requested) != len(set(requested))
    ):
        raise ValueError("capture metadata requires a unique nonempty counter list")
    if "GRBM_COUNT" not in requested:
        raise ValueError("same-pass capture requires GRBM_COUNT in its requested counter set")
    required_csvs = ("kernel_trace", "marker_api_trace", "counter_collection")
    missing_csvs = [kind for kind in required_csvs if not any(capture.rglob(f"*{kind}*.csv"))]
    if missing_csvs:
        raise ValueError(
            "native ROCprofiler CSV output was not flushed (missing "
            + ", ".join(missing_csvs)
            + "); check worker shutdown and finalization"
        )
    owner = _trace_export(capture, trace_path, audit_dir)
    pid, region_name = str(owner["process_id"]), owner["region_name"]
    overrides = {}
    all_regions = parse_marker_ranges(str(capture), strict=True)
    if not any(r.process_id == pid and r[0] == region_name for r in all_regions):
        overrides = _fork_pid_overrides(capture, pid, audit_dir)
        all_regions = parse_marker_ranges(str(capture), process_id_overrides=overrides, strict=True)
    regions = [region for region in all_regions if region.process_id == pid]
    matching = [region for region in regions if region[0] == region_name]
    if len(matching) != 1 or matching[0][2] <= matching[0][1]:
        raise ValueError("trace export does not identify one completed PMC region")
    _, start, end = matching[0]
    if any(
        region[0] != region_name and max(start, region[1]) < min(end, region[2])
        for region in regions
    ):
        raise ValueError("overlapping PMC regions make window ownership ambiguous")

    def in_window(dispatch):
        if dispatch.process_id != pid:
            return False
        overlaps = dispatch.start_ns < end and dispatch.end_ns > start
        starts_inside = start <= dispatch.start_ns < end
        if overlaps or starts_inside:
            if dispatch.start_ns < start or dispatch.end_ns > end or dispatch.duration_ns <= 0:
                raise ValueError("GPU dispatch crosses or has invalid window boundaries")
            return True
        return False

    native = [
        dispatch
        for dispatch in parse_kernel_trace(
            str(capture),
            process_id_overrides=overrides,
            strict=True,
            only_pids={pid},
        )
        if in_window(dispatch)
    ]
    counters = [
        dispatch
        for dispatch in parse_counter_collection(
            str(capture),
            process_id_overrides=overrides,
            strict=True,
            only_pids={pid},
        )
        if in_window(dispatch)
    ]
    if not native or not counters:
        raise ValueError("window requires both actual kernel trace and PMC dispatches")
    agents = {dispatch.agent_id for dispatch in native}
    if len(agents) != 1:
        raise ValueError("a capture window requires one GPU agent per worker")
    gpu_identity = captured_agent(capture, pid, agents.pop())
    native_by_id = _unique_dispatches(native, "native")
    counter_by_id = _unique_dispatches(counters, "PMC")
    for key, counted in counter_by_id.items():
        traced = native_by_id.get(key)
        if traced is None:
            raise ValueError(f"PMC dispatch identity has no native trace match: {key}")
        if (
            boundary_kernel_name(counted.kernel_name) != boundary_kernel_name(traced.kernel_name)
            or counted.start_ns != traced.start_ns
            or counted.end_ns != traced.end_ns
        ):
            raise ValueError(f"PMC/native dispatch name or timestamps differ: {key}")
        if counted.counters.get("GRBM_COUNT", 0) <= 0:
            raise ValueError("every counted dispatch requires positive GRBM_COUNT")

    payload = _read_trace_payload(trace_path)
    gpu_events = [
        event
        for event in payload.get("traceEvents", [])
        if event.get("ph") == "X" and event.get("cat") == "kernel"
    ]
    torch_counts = Counter(boundary_kernel_name(event["name"]) for event in gpu_events)
    native_counts = Counter(boundary_kernel_name(dispatch.kernel_name) for dispatch in native)
    # ROCTracer may classify HIP copy and fill kernels as memory events.
    roctracer_kineto = metadata.get("kineto_gpu_backend") == "roctracer"
    runtime_internal = Counter(
        {name: count for name, count in native_counts.items() if name.startswith("__amd_rocclr_")}
        if roctracer_kineto
        else {}
    )
    torch_compared = (
        Counter({name: count for name, count in torch_counts.items() if not name.startswith("__amd_rocclr_")})
        if roctracer_kineto
        else torch_counts
    )
    native_compared = native_counts - runtime_internal
    if not gpu_events or torch_compared != native_compared:
        differing = sorted(
            name for name in set(torch_compared) | set(native_compared)
            if torch_compared.get(name, 0) != native_compared.get(name, 0)
        )
        shown = "; ".join(
            f"{name[:80]}: torch {torch_compared.get(name, 0)}, rocprof {native_compared.get(name, 0)}"
            for name in differing[:5]
        )
        raise ValueError(
            "torch and rocprof window GPU dispatch populations differ"
            + (f" ({len(differing)} kernel name(s): {shown})" if differing else " (no torch GPU events)")
        )
    # Launch order is diagnostic because independent queues may interleave differently.
    runtime_prefix = "__amd_rocclr_"
    torch_order = [
        boundary_kernel_name(event["name"])
        for event in sorted(gpu_events, key=lambda event: float(event.get("ts", 0)))
        if not (roctracer_kineto and boundary_kernel_name(event["name"]).startswith(runtime_prefix))
    ]
    native_order = [
        boundary_kernel_name(dispatch.kernel_name)
        for dispatch in sorted(native, key=lambda dispatch: dispatch.start_ns)
        if not (roctracer_kineto and boundary_kernel_name(dispatch.kernel_name).startswith(runtime_prefix))
    ]
    torch_durations, native_durations = defaultdict(list), defaultdict(list)
    for event in gpu_events:
        duration = float(event["dur"]) * 1000
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("torch GPU dispatch has an invalid duration")
        torch_durations[boundary_kernel_name(event["name"])].append(duration)
    for dispatch in native:
        native_durations[boundary_kernel_name(dispatch.kernel_name)].append(dispatch.duration_ns)
    if not roctracer_kineto:
        for name in native_durations:
            pairs = zip(sorted(torch_durations[name]), sorted(native_durations[name]))
            if any(abs(a - b) > 2 for a, b in pairs):
                raise ValueError(f"torch and rocprof dispatch durations differ: {name}")

    if kernel_names is not None and (
        not kernel_names
        or any(
            not isinstance(name, str) or not boundary_kernel_name(name) for name in kernel_names
        )
    ):
        raise ValueError("kernel_names must contain at least one nonempty kernel name")
    wanted = {boundary_kernel_name(name) for name in kernel_names or native_counts}
    measured = {boundary_kernel_name(dispatch.kernel_name) for dispatch in counters}
    missing = wanted - measured
    if missing:
        raise ValueError(f"selected kernels lack same-window counters: {sorted(missing)}")
    selected_native = [
        dispatch for dispatch in native if boundary_kernel_name(dispatch.kernel_name) in wanted
    ]
    selected_counters = [
        dispatch for dispatch in counters if boundary_kernel_name(dispatch.kernel_name) in wanted
    ]
    for traced in selected_native:
        key = _dispatch_identity(traced)
        if key not in counter_by_id:
            raise ValueError(f"unsampled capture has incomplete selected-kernel coverage: {key}")
        missing_counters = set(requested) - counter_by_id[key].counters.keys()
        if missing_counters:
            raise ValueError(
                f"selected dispatch {key} lacks requested counters: "
                + ", ".join(sorted(missing_counters))
            )
    native_count = len(selected_native)
    selected_native = [
        replace(dispatch, kernel_name=canonical_kernel_name(dispatch.kernel_name))
        for dispatch in selected_native
    ]
    selected_counters = [
        replace(
            dispatch,
            kernel_name=canonical_kernel_name(
                native_by_id[_dispatch_identity(dispatch)].kernel_name
            ),
        )
        for dispatch in selected_counters
    ]
    graph_markers = parse_graph_shape_ranges(str(capture), process_id_overrides=overrides)
    shape_markers = parse_shape_ranges(str(capture), process_id_overrides=overrides)
    types_by_external_id = defaultdict(set)
    for event in payload.get("traceEvents", []):
        args = event.get("args", {})
        if event.get("cat") == "cpu_op" and "External id" in args:
            for raw_type in args.get("Input type", []):
                dtype = _normalize_trace_dtype(raw_type)
                if dtype:
                    types_by_external_id[str(args["External id"])].add(dtype)
    # Keep dispatches without shape markers in a separate row.
    aggregates = aggregate_window_dispatches(
        selected_native, selected_counters, markers=shape_markers, graph_markers=graph_markers, regions=matching,
    )

    dtype_sidecar = capture / ".profilelens_dtype" / f"{pid}.json"
    sidecar = (
        expand_capture_graphs(_read_json_object(dtype_sidecar, "dtype sidecar"))
        if dtype_sidecar.is_file() else {}
    )
    types_by_symbol = defaultdict(set)
    for event in gpu_events:
        types = types_by_external_id.get(str(event.get("args", {}).get("External id")), set())
        types_by_symbol[boundary_kernel_name(event["name"])].update(types)
    names = [agg.kernel_name for agg in aggregates]
    trace_dtypes = {name: sorted(types_by_symbol[boundary_kernel_name(name)]) for name in names}
    candidates = operand_sources(names, sidecar, trace_dtypes)
    resolved, _ = summarize_operands(candidates)
    explicit_dtypes = {}
    for name, evidence in (per_kernel_dtype or {}).items():
        if (
            not isinstance(evidence, (tuple, list))
            or len(evidence) != 2
            or not all(isinstance(value, str) and value for value in evidence)
        ):
            raise ValueError("per_kernel_dtype requires (dtype, evidence_source) entries")
        normalized = normalize_dtype(evidence[0])
        explicit_dtypes[name] = (normalized, evidence[1])
    add_canonical_aliases(explicit_dtypes)
    for aggregate in aggregates:
        supplied = lookup_kernel(explicit_dtypes, aggregate.kernel_name)
        if supplied is not None:
            resolved[aggregate.kernel_name] = supplied
    add_canonical_aliases(resolved)
    gpu = GpuInfo(**metadata["gpu_info"])
    reference, peaks_by_dtype = _prepared_roofline_references(
        metadata, gpu, capture / "capture_metadata.json",
    )
    profiles, observed_peaks, demangled_names = [], {}, {}
    for aggregate in aggregates:
        evidence = lookup_kernel(
            resolved, aggregate.kernel_name, (UNKNOWN_DTYPE, "unresolved")
        )
        # Graph keys use raw symbols even when reports display demangled names.
        display_name = canonical_kernel_name(_demangle_symbol(aggregate.kernel_name))
        if evidence[0] == UNKNOWN_DTYPE and display_name != aggregate.kernel_name:
            named = dtype_from_kernel_name(display_name)
            if named is not None:
                evidence = (named, "name_fallback")
        supplied = lookup_kernel(explicit_dtypes, aggregate.kernel_name)
        if supplied is not None:
            # Explicit dtypes take precedence over counter inference.
            dtype, source, family_mix = supplied[0], supplied[1], {}
        else:
            dtype, source, family_mix = refine_dtype_with_measurement(
                display_name, evidence, aggregate.avg_counters,
            )
        kernel_peaks = kernel_roofline_peaks(dtype, family_mix, peaks_by_dtype, reference)
        if kernel_peaks and kernel_peaks.peak_compute_tflops and dtype != "MIXED":
            observed_peaks[dtype] = kernel_peaks
        profile = compute_kernel_metrics(
            aggregate,
            kernel_peaks,
            dtype,
            gpu_info=gpu,
            dtype_source=source,
            dtype_evidence=(
                f"{evidence[0]}/{evidence[1]}" if (dtype, source) != tuple(evidence) else ""
            ),
            mfma_roof_weights=family_mix if dtype == "MIXED" else None,
            missing_families=missing_families(
                supplied[:1] if supplied else candidates[aggregate.kernel_name] or evidence[:1],
                aggregate.avg_counters,
            ),
        )
        if display_name != aggregate.kernel_name:
            demangled_names[aggregate.kernel_name] = display_name
        profiles.append(profile)
    # Separate unresolved dtypes from kernels with zero observed matrix work.
    unresolved = tuple(
        dict.fromkeys(
            profile.kernel_name for profile in profiles
            if profile.detected_dtype == UNKNOWN_DTYPE
            and profile.dtype_source != "unresolved_no_mfma_work"
        )
    )
    no_matrix_work = tuple(
        dict.fromkeys(
            profile.kernel_name for profile in profiles
            if profile.dtype_source == "unresolved_no_mfma_work"
        )
    )
    calibration = [
        {"kernel_name": profile.kernel_name, "shape_sig": profile.shape_sig, "warning": warning}
        for profile in profiles for warning in profile.calibration_warnings
    ]
    if calibration:
        warnings.warn(
            f"{len(calibration)} kernel row(s) exceed 100% of a roofline reference peak "
            f"(first: {calibration[0]['kernel_name']}: {calibration[0]['warning']})",
            UserWarning,
            stacklevel=2,
        )
    if unresolved:
        warnings.warn(
            format_unresolved_dtype_warning(unresolved),
            UserWarning,
            stacklevel=2,
        )
    observed = tuple(
        sorted(
            {
                profile.detected_dtype
                for profile in profiles
                if profile.detected_dtype != UNKNOWN_DTYPE
            }
        )
    )
    dtype_sources = Counter(profile.dtype_source for profile in profiles)
    result = ProfilingResult(
        counter_aggregation="arithmetic_mean_per_process_gpu_agent",
        gpu_arch=gpu.arch,
        gpu_model=gpu.model,
        detected_dtype=observed[0] if len(observed) == 1 and not unresolved else UNKNOWN_DTYPE,
        kernels=tuple(profiles),
        roofline_peaks=reference,
        peaks_by_dtype={**peaks_by_dtype, **observed_peaks},
        counter_set_name=metadata["counter_set_name"],
        counter_selection=metadata.get("counter_selection"),
        counters_used=tuple(requested),
        output_dir=str(output_dir or capture),
        profiling_duration_s=(end - start) / 1e9,
        observed_dtypes=observed,
        counter_dtype_hints=tuple(metadata.get("counter_dtype_hints", ())),
        counter_dtypes=tuple(metadata.get("counter_dtypes", ())),
        unresolved_kernels=unresolved,
        # Same-pass windows have no independent Perfetto timing.
        trace_context_source="none_capture_window",
    )
    provenance = {
        "mode": "same_pass",
        "process_id": pid,
        "region_name": region_name,
        "file_pid_to_cached_ancestor_pid": overrides,
        "trace_path": str(trace_path),
        "trace_sha256": owner["sha256"],
        "original_export_path": owner["trace_path"],
        "start_ns": start,
        "end_ns": end,
        "torch_gpu_dispatches": len(gpu_events),
        "rocprof_gpu_dispatches": len(native),
        "counter_dispatches": len(counters),
        "selected_dispatches": native_count,
        "torch_native_population_and_durations_match": not roctracer_kineto,
        "torch_native_population_match": True,
        "torch_native_durations_checked": not roctracer_kineto,
        # Only SDK-backed Kineto supplies comparable per-dispatch durations.
        "cross_check": {
            "method": (
                "roctracer_per_name_launch_counts" if roctracer_kineto
                else "sdk_names_launch_counts_and_durations"
            ),
            "passed": True,
            "kernel_names_compared": len(native_compared),
            "launches_compared": sum(native_compared.values()),
            "durations_checked": not roctracer_kineto,
            "launch_order_match": torch_order == native_order,
            "runtime_internal_native_dispatches": dict(runtime_internal),
            "runtime_internal_torch_events": {
                name: count for name, count in torch_counts.items()
                if roctracer_kineto and name.startswith(runtime_prefix)
            },
            "not_covered": (
                ["per-launch durations (ROCTracer Kineto durations are not dispatch durations)",
                 "launch counts of the HIP runtime's own __amd_rocclr_* kernels"]
                if roctracer_kineto else []
            ),
        },
        "kineto_gpu_backend": metadata.get("kineto_gpu_backend", "rocprofiler-sdk"),
        "runtime_internal_native_dispatches": dict(runtime_internal),
        "runtime_internal_torch_events_not_compared": {
            name: count for name, count in torch_counts.items()
            if roctracer_kineto and name.startswith("__amd_rocclr_")
        },
        "pmc_native_identity_and_timestamps_match": True,
        "requested_counter_coverage_complete": True,
        "dispatch_population_and_durations_match": not roctracer_kineto,
        "gpu_identity": gpu_identity,
        "dtype_resolution": {
            "rows": len(profiles),
            "by_source": dict(sorted(dtype_sources.items())),
            "unresolved_kernels": list(unresolved),
            "no_matrix_work_in_collected_families": list(no_matrix_work),
            "mixed_precision_kernels": sorted(
                {profile.kernel_name for profile in profiles if profile.detected_dtype == "MIXED"}
            ),
        },
        "roofline_calibration_warnings": calibration,
        "device_index": metadata.get("device_index"),
        "sample_iteration_ids": [],
        "selected_kernels": sorted(wanted),
        "demangled_kernel_names": demangled_names,
        "capture_metadata_sha256": sha256_of(capture / "capture_metadata.json"),
        "raw_csv_sha256": {
            str(path.relative_to(capture)): sha256_of(path) for path in sorted(capture.rglob("*.csv"))
        },
    }
    return result, provenance
