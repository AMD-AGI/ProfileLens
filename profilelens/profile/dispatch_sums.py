# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Sum complete counter vectors within each worker's verified ROCTx range."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Collection

from profilelens.profile.kernel_names import replay_key


class RangeNotClosed(ValueError):
    """The worker has no uniquely identifiable closed ROCTx range."""


class LifeMarkers:
    """Read each marker file once and isolate malformed rows by worker."""

    def __init__(self, capture: Path) -> None:
        from profilelens.profile.parser import marker_rows

        self.files: list[dict] = []
        for path in sorted(capture.rglob("*marker_api_trace.csv")):
            stem = path.name.split("_", 1)[0]
            found = {"file": path.name, "pid": stem if stem.isdigit() else "", "rows": [], "error": "", "named": set()}
            self.files.append(found)

            def reject(pid, error):
                found["error"] = found["error"] or str(error)
                found["named"].add(pid)

            try:
                found["rows"].extend(marker_rows(path, found["pid"], strict=True, rejected=reject))
            except (OSError, ValueError, csv.Error) as error:
                found["error"] = found["error"] or (
                    f"{path.name}: the marker file cannot be read "
                    f"({type(error).__name__}: {getattr(error, 'strerror', None) or error})")

    def of(self, pid: str, overrides: dict[str, str] | None = None) -> tuple[list, list]:
        """Resolve ranges and control rows by worker, accounting for cached parent PIDs."""
        from profilelens.profile.parser import RegionMarker, _csv_pid

        pid, ranges, controls = str(pid), [], []
        for found in self.files:
            if found["error"] and (not found["pid"] or pid == found["pid"] or pid in found["named"]):
                raise ValueError(found["error"])
            for name, start, end, stated in found["rows"]:
                owner = _csv_pid({"Process_Id": stated}, found["pid"], overrides)
                if name.startswith("pl_region_"):
                    ranges.append(RegionMarker(name, start, end, process_id=owner))
                else:
                    controls.append((name, start, end, owner if owner.isdigit() else found["pid"]))
        return ranges, controls

    def not_read_whole(self) -> dict:
        """List unreadable marker files that could conceal another worker's control events."""
        names = [found["file"] for found in self.files if found["error"]]
        return {"marker_files_not_read_whole": names} if names else {}


def life_markers(capture: Path) -> LifeMarkers:
    return LifeMarkers(capture)


def _rows(path: Path, *, counters=False, rejected=None):
    from profilelens.profile.parser import dispatch_rows

    required = ("Kernel_Name", "Agent_Id", "Queue_Id", "Dispatch_Id", "Kernel_Id",
                "Start_Timestamp", "End_Timestamp")
    if counters:
        required += ("Process_Id", "Counter_Name", "Counter_Value")
    with path.open(newline="", encoding="utf-8", errors="replace") as stream:
        yield from dispatch_rows(csv.DictReader(stream), path.name, strict=True, required=required, rejected=rejected)


def worker_sums(capture: Path, pid: str | int, region_name: str, wanted: Collection[str], *,
                markers: LifeMarkers | None = None) -> dict:
    from profilelens.profile.rocprofv3 import GpuInfo
    from profilelens.profile.capture import (
        CAPTURE_SCHEMA,
        _fork_pid_overrides,
        _prepared_roofline_references,
        captured_agent,
        terminal_pause_native,
    )

    capture, pid = Path(capture), str(pid)
    metadata = json.loads((capture / "capture_metadata.json").read_text())
    if metadata.get("schema_version") != CAPTURE_SCHEMA or metadata.get("mode") != "counter_only":
        raise ValueError("expected ProfileLens 2.0 counter-only capture metadata")
    planned = metadata.get("counters")
    if (not isinstance(planned, list) or not planned or len(planned) != len(set(planned))
            or any(not isinstance(name, str) or not name for name in planned)):
        raise ValueError("capture metadata requires a unique nonempty counter list")
    markers = markers if markers is not None else life_markers(capture)
    ranges, controls = markers.of(pid)
    overrides: dict[str, str] = {}
    if not any(found.process_id == pid and found[0] == region_name for found in ranges):
        if not any(capture.rglob(f"{pid}_*.csv")):
            # The profiler writes each worker's files at process exit.
            raise RangeNotClosed(
                f"no completed range {region_name} of worker {pid}: the profiler wrote no file of this worker (no "
                f"{pid}_marker_api_trace.csv, {pid}_kernel_trace.csv or {pid}_counter_collection.csv in the capture)")
        try:
            overrides = _fork_pid_overrides(capture, pid, None)
        except ValueError as error:
            # Only a different numeric PID establishes a process mismatch.
            own, other = sorted(capture.rglob(f"{pid}_*.csv")), False
            try:
                for path in own:
                    with path.open(newline="", errors="replace") as stream:
                        other = other or any(
                            token.isdecimal() and (not pid.isdecimal() or int(token) != int(pid))
                            for token in (str(row.get("Process_Id") or row.get("Process_ID")
                                              or row.get("process-id") or "").strip()
                                          for row in csv.DictReader(stream)))
            except (OSError, csv.Error):
                pass
            absent = [f"{pid}_{kind}.csv" for kind in ("marker_api_trace", "kernel_trace", "counter_collection")
                      if not any(path.name == f"{pid}_{kind}.csv" for path in own)]
            said = (str(error) if other else
                    "no completed native marker range could be verified for this worker" + (
                        f": the capture holds no {', '.join(absent)} of it (only "
                        f"{', '.join(sorted({path.name for path in own}))})" if absent else ""))
            raise RangeNotClosed(f"no completed range {region_name} of worker {pid} ({said})") from error
        ranges, controls = markers.of(pid, overrides)
    mine = [found for found in ranges if found.process_id == pid]
    named = [found for found in mine if found[0] == region_name]
    if len(named) != 1 or named[0][2] <= named[0][1]:
        raise RangeNotClosed(f"the marker records of worker {pid} hold {len(named)} completed range(s) {region_name}")
    start, end = named[0][1], named[0][2]
    if any(found[0] != region_name and max(start, found[1]) < min(end, found[2]) for found in mine):
        raise ValueError(f"another range of worker {pid} overlaps {region_name}: its dispatches have no one owner")
    files = {kind: sorted(path for path in capture.rglob(f"{pid}_{kind}.csv")) for kind in ("kernel_trace",
                                                                                          "counter_collection")}
    if not files["kernel_trace"]:
        raise ValueError(f"the capture holds no kernel trace of worker {pid} ({pid}_kernel_trace.csv)")
    keys: dict[str, str] = {}
    native = {"dispatches": 0, "outside": 0, "crossing": 0}
    names: set[str] = set()
    agents: set[str] = set()
    seen: set[tuple[str, str]] = set()
    selected: dict[tuple[str, str], tuple[str, str, int, int]] = {}
    kernels: dict[str, dict] = {}

    def kernel(name: str) -> dict:
        return kernels.setdefault(name, {
            "key": keys[name], "dispatches": 0, "counted": 0, "malformed": 0,
            "uncounted": 0, "counters": {}, "defects": {}})

    def defect(name: str, code: str, what: str) -> None:
        found = kernel(name)["defects"].setdefault(code, {"count": 0, "first": what})
        found["count"] += 1

    own = (pid, overrides.get(pid))
    for path in files["kernel_trace"]:
        for row, begin, finish, line in _rows(path):
            if begin < start or finish > end:
                native["outside"] += 1
                native["crossing"] += begin < end and finish > start
                continue
            name, agent, kernel_id = row['Kernel_Name'], row['Agent_Id'].strip(), row['Kernel_Id'].strip()
            identity = (row['Queue_Id'].strip(), row['Dispatch_Id'].strip())
            process = row.get("Process_Id", "").strip() or pid
            if not (name.strip() and agent and kernel_id and all(identity)) or identity in seen or process not in own:
                raise ValueError(
                    f"{path.name}: row {line}: a native dispatch inside the range "
                    + ("is there twice" if identity in seen else f"is of process {process}" if process not in own
                       else "has no kernel name, agent, kernel id, queue or dispatch id")
                    + f" (queue {identity[0]!r}, dispatch {identity[1]!r})")
            seen.add(identity)
            native["dispatches"] += 1
            names.add(name)
            agents.add(agent)
            if name not in keys:
                keys[name] = replay_key(name)
            if keys[name] in wanted:
                selected[identity] = (name, kernel_id, begin, finish)
                found = kernel(name)
                found["dispatches"] += 1
    if not native["dispatches"]:
        raise ValueError(f"no native dispatch of worker {pid} lies inside its range {region_name}")
    if len(agents) != 1:
        raise ValueError(f"the dispatches of worker {pid} ran on {len(agents)} GPU agents: a rank has one device")
    agent = agents.pop()
    device = captured_agent(capture, pid, agent)
    gpu = GpuInfo(**metadata["gpu_info"])
    reference, by_dtype = _prepared_roofline_references(metadata, gpu, capture / "capture_metadata.json")

    # Accept a dispatch only when each planned counter appears exactly once.
    position = {name: number for number, name in enumerate(planned)}
    pending: dict[tuple[str, str], list] = {}
    records = {"rows": 0, "outside_rows": 0, "unreadable_rows": 0, "first_unreadable_row": None, "not_selected": {}}

    def unreadable(error):
        records["unreadable_rows"] += 1
        records["first_unreadable_row"] = records["first_unreadable_row"] or str(error)

    for path in files["counter_collection"]:
        for row, begin, finish, _ in _rows(path, counters=True, rejected=unreadable):
            if begin < start or finish > end:
                records["outside_rows"] += 1
                continue
            records["rows"] += 1
            name, identity = row['Kernel_Name'], (row['Queue_Id'].strip(), row['Dispatch_Id'].strip())
            traced = selected.get(identity)
            if name not in keys:
                keys[name] = replay_key(name)
            if keys[name] not in wanted and traced is None:
                records["not_selected"][name] = records["not_selected"].get(name, 0) + 1
                continue
            where = f"queue {identity[0] or '(blank)'}, dispatch {identity[1] or '(blank)'}"
            state = pending.get(identity)
            if traced is not None and state is None:
                pending[identity] = state = [False, [None] * len(planned)]
            counter = row['Counter_Name']
            try:
                value = float(row['Counter_Value'])
            except ValueError:
                value = math.nan
            problem = None
            if row['Process_Id'].strip() not in own or row['Agent_Id'].strip() != agent:
                problem = ("other_process_or_device", f"a counter record of process {row['Process_Id']} on {row['Agent_Id']} in "
                                                      f"the file of worker {pid} on {agent}")
            elif traced is None:
                problem = ("no_native_dispatch", "a counter record of a selected kernel without a native dispatch of "
                                                 "this identity inside the range")
            elif (name, row['Kernel_Id'].strip(), begin, finish) != traced:
                differing = [what for what, stated, native_value in (
                    ("Kernel_Name", name, traced[0]), ("Kernel_Id", row['Kernel_Id'].strip(), traced[1]),
                    ("Start_Timestamp", begin, traced[2]), ("End_Timestamp", finish, traced[3]))
                    if stated != native_value]
                problem = ("record_differs_from_native_dispatch", (
                    f"{counter} states another {', '.join(differing)} than the native row (Kernel_Id "
                    f"{row['Kernel_Id'].strip() or '(blank)'} against {traced[1]})"))
            elif counter not in position or state[1][position[counter]] is not None:
                problem = ("invalid_counter_record", f"{counter or '(blank)'} "
                           + ("is there twice" if counter in position else "is no counter of this capture"))
            elif not math.isfinite(value) or value < 0:
                problem = ("invalid_counter_record", f"{counter} has the value {row['Counter_Value']!r}")
            elif counter == "GRBM_COUNT" and value <= 0:
                problem = ("dispatch_without_activity", "GRBM_COUNT is 0")
            if problem is not None:
                defect(name if traced is None else traced[0], problem[0], f"{where}: {problem[1]}")
                if state is not None:
                    state[0] = True
                continue
            state[1][position[counter]] = value
    for identity, (name, _, _, _) in selected.items():
        found, state = kernel(name), pending.get(identity)
        if state is None:
            found["uncounted"] += 1  # A missing counter record cannot establish a zero value.
            continue
        absent = [counter for counter, value in zip(planned, state[1]) if value is None]
        if absent and not state[0]:
            defect(name, "incomplete_counter_set", (
                f"queue {identity[0]}, dispatch {identity[1]}: {len(planned) - len(absent)} of {len(planned)} "
                f"counters recorded (not {', '.join(absent[:4])})"))
        if absent or state[0]:
            found["malformed"] += 1
            continue
        found["counted"] += 1
        for counter, value in zip(planned, state[1]):
            found["counters"][counter] = found["counters"].get(counter, 0.0) + value
    return {
        "pid": int(pid), "region": {"name": region_name, "start_ns": start, "end_ns": end},
        "device": device,
        "gpu": {"model": gpu.model, "arch": gpu.arch},
        "peaks": {"reference": asdict(reference) if reference is not None else None,
                  "by_dtype": {dtype: asdict(peaks) for dtype, peaks in by_dtype.items()}},
        "counters": list(planned),
        "native": {**native, "kernel_names": len(names)},
        "counter_records": {**records, "dispatches_with_rows": len(pending),
                            "dispatches_accepted": sum(found["counted"] for found in kernels.values())},
        "terminal_pause_native": {**terminal_pause_native(controls, pid, start, end), **markers.not_read_whole()},
        "file_pid_to_cached_ancestor_pid": overrides,
        "kernels": kernels,
    }
