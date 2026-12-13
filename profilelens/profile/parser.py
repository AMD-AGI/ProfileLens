# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Parse rocprofv3 CSV output files."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import re
import statistics
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from profilelens.profile.kernel_names import canonical_kernel_name


@dataclass
class KernelDispatch:
    kernel_name: str
    start_ns: int = 0
    end_ns: int = 0
    duration_ns: int = 0
    counters: dict[str, float] = field(default_factory=dict)
    process_id: str = ""
    agent_id: str = ""

    kernel_id: str = ""
    grid_size: str = ""
    workgroup_size: str = ""
    vgpr_count: str = ""

    dispatch_id: str = ""

    queue_id: str = ""


@dataclass
class RankAggregate:
    rank_key: str
    agent_id: str
    dispatch_count: int = 0
    total_duration_ns: int = 0
    avg_duration_ns: float = 0.0
    avg_counters: dict[str, float] = field(default_factory=dict)
    total_counters: dict[str, float] = field(default_factory=dict)
    grbm_dispatches: tuple[tuple[float, int], ...] = ()

    dispatches: tuple[tuple[dict[str, float], int], ...] = ()


@dataclass
class AggregatedKernel:
    kernel_name: str
    shape_sig: str = ""
    dispatch_count: int = 0
    total_duration_ns: int = 0
    avg_duration_ns: float = 0.0
    avg_counters: dict[str, float] = field(default_factory=dict)
    total_counters: dict[str, float] = field(default_factory=dict)
    grbm_dispatches: tuple[tuple[float, int], ...] = ()

    dispatches: tuple[tuple[dict[str, float], int], ...] = ()
    n_ranks: int = 1
    per_rank: tuple[RankAggregate, ...] = ()
    variant_sig: str = ""
    variant_label: str = ""


@dataclass(frozen=True)
class GraphShapeMarker:
    """Capture-time operand shape re-emitted for one exact graph kernel symbol."""

    process_id: str
    kernel_key: str
    shape_sig: str
    start_ns: int
    end_ns: int


class ShapeMarker(tuple):
    """Direct-launch ``(stem, sig, start, end)`` marker with process ownership."""

    process_id: str

    def __new__(
        cls,
        stem: str,
        shape_sig: str,
        start_ns: int,
        end_ns: int,
        process_id: str = "",
    ) -> "ShapeMarker":
        marker = super().__new__(cls, (stem, shape_sig, start_ns, end_ns))
        marker.process_id = str(process_id or "")
        return marker

    def __reduce__(self):
        return (type(self), (*self, self.process_id))


class RegionMarker(tuple):
    """Profiler-region tuple with process ownership."""

    process_id: str

    def __new__(
        cls,
        name: str,
        start_ns: int,
        end_ns: int,
        process_id: str = "",
    ) -> "RegionMarker":
        marker = super().__new__(cls, (name, start_ns, end_ns))
        marker.process_id = str(process_id or "")
        return marker

    def __reduce__(self):
        return (type(self), (*self, self.process_id))


def _kernel_symbol_key(name: str) -> str:
    """Match the worker shim's stable key for a profiler kernel symbol."""
    name = canonical_kernel_name(name)
    if not name:
        return ""
    return hashlib.sha1(
        name.encode("utf-8", errors="replace"), usedforsecurity=False
    ).hexdigest()[:20]


def _find_all_csvs(output_dir: str, pattern: str) -> list[Path]:
    d = Path(output_dir)
    return sorted(d.rglob(pattern))


def _safe_int(val: str) -> int:
    try:
        # Nanosecond timestamps can exceed floating-point precision.
        return int(val)
    except (ValueError, TypeError):
        try:
            return int(float(val))
        except (ValueError, TypeError, OverflowError):
            return 0


def _timestamp_pair(
    row: dict, *, strict: bool, source: str | Path, line: int,
) -> tuple[int, int]:
    """Read nanoseconds as integers. Strict mode accepts decimal integer text only."""
    values = []
    for aliases in (("Start_Timestamp", "BeginNs"), ("End_Timestamp", "EndNs")):
        field = next((name for name in aliases if name in row), aliases[0])
        raw = row.get(field)
        if strict:
            text = str(raw).strip() if raw is not None else ""
            if not re.fullmatch(r"\+?[0-9]+", text):
                raise ValueError(
                    f"{source}: row {line}, field {field}: expected a nonnegative "
                    f"integer timestamp in nanoseconds, got {raw!r}"
                )
            value = int(text)
        else:
            value = _safe_int(raw)
        values.append(value)
    if strict and values[1] <= values[0]:
        raise ValueError(
            f"{source}: row {line}, field End_Timestamp: end must be greater than "
            f"start ({values[0]}, {values[1]})"
        )
    return values[0], values[1]


def _csv_pid(row: dict, stem_pid: str, overrides: dict[str, str] | None = None) -> str:
    pid = str(row.get("Process_Id") or row.get("Process_ID") or row.get("process-id") or stem_pid)
    return stem_pid if overrides and overrides.get(stem_pid) == pid else pid


def _of_other_process(stem_pid: str, only_pids) -> bool:
    """Check whether the per-process CSV belongs to an excluded worker."""
    return bool(only_pids) and bool(stem_pid) and stem_pid not in only_pids


def dispatch_rows(reader: csv.DictReader, source: str | Path, *, strict: bool, required=(), rejected=None):
    """Stream native or counter rows. Only a compact counter report may skip a damaged row."""
    try:
        missing = [key for key in required if key not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(f"{source}: no column {', '.join(missing)}")
        for row in reader:
            try:
                if strict and None in row.values():
                    raise ValueError(f"{source}: row {reader.line_num} is cut off")
                start, end = _timestamp_pair(row, strict=strict, source=source, line=reader.line_num)
            except ValueError as error:
                if rejected is None:
                    raise
                rejected(error)
                continue
            yield row, start, end, reader.line_num
    except csv.Error as error:
        raise ValueError(f"{source}: line {reader.line_num} cannot be read ({error})") from error


def parse_kernel_trace(
    output_dir: str, *, process_id_overrides: dict[str, str] | None = None,
    strict: bool = False, only_pids: "set[str] | None" = None,
) -> list[KernelDispatch]:
    """Read kernel timings, optionally restricting the scan to the requested workers' CSVs."""
    csv_paths = _find_all_csvs(output_dir, "*kernel_trace*.csv")
    if not csv_paths:
        return []

    dispatches = []
    for csv_path in csv_paths:
        stem_pid = os.path.basename(csv_path).split("_", 1)[0]
        if not stem_pid.isdigit():
            stem_pid = ""
        if _of_other_process(stem_pid, only_pids):
            continue
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row, start, end, _ in dispatch_rows(reader, csv_path, strict=strict):
                name = row.get("Kernel_Name", row.get("Name", ""))
                if not name:
                    continue
                dur = end - start if end > start else _safe_int(row.get("DurationNs", "0"))
                dispatches.append(KernelDispatch(
                    kernel_name=name, start_ns=start, end_ns=end, duration_ns=dur,
                    process_id=_csv_pid(row, stem_pid, process_id_overrides),
                    agent_id=(row.get("Agent_Id") or row.get("Agent_ID") or ""),
                    kernel_id=(row.get("Kernel_Id") or row.get("Kernel_ID") or ""),
                    dispatch_id=(row.get("Dispatch_Id")
                                 or row.get("Dispatch_ID") or "").strip(),
                    queue_id=(row.get("Queue_Id")
                              or row.get("Queue_ID") or "").strip(),
                ))
    return dispatches


def parse_counter_collection(
    output_dir: str, *, process_id_overrides: dict[str, str] | None = None,
    strict: bool = False, only_pids: "set[str] | None" = None,
) -> list[KernelDispatch]:
    """Read per-dispatch hardware counters from the selected workers' CSVs."""
    csv_paths = _find_all_csvs(output_dir, "*counter_collection*.csv")
    if not csv_paths:
        csv_paths = _find_all_csvs(output_dir, "*pmc*.csv")
    if not csv_paths:
        return []

    all_dispatches: list[KernelDispatch] = []
    seen_keys: set[tuple[str, str, str, str, str, int]] = set()
    dispatch_identities: set[tuple[str, str, str, str]] = set()

    for csv_path in csv_paths:
        stem_pid = Path(csv_path).name.split("_", 1)[0]
        if not stem_pid.isdigit():
            stem_pid = ""
        if _of_other_process(stem_pid, only_pids):
            continue
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            is_long_format = "Counter_Name" in headers and "Counter_Value" in headers

            if is_long_format:
                dispatches = _parse_counter_long(reader, strict=strict, source=csv_path)
            else:
                dispatches = _parse_counter_wide(reader, strict=strict, source=csv_path)

            for d in dispatches:
                if not d.process_id or (
                    process_id_overrides and process_id_overrides.get(stem_pid) == d.process_id
                ):
                    d.process_id = stem_pid
                identity = (d.process_id, d.agent_id, d.queue_id, d.dispatch_id)
                if strict and d.dispatch_id:
                    if identity in dispatch_identities:
                        raise ValueError(
                            f"duplicate or conflicting PMC dispatch identity: {identity}"
                        )
                    dispatch_identities.add(identity)
                key = (
                    d.process_id,
                    d.agent_id,
                    d.queue_id,
                    d.kernel_name,
                    d.dispatch_id,
                    d.start_ns,
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_dispatches.append(d)
                elif strict:
                    raise ValueError(f"duplicate PMC dispatch across files: {key}")

    return all_dispatches


def _counter_value(value: str, *, strict: bool = False) -> float | None:
    try:
        number = float(value)
    except (ValueError, TypeError):
        if strict:
            raise ValueError(f"invalid hardware counter value: {value!r}") from None
        return None
    if strict and not math.isfinite(number):
        raise ValueError(f"nonfinite hardware counter value: {value!r}")
    return number


def _parse_counter_long(
    reader: csv.DictReader, *, strict: bool = False, source: str | Path = "<counter CSV>",
) -> list[KernelDispatch]:
    """Read one CSV row per dispatch and counter."""
    dispatch_map: dict[tuple[str, str, str, str, str, int, int], KernelDispatch] = {}

    for row, start, end, _ in dispatch_rows(reader, source, strict=strict):
        name = row.get("Kernel_Name", row.get("Name", ""))
        if not name:
            continue
        pid = (row.get("Process_Id") or row.get("Process_ID")
               or row.get("process-id") or "")
        dispatch_id = (
            row.get("Dispatch_Id") or row.get("Dispatch_ID") or ""
        ).strip()
        correlation_id = (row.get("Correlation_Id") or row.get("Correlation_ID") or "").strip()
        agent_id = (row.get("Agent_Id") or row.get("Agent_ID") or "").strip()
        queue_id = (row.get("Queue_Id") or row.get("Queue_ID") or "").strip()
        key = (
            pid,
            agent_id,
            queue_id,
            name,
            dispatch_id or correlation_id,
            0 if dispatch_id else start,
            0 if dispatch_id else end,
        )

        if key not in dispatch_map:
            dur = end - start if end > start else 0
            dispatch_map[key] = KernelDispatch(
                kernel_name=name, start_ns=start, end_ns=end,
                duration_ns=dur, counters={},
                process_id=pid, agent_id=agent_id,
                kernel_id=row.get("Kernel_Id", ""),
                grid_size=row.get("Grid_Size", ""),
                workgroup_size=row.get("Workgroup_Size", ""),
                vgpr_count=row.get("VGPR_Count", ""),
                dispatch_id=dispatch_id,
                queue_id=queue_id,
            )

        dispatch = dispatch_map[key]
        if strict and row.get("Kernel_Id", "") != dispatch.kernel_id:
            raise ValueError(f"conflicting kernel IDs in PMC dispatch: {key}")
        if strict and (dispatch.start_ns != start or dispatch.end_ns != end):
            raise ValueError(f"conflicting timestamps in PMC dispatch: {key}")
        counter_name = row.get("Counter_Name", "")
        if strict and counter_name in dispatch.counters:
            raise ValueError(f"duplicate hardware counter {counter_name!r} in PMC dispatch: {key}")
        counter_value = _counter_value(row.get("Counter_Value", ""), strict=strict)
        if counter_name:
            if counter_value is not None:
                dispatch.counters[counter_name] = counter_value

    return list(dispatch_map.values())


def _parse_counter_wide(
    reader: csv.DictReader, *, strict: bool = False, source: str | Path = "<counter CSV>",
) -> list[KernelDispatch]:
    """Read one CSV row per dispatch with a column for each counter."""
    _skip_cols = {
        "Kernel_Name", "Name", "gpu-id", "queue-id", "process-id",
        "Dispatch_ID", "Dispatch_Id", "Correlation_Id", "Correlation_ID", "Agent_Id", "Agent_ID",
        "Queue_Id", "Queue_ID", "Process_Id", "Process_ID", "Thread_Id",
        "Grid_Size", "Kernel_Id",
        "Workgroup_Size", "LDS_Block_Size", "Scratch_Size",
        "VGPR_Count", "Accum_VGPR_Count", "SGPR_Count",
        "Start_Timestamp", "End_Timestamp", "BeginNs", "EndNs", "DurationNs",
    }
    dispatches = []
    for row, start, end, _ in dispatch_rows(reader, source, strict=strict):
        name = row.get("Kernel_Name", row.get("Name", ""))
        if not name:
            continue
        counters: dict[str, float] = {}
        for k, v in row.items():
            if k in _skip_cols:
                continue
            fv = _counter_value(v, strict=strict)
            if fv is not None:
                counters[k] = fv

        dur = end - start if end > start else 0

        dispatches.append(KernelDispatch(
            kernel_name=name, start_ns=start, end_ns=end,
            duration_ns=dur, counters=counters,
            process_id=(row.get("Process_Id") or row.get("Process_ID")
                        or row.get("process-id") or ""),
            agent_id=(row.get("Agent_Id") or row.get("Agent_ID") or ""),
            kernel_id=row.get("Kernel_Id", ""),
            grid_size=row.get("Grid_Size", ""),
            workgroup_size=row.get("Workgroup_Size", ""),
            vgpr_count=row.get("VGPR_Count", ""),
            dispatch_id=(row.get("Dispatch_Id")
                         or row.get("Dispatch_ID") or "").strip(),
            queue_id=(row.get("Queue_Id")
                      or row.get("Queue_ID") or "").strip(),
        ))
    return dispatches


_MFMA_COUNTER_MARK = "MFMA_MOPS"

_MFMA_PRESENCE_MIN = 0.75  # Minimum fraction of dispatches with nonzero MFMA counts.


def _is_leaked_mfma(key: str, vals: list[float]) -> bool:
    if _MFMA_COUNTER_MARK not in key or not vals:
        return False
    nonzero_ratio = sum(1 for v in vals if v > 0) / len(vals)
    return nonzero_ratio < _MFMA_PRESENCE_MIN


def _aggregate_one_rank(
    rank_key: str,
    agent_id: str,
    durations: list[int],
    counter_list: list[dict[str, float]],
    grbm_pairs: list[tuple[float, int]],
    dispatch_pairs: list[tuple[dict[str, float], int]] | None = None,
    additive: bool = False,
) -> RankAggregate:
    """Use medians by default and arithmetic means for additive window counters."""
    total_dur = sum(durations) if durations else 0
    avg_dur = total_dur / len(durations) if durations else 0.0

    all_keys: set[str] = set()
    for cd in counter_list:
        all_keys.update(cd.keys())

    total_ctrs: dict[str, float] = {}
    avg_ctrs: dict[str, float] = {}
    for k in all_keys:
        if not additive:
            vals = [cd.get(k, 0.0) for cd in counter_list]
            total_ctrs[k] = sum(vals)
            if _is_leaked_mfma(k, vals):
                avg_ctrs[k] = 0.0
            else:
                avg_ctrs[k] = statistics.median(vals) if vals else 0.0
            continue
        vals = [cd[k] for cd in counter_list if k in cd]
        if len(vals) != len(counter_list):
            raise ValueError(f"incomplete hardware counter {k!r} for rank {rank_key}")
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"nonfinite hardware counter {k!r} for rank {rank_key}")
        total_ctrs[k] = sum(vals)
        avg_ctrs[k] = total_ctrs[k] / len(vals) if vals else 0.0

    n = max(len(durations), len(counter_list), 1)
    return RankAggregate(
        rank_key=rank_key,
        agent_id=agent_id,
        dispatch_count=n,
        total_duration_ns=total_dur,
        avg_duration_ns=avg_dur,
        avg_counters=avg_ctrs,
        total_counters=total_ctrs,
        grbm_dispatches=tuple(grbm_pairs),
        dispatches=tuple(dispatch_pairs or ()),
    )


def _combine_ranks(
    name: str, ranks: list[RankAggregate], shape_sig: str = "",
    variant_sig: str = "",
) -> AggregatedKernel:
    """Average rank-level measurements with equal weight per rank."""

    def mean(xs):
        return (sum(xs) / len(xs)) if xs else 0.0

    src = [r for r in ranks if r.avg_counters] or list(ranks)
    nr = len(src)

    dispatch_count = round(mean([r.dispatch_count for r in src]))
    total_duration_ns = int(mean([r.total_duration_ns for r in src]))
    avg_duration_ns = mean([r.avg_duration_ns for r in src])

    avg_keys: set[str] = set()
    tot_keys: set[str] = set()
    for r in src:
        avg_keys.update(r.avg_counters.keys())
        tot_keys.update(r.total_counters.keys())
    avg_counters = {k: mean([r.avg_counters.get(k, 0.0) for r in src]) for k in avg_keys}
    total_counters = {k: mean([r.total_counters.get(k, 0.0) for r in src]) for k in tot_keys}

    grbm: list[tuple[float, int]] = []
    for r in src:
        grbm.extend(r.grbm_dispatches)

    disp: list[tuple[dict[str, float], int]] = []
    for r in src:
        disp.extend(r.dispatches)

    return AggregatedKernel(
        kernel_name=name,
        shape_sig=shape_sig,
        dispatch_count=dispatch_count,
        total_duration_ns=total_duration_ns,
        avg_duration_ns=avg_duration_ns,
        avg_counters=avg_counters,
        total_counters=total_counters,
        grbm_dispatches=tuple(grbm),
        dispatches=tuple(disp),
        n_ranks=nr,
        per_rank=tuple(src),
        variant_sig=variant_sig,
    )


_VARIANT_FIELDS: tuple[tuple[str, str], ...] = (
    ("grid", "grid_size"),
    ("wg", "workgroup_size"),
    ("vgpr", "vgpr_count"),
)


def _variant_sig(d: KernelDispatch) -> str:
    parts = [getattr(d, attr) for _short, attr in _VARIANT_FIELDS]
    return "/".join(parts) if any(parts) else ""


def _variant_label_for_group(variant_sigs: list[str]) -> dict[str, str]:
    uniq = list(dict.fromkeys(variant_sigs))
    split = {s: s.split("/") for s in uniq}
    n = len(_VARIANT_FIELDS)
    differing = [
        i for i in range(n)
        if len({split[s][i] if i < len(split[s]) else "" for s in uniq}) > 1
    ]
    labels: dict[str, str] = {}
    for s in uniq:
        parts = split[s]
        tags = [
            f"{_VARIANT_FIELDS[i][0]}={parts[i]}"
            for i in differing
            if i < len(parts) and parts[i]
        ]
        labels[s] = " ".join(tags) if tags else s
    return labels


def aggregate_by_kernel(
    trace_dispatches: list[KernelDispatch],
    counter_dispatches: list[KernelDispatch],
    shape_of: "callable | None" = None,
    additive: bool = False,
) -> list[AggregatedKernel]:
    """Group by kernel, shape, variant and rank before combining ranks."""
    _sig = (lambda d: (shape_of(d) or "")) if shape_of else (lambda d: "")

    _variant_split = not trace_dispatches
    _variant = _variant_sig if _variant_split else (lambda d: "")

    # Include the device in the rank key when a process uses multiple GPUs.
    agents_by_pid: dict[str, set[str]] = defaultdict(set)
    if additive:
        for dispatch in [*trace_dispatches, *counter_dispatches]:
            agents_by_pid[dispatch.process_id].add(dispatch.agent_id)

    def owner(dispatch: KernelDispatch) -> str:
        pid = dispatch.process_id
        if len(agents_by_pid[pid]) > 1:
            return f"{pid}@{dispatch.agent_id}"
        return pid

    timing: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    counters_by: dict[tuple[str, str, str, str], list[dict[str, float]]] = defaultdict(list)
    grbm_by: dict[tuple[str, str, str, str], list[tuple[float, int]]] = defaultdict(list)
    disp_by: dict[tuple[str, str, str, str], list[tuple[dict[str, float], int]]] = defaultdict(list)
    agent_of: dict[tuple[str, str, str, str], str] = {}

    for d in trace_dispatches:
        if d.duration_ns > 0:
            key = (d.kernel_name, _sig(d), _variant(d), owner(d))
            timing[key].append(d.duration_ns)
            agent_of.setdefault(key, d.agent_id)

    trace_timed_keys = set(timing.keys())

    for d in counter_dispatches:
        key = (d.kernel_name, _sig(d), _variant(d), owner(d))
        counters_by[key].append(d.counters)
        agent_of.setdefault(key, d.agent_id)
        if d.duration_ns > 0 and key not in trace_timed_keys:
            timing[key].append(d.duration_ns)
        if d.duration_ns > 0:
            disp_by[key].append((d.counters, int(d.duration_ns)))
        grbm = d.counters.get("GRBM_COUNT")
        if grbm is not None and grbm > 0 and d.duration_ns > 0:
            grbm_by[key].append((float(grbm), int(d.duration_ns)))

    all_keys = set(timing.keys()) | set(counters_by.keys())

    per_kernel_ranks: dict[tuple[str, str, str], list[RankAggregate]] = defaultdict(list)
    for (name, sig, variant, rank_key) in all_keys:
        ra = _aggregate_one_rank(
            rank_key=rank_key,
            agent_id=agent_of.get((name, sig, variant, rank_key), ""),
            durations=timing.get((name, sig, variant, rank_key), []),
            counter_list=counters_by.get((name, sig, variant, rank_key), []),
            grbm_pairs=grbm_by.get((name, sig, variant, rank_key), []),
            dispatch_pairs=disp_by.get((name, sig, variant, rank_key), []),
            additive=additive,
        )
        per_kernel_ranks[(name, sig, variant)].append(ra)

    results: list[AggregatedKernel] = []
    for (name, sig, variant), ranks in per_kernel_ranks.items():
        ranks.sort(key=lambda r: r.agent_id or r.rank_key)
        results.append(_combine_ranks(name, ranks, shape_sig=sig, variant_sig=variant))

    by_ns: dict[tuple[str, str], list[AggregatedKernel]] = defaultdict(list)
    for k in results:
        by_ns[(k.kernel_name, k.shape_sig)].append(k)
    for group in by_ns.values():
        variants = [k.variant_sig for k in group if k.variant_sig]
        if len(variants) > 1:
            labels = _variant_label_for_group(variants)
            for k in group:
                k.variant_label = labels.get(k.variant_sig, "")

    results.sort(key=lambda k: k.total_duration_ns, reverse=True)
    return results


def parse_shape_ranges(
    output_dir: str, *, process_id_overrides: dict[str, str] | None = None,
) -> list[ShapeMarker]:
    ranges: list[ShapeMarker] = []
    for f in _find_all_csvs(output_dir, "*marker_api_trace.csv"):
        stem_pid = f.name.split("_", 1)[0]
        if not stem_pid.isdigit():
            stem_pid = ""
        try:
            with open(f, newline="") as fh:
                for row in csv.DictReader(fh):
                    name = (row.get("Function") or "").strip()
                    if not name.startswith("pl_shape_"):
                        continue
                    body = name[len("pl_shape_"):]
                    # Kernel names may contain "__". Split at the final separator.
                    stem, sep, sig = body.rpartition("__")
                    if not sep:
                        stem, sig = "", body
                    try:
                        s = int(row["Start_Timestamp"])
                        e = int(row["End_Timestamp"])
                    except (KeyError, ValueError):
                        continue
                    ranges.append(ShapeMarker(
                        stem,
                        sig,
                        s,
                        e,
                        process_id=_csv_pid(row, stem_pid, process_id_overrides),
                    ))
        except OSError:
            continue
    return ranges


def parse_graph_shape_ranges(
    output_dir: str, *, process_id_overrides: dict[str, str] | None = None,
) -> list[GraphShapeMarker]:
    markers: list[GraphShapeMarker] = []
    prefix = "pl_graph_shape_"
    for path in _find_all_csvs(output_dir, "*marker_api_trace.csv"):
        stem_pid = path.name.split("_", 1)[0]
        if not stem_pid.isdigit():
            stem_pid = ""
        try:
            with open(path, newline="") as fh:
                for row in csv.DictReader(fh):
                    name = (row.get("Function") or "").strip()
                    if not name.startswith(prefix):
                        continue
                    key, sep, sig = name[len(prefix):].partition("__")
                    if not sep or not key or not sig:
                        continue
                    try:
                        start = int(row["Start_Timestamp"])
                        end = int(row["End_Timestamp"])
                    except (KeyError, ValueError):
                        continue
                    markers.append(GraphShapeMarker(
                        process_id=_csv_pid(row, stem_pid, process_id_overrides),
                        kernel_key=key,
                        shape_sig=sig,
                        start_ns=start,
                        end_ns=end,
                    ))
        except OSError:
            continue
    return markers


def _attribute_combined_shape_sigs(
    trace_dispatches: list[KernelDispatch],
    counter_dispatches: list[KernelDispatch],
    shape_markers: list[tuple[str, str, int, int]],
    graph_markers: list[GraphShapeMarker],
    region_ranges: list[tuple[str, int, int]],
    sample_iteration_ids: list[int] | tuple[int, ...] | None = None,
) -> dict[int, str]:
    """Pair markers in launch order only when counts match and queue ordering is unambiguous."""
    from profilelens.profile.dtype_detect import _flydsl_stem

    sig_of: dict[int, str] = {}
    if not shape_markers and not graph_markers:
        return sig_of

    def _in_region(t: int, process_id: str = "") -> bool:
        if not region_ranges:
            return True
        for region in region_ranges:
            _name, start, end = region[:3]
            region_pid = str(
                getattr(region, "process_id", "")
                or (region[3] if len(region) > 3 else "")
                or ""
            )
            if process_id and region_pid and process_id != region_pid:
                continue
            if start <= t <= end:
                return True
        return False

    seq: dict[tuple, list[tuple[int, str]]] = defaultdict(list)
    for marker in shape_markers or ():
        stem, sig, start, _end = marker[:4]
        process_id = str(
            getattr(marker, "process_id", "")
            or (marker[4] if len(marker) > 4 else "")
            or ""
        )
        if _in_region(start, process_id):
            seq[("L", process_id, stem)].append((start, sig))
    for marker in graph_markers or ():
        if _in_region(marker.start_ns, marker.process_id):
            seq[("G", marker.process_id, marker.kernel_key)].append(
                (marker.start_ns, marker.shape_sig)
            )
    if not seq:
        return sig_of

    direct_stems = {owner[2] for owner in seq if owner[0] == "L"}

    def _owners_of(dispatch: KernelDispatch) -> list[tuple]:
        found: list[tuple] = []
        name = dispatch.kernel_name
        stem = ""
        if name in direct_stems:
            stem = name
        else:
            normalized = _flydsl_stem(name)
            if normalized in direct_stems:
                stem = normalized or ""
        if stem:
            process_owner = ("L", dispatch.process_id, stem)
            global_owner = ("L", "", stem)
            if process_owner in seq:
                found.append(process_owner)
            elif global_owner in seq:
                found.append(global_owner)
        key = _kernel_symbol_key(name)
        if key:
            graph_owner = ("G", dispatch.process_id, key)
            global_graph_owner = ("G", "", key)
            if graph_owner in seq:
                found.append(graph_owner)
            elif global_graph_owner in seq:
                found.append(global_graph_owner)
        return found

    parent: dict[tuple, tuple] = {owner: owner for owner in seq}

    def _find(owner: tuple) -> tuple:
        root = owner
        while parent[root] != root:
            root = parent[root]
        while parent[owner] != root:
            parent[owner], owner = root, parent[owner]
        return root

    def _union(a: tuple, b: tuple) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for dispatches in (counter_dispatches, trace_dispatches):
        for dispatch in dispatches:
            if not _in_region(dispatch.start_ns, dispatch.process_id):
                continue
            owners = _owners_of(dispatch)
            for other in owners[1:]:
                _union(owners[0], other)

    merged: dict[tuple, list[tuple[int, str]]] = defaultdict(list)
    for owner, entries in seq.items():
        group = _find(owner)
        merged[group].extend(entries)
    for entries in merged.values():
        entries.sort(key=lambda e: e[0])

    sampled_ids = sorted({i for i in (sample_iteration_ids or ()) if i > 0})

    def _align(dispatches: list[KernelDispatch], *, sampled: bool = False) -> None:
        by_owner: dict[tuple, list[KernelDispatch]] = defaultdict(list)
        for dispatch in dispatches:
            owners = _owners_of(dispatch)
            if owners:
                by_owner[_find(owners[0])].append(dispatch)
        for group, sequence in merged.items():
            candidates = sorted(by_owner.get(group, []),
                                key=lambda dispatch: dispatch.start_ns)
            if not sequence:
                continue
            if region_ranges:
                profiled = [
                    d for d in candidates
                    if _in_region(d.start_ns, d.process_id)
                ]
            else:
                if sampled and sampled_ids:
                    profiled = candidates
                else:
                    # Without regions, skip leading unmarked warmups.
                    if len(candidates) < len(sequence):
                        continue
                    profiled = candidates[len(candidates) - len(sequence):]
            aligned_sequence = sequence
            if sampled and sampled_ids:
                kernel_ids = {d.kernel_id for d in profiled if d.kernel_id}
                if len(kernel_ids) > 1:
                    distinct_shapes = {entry[1] for entry in sequence}
                    if len(distinct_shapes) != 1:
                        continue
                    sig = next(iter(distinct_shapes))
                    for dispatch in profiled:
                        sig_of[id(dispatch)] = sig
                    continue
                aligned_sequence = [
                    sequence[i - 1] for i in sampled_ids if i <= len(sequence)
                ]
            if len(profiled) != len(aligned_sequence):
                continue
            lanes = {
                (dispatch.process_id, dispatch.agent_id, dispatch.queue_id)
                for dispatch in profiled
                if (dispatch.process_id or dispatch.agent_id or dispatch.queue_id)
            }
            distinct_shapes = {entry[1] for entry in aligned_sequence}
            if len(lanes) > 1 and len(distinct_shapes) > 1:
                continue
            for dispatch, entry in zip(profiled, aligned_sequence):
                sig_of[id(dispatch)] = entry[1]

    _align(trace_dispatches)

    sig_by_dispatch_id: dict[tuple[str, str, str, str, str], str] = {}
    ambiguous_dispatch_ids: set[tuple[str, str, str, str, str]] = set()
    sig_without_queue: dict[tuple[str, str, str], str] = {}
    ambiguous_without_queue: set[tuple[str, str, str]] = set()
    for dispatch in trace_dispatches:
        sig = sig_of.get(id(dispatch))
        dispatch_id = (dispatch.dispatch_id or "").strip()
        symbol_key = _kernel_symbol_key(dispatch.kernel_name)
        if not (sig and dispatch_id and symbol_key):
            continue
        key = (
            dispatch.process_id,
            dispatch.agent_id,
            dispatch.queue_id,
            dispatch_id,
            symbol_key,
        )
        prior = sig_by_dispatch_id.get(key)
        if prior is not None and prior != sig:
            ambiguous_dispatch_ids.add(key)
        else:
            sig_by_dispatch_id[key] = sig
        queue_agnostic_key = (dispatch.process_id, dispatch_id, symbol_key)
        prior = sig_without_queue.get(queue_agnostic_key)
        if prior is not None and prior != sig:
            ambiguous_without_queue.add(queue_agnostic_key)
        else:
            sig_without_queue[queue_agnostic_key] = sig
    for key in ambiguous_dispatch_ids:
        sig_by_dispatch_id.pop(key, None)
    for key in ambiguous_without_queue:
        sig_without_queue.pop(key, None)

    joined = set()
    for dispatch in counter_dispatches:
        dispatch_id = (dispatch.dispatch_id or "").strip()
        symbol_key = _kernel_symbol_key(dispatch.kernel_name)
        if not (dispatch_id and symbol_key):
            continue
        sig = sig_by_dispatch_id.get((
            dispatch.process_id,
            dispatch.agent_id,
            dispatch.queue_id,
            dispatch_id,
            symbol_key,
        ))
        if not sig:
            sig = sig_without_queue.get((
                dispatch.process_id,
                dispatch_id,
                symbol_key,
            ))
        if sig:
            sig_of[id(dispatch)] = sig
            joined.add(id(dispatch))

    if not trace_dispatches:
        leftover = [d for d in counter_dispatches if id(d) not in joined]
    else:
        leftover = [
            dispatch for dispatch in counter_dispatches
            if id(dispatch) not in joined and not (dispatch.dispatch_id or "").strip()
        ]
    if leftover:
        _align(leftover, sampled=bool(sampled_ids))
    return sig_of


def _profile_rows(
    output_dir, sample_iteration_ids, ranges=None, *, process_id=None, process_id_overrides=None,
):
    trace = parse_kernel_trace(output_dir, process_id_overrides=process_id_overrides)
    counters = parse_counter_collection(output_dir, process_id_overrides=process_id_overrides)
    if process_id is not None:
        trace = [d for d in trace if d.process_id == str(process_id)]
        counters = [d for d in counters if d.process_id == str(process_id)]
    markers = parse_shape_ranges(output_dir, process_id_overrides=process_id_overrides)
    graphs = parse_graph_shape_ranges(output_dir, process_id_overrides=process_id_overrides)
    if not markers and not graphs:
        return trace, counters, None
    if ranges is None:
        ranges = parse_marker_ranges(output_dir, process_id_overrides=process_id_overrides)
    signatures = _attribute_combined_shape_sigs(
        trace, counters, markers, graphs, ranges, sample_iteration_ids=sample_iteration_ids,
    )
    return trace, counters, lambda d: signatures.get(id(d), "")


def _profile_total(trace, counters, shape_of) -> list[AggregatedKernel]:
    aggs = aggregate_by_kernel(trace, counters, shape_of=shape_of)
    split_names = {a.kernel_name for a in aggs if a.shape_sig}
    return [a for a in aggs if a.shape_sig or a.kernel_name not in split_names]


def parse_and_aggregate(
    output_dir: str,
    sample_iteration_ids: list[int] | tuple[int, ...] | None = None,
) -> list[AggregatedKernel]:
    return _profile_total(*_profile_rows(output_dir, sample_iteration_ids))


def parse_profile_views(
    output_dir: str,
    sample_iteration_ids: list[int] | tuple[int, ...] | None = None,
) -> tuple[list[AggregatedKernel], dict[str, list[AggregatedKernel]]]:
    """Share dispatches and shapes between the full profile and per-region summaries."""
    ranges = parse_marker_ranges(output_dir)
    rows = _profile_rows(output_dir, sample_iteration_ids, ranges)
    return _profile_total(*rows), _profile_regions(ranges, *rows) if ranges else {}


def attribute_window_shapes(
    trace: list[KernelDispatch],
    counters: list[KernelDispatch],
    *,
    markers: list[ShapeMarker] | None = None,
    graph_markers: list[GraphShapeMarker] | None = None,
    regions: list[RegionMarker] | None = None,
) -> dict[int, str]:
    return _attribute_combined_shape_sigs(trace, counters, markers or [], graph_markers or [], regions or [])


def aggregate_window_dispatches(
    trace: list[KernelDispatch],
    counters: list[KernelDispatch],
    *,
    markers: list[ShapeMarker] | None = None,
    graph_markers: list[GraphShapeMarker] | None = None,
    regions: list[RegionMarker] | None = None,
    shape_of: "callable | None" = None,
) -> list[AggregatedKernel]:
    """Aggregate a validated window, keeping unmarked launches in their own row."""
    if shape_of is None:
        signatures = attribute_window_shapes(
            trace, counters, markers=markers, graph_markers=graph_markers, regions=regions,
        )
        shape_of = lambda dispatch: signatures.get(id(dispatch), "")  # noqa: E731
    return aggregate_by_kernel(trace, counters, shape_of=shape_of, additive=True)


def marker_rows(path: Path, stem_pid: str, *, strict: bool, rejected=None):
    """Decode ranges and control rows once. An invalid control timestamp never hides a later resume."""
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            name = (row.get("Function") or "").strip()
            if name in ("roctxProfilerResume", "roctxProfilerPause"):
                timestamps = [int(text) if re.fullmatch(r"\+?[0-9]+", text := str(row.get(key) or "").strip())
                              else None for key in ("Start_Timestamp", "End_Timestamp")]
                yield name, timestamps[0], timestamps[1], _csv_pid(row, stem_pid)
            elif name.startswith("pl_region_"):
                pid = _csv_pid(row, stem_pid)
                try:
                    if strict:
                        start, end = _timestamp_pair(row, strict=True, source=path if rejected is None else path.name,
                                                     line=reader.line_num)
                    else:
                        start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
                except (KeyError, TypeError, ValueError) as error:
                    if strict and rejected is None:
                        raise
                    if rejected is not None:
                        rejected(pid, error)
                    continue
                yield name, start, end, pid


def parse_marker_ranges(
    output_dir: str, *, process_id_overrides: dict[str, str] | None = None,
    strict: bool = False,
) -> list[RegionMarker]:
    ranges = []
    for path in _find_all_csvs(output_dir, "*marker_api_trace.csv"):
        stem = path.name.split("_", 1)[0]
        pid = stem if stem.isdigit() else ""
        try:
            for name, start, end, stated in marker_rows(path, pid, strict=strict):
                if name.startswith("pl_region_"):
                    owner = _csv_pid({"Process_Id": stated}, pid, process_id_overrides)
                    ranges.append(RegionMarker(name, start, end, process_id=owner))
        except OSError:
            if strict:
                raise
    return ranges


def parse_and_aggregate_regions(
    output_dir: str,
    sample_iteration_ids: list[int] | tuple[int, ...] | None = None,
    *,
    process_id: str | None = None,
    process_id_overrides: dict[str, str] | None = None,
) -> dict[str, list[AggregatedKernel]]:
    """Aggregate each named profiling region separately."""
    ranges = parse_marker_ranges(output_dir, process_id_overrides=process_id_overrides)
    if process_id is not None:
        ranges = [r for r in ranges if r.process_id == str(process_id)]
    if not ranges:
        return {}
    rows = _profile_rows(output_dir, sample_iteration_ids, ranges, process_id=process_id,
                         process_id_overrides=process_id_overrides)
    return _profile_regions(ranges, *rows)


def _profile_regions(ranges, trace, counters, shape_of) -> dict[str, list[AggregatedKernel]]:
    def _region_of(start_ns: int, process_id: str = "") -> "str | None":
        for region in ranges:
            name, s, e = region
            region_pid = getattr(region, "process_id", "")
            if process_id and region_pid and process_id != region_pid:
                continue
            if s <= start_ns <= e:
                return name
        return None

    td_by: dict[str, list[KernelDispatch]] = defaultdict(list)
    cd_by: dict[str, list[KernelDispatch]] = defaultdict(list)
    for d in trace:
        r = _region_of(d.start_ns, d.process_id)
        if r is not None:
            td_by[r].append(d)
    for d in counters:
        r = _region_of(d.start_ns, d.process_id)
        if r is not None:
            cd_by[r].append(d)

    return {name: _profile_total(td_by[name], cd_by[name], shape_of)
            for name in sorted(set(td_by) | set(cd_by))}


@dataclass
class _StandaloneRegion:
    name: str
    start: int
    end: int
    native: list[KernelDispatch] = field(default_factory=list)
    markers: list[ShapeMarker] = field(default_factory=list)
    graphs: list[GraphShapeMarker] = field(default_factory=list)


def _standalone_ranges(output_dir: str) -> tuple[dict[str, list[_StandaloneRegion]], dict[str, str]]:
    """Index completed ROCTx ranges separately for each worker and scheduled cycle."""
    from profilelens.profile.capture import _audit_payloads, _fork_pid_overrides

    root = Path(output_dir)
    ranges = parse_marker_ranges(output_dir, strict=True)
    if not ranges:
        raise ValueError("no completed pl_region_* ranges in the ROCTx marker trace")

    # Only map a cached parent PID when both the audit and CSVs identify the same ancestor.
    audited = set()
    for audit in _audit_payloads(root / ".profilelens_audit"):
        pid = str(audit.get("pid"))
        for region in audit.get("roi_regions") or ():
            # A forked child may inherit its parent's in-memory audit.
            if not region.get("opened") or str(region.get("pid", pid)) != pid:
                continue
            if region.get("closed_unix_ns") is None or region.get("closed_on_opening_thread") is False:
                raise ValueError(f"unclosed profiler region in worker {pid}")
            audited.add((pid, region.get("name")))
    overrides = {}
    for pid in {pid for pid, _ in audited} - {region.process_id for region in ranges}:
        if pid.isdecimal() and any(root.rglob(f"{pid}_marker_api_trace.csv")):
            overrides.update(_fork_pid_overrides(root, pid, None))
    if overrides:
        ranges = parse_marker_ranges(output_dir, strict=True, process_id_overrides=overrides)

    workers = defaultdict(list)
    seen = set()
    for marker in sorted(ranges, key=lambda item: item[1]):
        pid, name = marker.process_id, marker[0]
        if not pid.isdecimal() or int(pid) <= 0:
            raise ValueError(f"{name} has no worker PID")
        if not re.fullmatch(r"pl_region_[0-9]+", name):
            raise ValueError(f"invalid standalone region name {name!r}")
        if (pid, name) in seen:
            raise ValueError(f"duplicate region {name} for worker {pid}")
        if workers[pid] and marker[1] < workers[pid][-1].end:
            raise ValueError(f"overlapping regions for worker {pid}")
        seen.add((pid, name))
        workers[pid].append(_StandaloneRegion(*marker))
    missing = audited - seen
    if missing:
        raise ValueError(f"no completed ROCTx marker for audited region {next(iter(missing))}")
    return workers, overrides


def parse_standalone_regions(
    output_dir: str, *, kernel_names: tuple[str, ...], counters: tuple[str, ...],
    sample_iteration_ids: tuple[int, ...] | None = None,
) -> tuple[list[AggregatedKernel], dict[str, list[AggregatedKernel]]]:
    """Bind counters to native dispatches by worker and cycle, respecting any requested sampling."""
    from profilelens.profile.capture import _dispatch_identity, _unique_dispatches
    from profilelens.profile.kernel_names import boundary_kernel_name

    workers, overrides = _standalone_ranges(output_dir)
    options = {"process_id_overrides": overrides, "only_pids": set(workers), "strict": True}
    required = set(counters)
    names = {name: boundary_kernel_name(name) for name in kernel_names}
    wanted = set(names.values())

    def owner(pid: str, start: int, end: int, *, dispatch: bool = False) -> _StandaloneRegion | None:
        if end < start:
            return None
        regions = workers.get(pid, ())
        pos = bisect_right(regions, start, key=lambda region: region.start)
        if pos and start < regions[pos - 1].end:
            if end <= regions[pos - 1].end:
                return regions[pos - 1]
        elif pos == len(regions) or end <= regions[pos].start:
            return None
        if dispatch:
            raise ValueError(f"dispatch crosses a closed ROCTx boundary in worker {pid}")
        return None

    def selected(row: KernelDispatch) -> _StandaloneRegion | None:
        if row.kernel_name not in names:
            names[row.kernel_name] = boundary_kernel_name(row.kernel_name)
        row.kernel_name = names[row.kernel_name]
        if row.kernel_name in wanted:
            return owner(row.process_id, row.start_ns, row.end_ns, dispatch=True)
        return None

    native = []
    for row in parse_kernel_trace(output_dir, **options):
        region = selected(row)
        if region is not None:
            region.native.append(row)
            native.append(row)
    if not native:
        raise ValueError("no selected native GPU dispatch inside a completed ROCTx region")
    by_id = _unique_dispatches(native, "native")
    for row in parse_counter_collection(output_dir, **options):
        if selected(row) is None:
            continue
        key = _dispatch_identity(row)
        traced = by_id.get(key)
        if (traced is None or row.kernel_name != traced.kernel_name
                or (row.start_ns, row.end_ns) != (traced.start_ns, traced.end_ns)
                or (row.kernel_id and traced.kernel_id and row.kernel_id != traced.kernel_id)):
            raise ValueError(f"PMC dispatch does not match the native kernel and timestamps: {key}")
        missing = required - row.counters.keys()
        if missing:
            raise ValueError(f"dispatch {key} lacks requested counters: {', '.join(sorted(missing))}")
        if row.counters.get("GRBM_COUNT", 1) <= 0 or any(value < 0 for value in row.counters.values()):
            raise ValueError(f"invalid counter vector for dispatch {key}")
        traced.counters = row.counters
    if not sample_iteration_ids:
        for key, row in by_id.items():
            if not row.counters:
                raise ValueError(f"missing counters for selected dispatch {key} ({row.kernel_name})")
    del by_id

    # Markers lack dispatch IDs, so align them within one worker and cycle.
    for marker in parse_shape_ranges(output_dir, process_id_overrides=overrides):
        region = owner(marker.process_id, marker[2], marker[3])
        if region is not None:
            region.markers.append(marker)
    for graph in parse_graph_shape_ranges(output_dir, process_id_overrides=overrides):
        region = owner(graph.process_id, graph.start_ns, graph.end_ns)
        if region is not None:
            region.graphs.append(graph)
    shapes = {}
    cycles = defaultdict(list)
    for pid, regions in workers.items():
        for region in regions:
            if region.native:
                bounds = RegionMarker(region.name, region.start, region.end, pid)
                shapes.update(attribute_window_shapes(region.native, [], markers=region.markers,
                                                       graph_markers=region.graphs, regions=[bounds]))
                cycles[region.name].extend(region.native)

    def aggregate(rows: list[KernelDispatch]) -> list[AggregatedKernel]:
        return aggregate_by_kernel(rows, [row for row in rows if row.counters],
                                   shape_of=lambda row: shapes.get(id(row), ""))

    overall = aggregate(native)
    if len(cycles) == 1:
        return overall, {next(iter(cycles)): overall}
    return overall, {name: aggregate(rows) for name, rows in sorted(cycles.items())}
