# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Rank kernels by original Perfetto timings and attach available operand metadata."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, NamedTuple

from profilelens.profile._worker_shim._pl_types import is_tensor_dtype, trace_dtype
from profilelens.profile.trace_observer import sha256_of
from profilelens.trace.processor import TraceLoadError, open_profile_trace
from profilelens.trace.queries import AGGREGATE_KERNEL_TIME, pool_symbols

_SLICE_CATEGORIES = ("kernel", "cuda_runtime", "hip_runtime", "cpu_op")
_ARG_KEYS = ("args.External id", "args.correlation", "args.Input Dims",
             "args.Input type")
_INDEX = re.compile(r"\[(\d+)\]")
_GRAPH_LAUNCH_CALLS = ("hipGraphLaunch", "cudaGraphLaunch")


def _nested(entries: dict[tuple[int, ...], Any]) -> list:
    """Rebuild nested arrays from Perfetto indices while preserving empty positions."""
    out: list = []
    for path in sorted(entries):
        level = out
        for depth, index in enumerate(path):
            while len(level) <= index:
                level.append([])
            if depth == len(path) - 1:
                level[index] = entries[path]
            else:
                level = level[index]
    return out


class KernelRow(NamedTuple):
    name: str
    gpu_us: float
    dispatches: int


@dataclass
class TraceEvents:
    events: list[dict]
    kernels: tuple[KernelRow, ...]
    path: str
    sha256: str
    slices: dict
    analyzer: dict


def _integer(value: Any) -> int | None:
    return None if value is None or value != value else int(value)


def load_events(path: Path) -> TraceEvents:
    """Read kernel totals, slices, arguments and import errors from a single Perfetto export."""
    path = Path(path)
    if not path.is_file():
        raise TraceLoadError(f"{path.name}: no such file")
    with open_profile_trace(path) as (lens, source):
        totals, error = lens.query(AGGREGATE_KERNEL_TIME.sql, AGGREGATE_KERNEL_TIME.label)
        if error:
            raise TraceLoadError(f"{path.name}: {error}")
        kernels = tuple(KernelRow(row["name"], round(row["total_ms"] * 1000, 3), int(row["count"]))
                        for row in totals.rows if row.get("name"))
        categories = ", ".join(f"'{name}'" for name in _SLICE_CATEGORIES)
        slices, error = lens.query(
            "SELECT s.id AS id, s.ts AS ts, s.dur AS dur, s.name AS name, s.cat AS cat, "
            "s.arg_set_id AS arg_set_id, t.tid AS tid, p.pid AS pid "
            "FROM slice s LEFT JOIN thread_track tt ON s.track_id = tt.id LEFT JOIN thread t ON tt.utid = t.utid "
            "LEFT JOIN process p ON t.upid = p.upid "
            f"WHERE s.cat IN ({categories}) ORDER BY s.ts, s.id", "scope slices")
        if error:
            raise TraceLoadError(f"{path.name}: {error}")
        keys = ", ".join(f"'{name}'" for name in _ARG_KEYS)
        arguments, error = lens.query(
            "SELECT a.arg_set_id AS arg_set_id, a.flat_key AS flat_key, a.key AS key, a.int_value AS int_value, "
            "a.string_value AS string_value FROM args a "
            f"WHERE (a.flat_key IN ({keys}) OR "
            "(a.flat_key = 'args.Concrete Inputs' AND a.string_value = '')) AND a.arg_set_id IN "
            f"(SELECT arg_set_id FROM slice WHERE cat IN ({categories}))", "scope slice arguments")
        if error:
            raise TraceLoadError(f"{path.name}: {error}")
        problems, error = lens.query(
            "SELECT name, SUM(value) AS value FROM stats WHERE severity = 'error' AND value > 0 GROUP BY name",
            "import errors")
        import_errors = {} if error else {str(row["name"]): int(row["value"]) for row in problems.rows}
    by_set: dict[int, dict] = {}
    for row in arguments.rows:
        key = _integer(row["arg_set_id"])
        if key is None:
            continue
        entry = by_set.setdefault(key, {})
        flat = row["flat_key"]
        number = _integer(row["int_value"])
        text = row["string_value"] if isinstance(row["string_value"], str) else None
        if flat in ("args.Input Dims", "args.Input type", "args.Concrete Inputs"):
            indices = tuple(int(value) for value in _INDEX.findall(str(row["key"])[len(flat):]))
            entry.setdefault(flat, {})[indices] = number if flat == "args.Input Dims" else (text or "")
        else:
            entry[flat] = number if number is not None else text
    events: list[dict] = []
    counts: dict[str, int] = {}
    for row in slices.rows:
        category = row["cat"]
        counts[category] = counts.get(category, 0) + 1
        found = by_set.get(_integer(row["arg_set_id"])) or {}
        args: dict[str, Any] = {}
        for flat, name in (("args.External id", "External id"), ("args.correlation", "correlation")):
            if found.get(flat) is not None:
                args[name] = found[flat]
        if category == "cpu_op":
            if "args.Input type" in found:
                types = _nested(found["args.Input type"])
                args["Input type"] = [item if isinstance(item, str) else "" for item in types]
            if "args.Input Dims" in found:
                # Perfetto drops empty dimensions. Restore typed scalars only with a blank Kineto value.
                dims = _nested(found["args.Input Dims"])
                blank = found.get("args.Concrete Inputs", {})
                dims.extend([] for _ in range(len(dims), len(args.get("Input type", ()))))
                args["Input Dims"] = [dim if dim or (i,) in blank else None for i, dim in enumerate(dims)]
        start, duration = int(row["ts"]), int(row["dur"])
        events.append({"ph": "X", "cat": category, "name": row["name"], "ts": start / 1000.0,
                       "dur": duration / 1000.0, "ts_ns": start, "dur_ns": duration,
                       "pid": _integer(row["pid"]), "tid": _integer(row["tid"]), "args": args})
    analyzer = {"engine": "perfetto", "binary": source.get("path"), "binary_source": source["source"],
                "version": source.get("version"),
                **({"import_errors": import_errors} if import_errors else {})}
    return TraceEvents(events, kernels, str(path), sha256_of(path), counts, analyzer)


class ShapeRow(NamedTuple):
    kernel: str
    operator: str
    input_dims: tuple
    input_dtypes: tuple
    gpu_us: float
    dispatches: int


@dataclass
class Rank:
    rank: int
    path: str
    status: str
    code: str | None = None
    reason: str | None = None
    sha256: str | None = None
    slices: dict = field(default_factory=dict)
    kernels: tuple[KernelRow, ...] = ()
    shapes: tuple[ShapeRow, ...] = ()

    @property
    def scope_gpu_us(self):
        return round(sum(row.gpu_us for row in self.kernels), 3)

    @property
    def kernel_events(self):
        return sum(row.dispatches for row in self.kernels)


@dataclass
class KernelRanking:
    traces: list[Rank]
    analyzer: dict

    def with_data(self):
        return [rank for rank in self.traces if rank.status == "ok"]


def input_shapes(dims: Any, types: Any) -> tuple[tuple[tuple, ...], tuple[str, ...]]:
    """Align tensor shapes and dtypes in argument order, keeping tensor lists nested."""
    shapes: list[tuple] = []
    dtypes: list[str] = []
    for index, dim in enumerate(dims if isinstance(dims, (list, tuple)) else ()):
        raw = types[index] if isinstance(types, (list, tuple)) and index < len(types) else ""
        nested = isinstance(dim, (list, tuple)) and bool(dim) and all(isinstance(item, (list, tuple)) for item in dim)
        recorded = raw if isinstance(raw, str) and raw.strip() else ""
        dtype = trace_dtype(recorded) if not nested or is_tensor_dtype(recorded) else ""
        if nested:
            tensors = tuple(tuple(tensor) for tensor in dim if all(type(value) is int for value in tensor))
            if any(tensors):
                shapes.append(tensors)
                dtypes.append(dtype)
        elif (isinstance(dim, (list, tuple)) and (dim or is_tensor_dtype(recorded))
              and all(type(value) is int for value in dim)):
            shapes.append(tuple(dim))
            dtypes.append(dtype)
    return tuple(shapes), tuple(dtypes)


def attribute_direct_launches(events: list[dict]):
    """Link direct launches by external ID or unique correlation, excluding graph replays."""
    calls, operators, by_thread = {}, {}, defaultdict(list)
    uses = Counter()
    for event in events:
        category, args = event["cat"], event.get("args") or {}
        correlation = args.get("correlation")
        if category in ("cuda_runtime", "hip_runtime") and correlation is not None:
            calls[correlation] = event if correlation not in calls else None
        elif category == "kernel" and correlation is not None:
            uses[correlation] += 1
        elif category == "cpu_op" and args.get("External id") is not None:
            key = str(args["External id"])
            operators[key] = event if key not in operators else None
            if event.get("tid") is not None:
                by_thread[event.get("pid"), event["tid"]].append(event)

    index = {}
    for event in events:
        if event["cat"] != "kernel" or not event.get("name"):
            continue
        args = event.get("args") or {}
        correlation = args.get("correlation")
        call = calls.get(correlation)
        name = str((call or {}).get("name") or "")
        if correlation in calls and (call is None or name.startswith(_GRAPH_LAUNCH_CALLS)):
            continue
        if args.get("External id") is not None:
            external = str(args["External id"])
            stated = ((call or {}).get("args") or {}).get("External id")
            if stated is None or str(stated) == external:
                if operator := operators.get(external):
                    yield event, operator
            continue
        if not call or uses[correlation] != 1 or not re.search(r"Launch(?:Cooperative)?Kernel", name):
            continue
        if _ns(call, "ts") > _ns(event, "ts"):
            continue
        if (external := (call.get("args") or {}).get("External id")) is not None:
            if operator := operators.get(str(external)):
                yield event, operator
            continue

        # Without an explicit ID, use the enclosing CPU operator on the same thread.
        thread = call.get("pid"), call.get("tid")
        if thread not in by_thread:
            continue
        if thread not in index:
            items = sorted(by_thread[thread], key=lambda e: (_ns(e, "ts"), -_ns(e, "dur")))
            starts = [_ns(e, "ts") for e in items]
            ends = []
            for start, item in zip(starts, items):
                ends.append(max(start + _ns(item, "dur"), ends[-1] if ends else start))
            index[thread] = starts, items, ends
        starts, items, ends = index[thread]
        when = _ns(call, "ts")
        position = bisect_right(starts, when) - 1
        innermost = None
        while position >= 0 and ends[position] > when:
            item, start = items[position], starts[position]
            end = start + _ns(item, "dur")
            if end > when:
                if innermost is None:
                    innermost, left, right = item, start, end
                elif end < right or (start, end) == (left, right):
                    # Overlapping or identical spans leave ownership ambiguous.
                    innermost = None
                    break
            position -= 1
        if innermost and operators[str(innermost["args"]["External id"])] is innermost:
            yield event, innermost


def _ns(event: dict, key: str) -> int:
    value = event.get(f"{key}_ns")
    return int(value) if value is not None else int(round(float(event.get(key, 0)) * 1000))


def _rank(rank: int, trace: TraceEvents) -> Rank:
    """Keep all kernel timings but assign operator shapes only to direct launches."""
    if not trace.kernels:
        return Rank(rank, trace.path, "gap", "no_kernel_events",
                    f"the export has no kernel slices (slices by category: {trace.slices or 'none'})",
                    trace.sha256, trace.slices)
    inputs = {}
    duration, count = Counter(), Counter()
    for event, operator in attribute_direct_launches(trace.events):
        external = str(operator["args"]["External id"])
        if external not in inputs:
            cpu = operator["args"]
            inputs[external] = input_shapes(cpu.get("Input Dims"), cpu.get("Input type"))
        key = (event["name"], operator.get("name") or "", *inputs[external])
        duration[key] += _ns(event, "dur")
        count[key] += 1
    # Use a string tie-breaker because flat and nested shapes may not be comparable.
    ordered = sorted(duration, key=lambda key: (-duration[key], repr(key)))
    shapes = tuple(ShapeRow(*key, duration[key] / 1000, count[key]) for key in ordered)
    return Rank(rank, trace.path, "ok", sha256=trace.sha256, slices=trace.slices,
                kernels=trace.kernels, shapes=shapes)


def rank_kernels(traces: Mapping[int, Path | None]) -> KernelRanking:
    """Rank one export at a time to isolate worker IDs and bound memory use."""
    ranks, analyzer, errors = [], {}, Counter()
    for rank, path in sorted(traces.items()):
        if path is None:
            ranks.append(Rank(rank, "", "gap", "no_original_trace", f"rank {rank} ran in this window and left no original export"))
            continue
        try:
            loaded = load_events(Path(path))
        except TraceLoadError as error:
            ranks.append(Rank(rank, str(path), "gap", "rank_trace_missing", str(error)))
            continue
        if not analyzer:
            analyzer = dict(loaded.analyzer)
        errors.update(loaded.analyzer.get("import_errors") or {})
        ranks.append(_rank(rank, loaded))
        del loaded
    if errors:
        analyzer["import_errors"] = dict(errors)
    return KernelRanking(ranks, analyzer)


def pooled_kernels(ranking: KernelRanking) -> tuple[list[dict], float, int]:
    """Return the full pooled ranking, total GPU microseconds and total dispatch count."""
    totals = pool_symbols((kernel.name, round(kernel.gpu_us * 1000), kernel.dispatches)
                          for item in ranking.with_data() for kernel in item.kernels)
    scope_ns = sum(ns for _, ns, _, _ in totals)
    events = sum(count for _, _, count, _ in totals)
    kernels = [{"name": name, "gpu_us": ns / 1000, "dispatches": count,
                "share_pct": round(100.0 * ns / scope_ns, 3) if scope_ns else None, "ranks": ranks}
               for name, ns, count, ranks in totals]
    return kernels, scope_ns / 1000, events
