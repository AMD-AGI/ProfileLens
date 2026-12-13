# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Link original dispatch timing to operators, modules and input shapes."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from profilelens.dtypes import QueryResult
from profilelens.profile._worker_shim._pl_types import normalize_compute_dtype as _normalize_trace_dtype
from profilelens.profile.kernel_names import add_canonical_aliases


def kernel_time_share(row: dict[str, Any], total_kernel_ms: float) -> float | None:
    """Preserve the original time denominator and full precision for scoring."""
    share = row.get("e2e_pct")
    if share is None:
        if row.get("total_ms") is None or total_kernel_ms <= 0:
            return None
        share = row["total_ms"] / total_kernel_ms * 100.0
    share = float(share)
    return share if math.isfinite(share) and share >= 0 else None


@dataclass
class KernelContext:
    kernel_name: str
    op: str = "unknown"
    module: str = "unknown"
    shape: str = ""
    avg_us: float = 0.0
    total_ms: float = 0.0
    dispatch_count: int = 0
    e2e_pct: float | None = None
    duration_samples_us: tuple[float, ...] = ()
    rank_counts: tuple[int, ...] = ()


def _find_result(results: list[QueryResult], label: str) -> QueryResult | None:
    for r in results:
        if r.label == label:
            return r
    return None


def _format_shape(dims: dict[str, int]) -> str:
    """Format ``args.Input Dims[i][j]`` keys into ``[a,b,c]x[d,e,f]``."""
    if not dims:
        return ""
    re_dim = re.compile(r"args\.Input Dims\[(\d+)\]\[(\d+)\]")
    by_input: dict[int, dict[int, int]] = defaultdict(dict)
    for k, v in dims.items():
        m = re_dim.match(k)
        if not m:
            continue
        i, j = int(m.group(1)), int(m.group(2))
        by_input[i][j] = v

    parts: list[str] = []
    for i in sorted(by_input):
        d = by_input[i]
        if not d:
            continue
        ordered = [str(d[j]) for j in sorted(d)]
        parts.append("[" + ",".join(ordered) + "]")
    return "x".join(parts) if parts else ""


def _build_id_to_shape(dims_result: QueryResult | None) -> dict[int, dict[str, int]]:
    out: dict[int, dict[str, int]] = defaultdict(dict)
    if not dims_result or not dims_result.rows:
        return out
    for row in dims_result.rows:
        sid = row.get("slice_id")
        k = row.get("key")
        v = row.get("int_value")
        if sid is not None and k and v is not None:
            out[sid][k] = v
    return out


def _build_module_chain(id_names_result: QueryResult | None) -> tuple[
    dict[int, str], dict[int, int | None],
]:
    id_to_name: dict[int, str] = {}
    id_to_parent: dict[int, int | None] = {}
    if not id_names_result or not id_names_result.rows:
        return id_to_name, id_to_parent
    for row in id_names_result.rows:
        sid = row.get("id")
        if sid is None:
            continue
        id_to_name[sid] = row.get("name", "")
        id_to_parent[sid] = row.get("parent_id")
    return id_to_name, id_to_parent


_MODULE_RE = re.compile(r"^nn\.Module:\s*(.+)$")


def _walk_to_module(
    cpu_id: int,
    id_to_name: dict[int, str],
    id_to_parent: dict[int, int | None],
) -> str:
    """Find the nearest enclosing nn.Module in the CPU call tree."""
    seen: set[int] = set()
    cur = cpu_id
    while cur is not None and cur not in seen:
        seen.add(cur)
        name = id_to_name.get(cur, "")
        m = _MODULE_RE.match(name)
        if m:
            return m.group(1).strip()
        cur = id_to_parent.get(cur)
    return "unknown"


def kernel_dtype_candidates(analysis_results: list[QueryResult]) -> dict[str, tuple[str, ...]]:
    """Resolve floating-point operands before pooling exports across ranks or cycles."""
    cpu_ext = _find_result(analysis_results, "CPU Op External IDs")
    gpu_ext = _find_result(analysis_results, "GPU Kernel External IDs")
    types = _find_result(analysis_results, "CPU Op Input Types By Id")
    if not (cpu_ext and gpu_ext and types and cpu_ext.rows and gpu_ext.rows and types.rows):
        return {}

    by_slice = defaultdict(dict)
    for row in types.rows:
        dtype = _normalize_trace_dtype(row.get("dtype"))
        if dtype and row.get("slice_id") is not None:
            by_slice[row["slice_id"]][dtype] = None

    by_launch = defaultdict(dict)
    for row in cpu_ext.rows:
        if row.get("ext_id") is not None:
            by_launch[row["ext_id"]].update(by_slice.get(row.get("id"), {}))

    by_kernel = defaultdict(dict)
    for row in gpu_ext.rows:
        inputs = by_launch.get(row.get("ext_id"))
        if inputs and row.get("name"):
            by_kernel[row["name"]].update(inputs)
    return {name: tuple(kinds) for name, kinds in by_kernel.items()}


def trace_timings(
    analysis_results: list[QueryResult], *, samples_for: set[str] | None = None,
) -> dict[str, KernelContext]:
    """Use exact symbols and total kernel time across the full trace."""
    agg = _find_result(analysis_results, "Aggregate Time per Kernel Name")
    if not agg or not agg.rows or agg.error:
        return {}
    counts = Counter(row.get("name") for row in agg.rows)
    totals = [row.get("total_ms") for row in agg.rows]
    total_ms = sum(totals) if all(t is not None and math.isfinite(t) and t >= 0 for t in totals) else 0.0
    samples: dict[str, list[float]] = defaultdict(list)
    durations = _find_result(analysis_results, "Kernel Dispatch Durations")
    if samples_for and durations and not durations.error:
        for item in durations.rows:
            name, ns = item.get("name"), item.get("dur")
            if name in samples_for and ns is not None and math.isfinite(ns) and ns > 0:
                samples[name].append(ns / 1000.0)
    out: dict[str, KernelContext] = {}
    for row in agg.rows:
        name = row.get("name", "")
        if not name or counts[name] != 1:
            continue
        count = row.get("count") or 0
        total = row.get("total_ms") or 0
        if not math.isfinite(total) or total < 0:
            continue
        durations_us = samples.get(name, ())
        # An external aggregate may cover a different set of dispatches.
        if len(durations_us) != count or not math.isclose(math.fsum(durations_us), total * 1000):
            durations_us = ()
        out[name] = KernelContext(
            kernel_name=name,
            avg_us=total * 1000.0 / count if count > 0 else 0.0,
            total_ms=total,
            dispatch_count=count,
            e2e_pct=kernel_time_share(row, total_ms),
            duration_samples_us=tuple(durations_us),
            rank_counts=tuple(row.get("rank_counts", ())),
        )
    return out


def build_kernel_context_map(
    analysis_results: list[QueryResult],
) -> dict[str, KernelContext]:
    """Attach CPU operator context to original kernel timings."""
    out = trace_timings(analysis_results)
    cpu_ext = _find_result(analysis_results, "CPU Op External IDs")
    gpu_ext = _find_result(analysis_results, "GPU Kernel External IDs")
    dims_q = _find_result(analysis_results, "CPU Op Input Dimensions")
    id_names = _find_result(analysis_results, "CPU Op ID to Name Mapping")

    if not (cpu_ext and gpu_ext and cpu_ext.rows and gpu_ext.rows):
        return add_canonical_aliases(out)

    ext_to_kernel_names: dict[int, list[str]] = defaultdict(list)
    for row in gpu_ext.rows:
        ext_to_kernel_names[row["ext_id"]].append(row["name"])

    sid_to_dims = _build_id_to_shape(dims_q)
    id_to_name, id_to_parent = _build_module_chain(id_names)

    per_kernel_op: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    per_kernel_module: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    per_kernel_shape: dict[str, Counter] = defaultdict(Counter)

    for row in cpu_ext.rows:
        eid = row.get("ext_id")
        if eid is None:
            continue
        kernels = ext_to_kernel_names.get(eid, [])
        if not kernels:
            continue
        op_name = row.get("name", "")
        cpu_id  = row.get("id")
        shape   = _format_shape(sid_to_dims.get(cpu_id, {}))
        module  = _walk_to_module(cpu_id, id_to_name, id_to_parent) if cpu_id is not None else "unknown"
        for kn in kernels:
            per_kernel_op[kn][op_name] += 1
            if shape:
                per_kernel_shape[kn][shape] += 1
            if module and module != "unknown":
                per_kernel_module[kn][module] += 1

    for kname, ctx in out.items():
        op_counts = per_kernel_op.get(kname, {})
        if op_counts:
            top_op, _ = max(op_counts.items(), key=lambda kv: kv[1])
            ctx.op = top_op
        # A shape can represent the symbol only if it covers every original dispatch.
        shapes = per_kernel_shape.get(kname)
        if shapes and len(shapes) == 1 and shapes.total() == ctx.dispatch_count:
            ctx.shape = next(iter(shapes))
        module_counts = per_kernel_module.get(kname, {})
        if module_counts:
            top_module, _ = max(module_counts.items(), key=lambda kv: kv[1])
            ctx.module = top_module

    return add_canonical_aliases(out)
