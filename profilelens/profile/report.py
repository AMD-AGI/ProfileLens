# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Render standalone profiling results as Rich tables, JSON and Markdown."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from typing import Any, NamedTuple

from rich.console import Console
from rich.table import Table
from rich.text import Text

from profilelens import __version__
from profilelens.dtypes import KernelProfile, ProfilingResult, QueryResult
from profilelens.profile._worker_shim._pl_types import mfma_suffix
from profilelens.profile.bottleneck import compute_headroom
from profilelens.profile.dtype_detect import UNKNOWN_DTYPE
from profilelens.profile.kernel_context import KernelContext, build_kernel_context_map, kernel_dtype_candidates
from profilelens.profile.kernel_names import boundary_kernel_name, lookup_kernel, replay_key
from profilelens.profile.markdown_report import (
    DEFAULT_TITLE, IMAGE_NAME, KernelRow, counter_fields, graph_rows, percent, render_markdown,
)
from profilelens.profile.roofline_plot import reference_peaks

logger = logging.getLogger(__name__)


def _display_name(name: str) -> str:
    return boundary_kernel_name(name) if name.startswith("_Z") else name


def _mfma_families(result: ProfilingResult) -> list[str]:
    """Keep the counter family order recorded in the capture."""
    return list(dict.fromkeys(suffix for name in result.counters_used if (suffix := mfma_suffix(name))))


def _counter_set_record(result: ProfilingResult) -> dict[str, Any]:
    return {
        "name": result.counter_set_name,
        "kind": result.counter_selection or "unknown",
        "counters": len(result.counters_used),
        "mfma_families": _mfma_families(result),
    }


def _selection_label(result: ProfilingResult) -> tuple[str, str]:
    if result.counter_selection == "custom":
        return "User-supplied counters", str(len(result.counters_used))
    if result.counter_dtype_hints:
        return "Counter dtype hints", ", ".join(result.counter_dtype_hints)
    known = [dt for dt in result.observed_dtypes if dt != UNKNOWN_DTYPE]
    return "Data types", ", ".join(known)


def _duration(value_us: float | None) -> str:
    if value_us is None or value_us < 0 or not math.isfinite(value_us):
        return "N/A"
    return f"{value_us / 1000:.3f} ms" if value_us >= 1000 else f"{value_us:.1f} µs"


def _available(value: float | None) -> float | None:
    """Translate missing values without discarding measured zeros."""
    return value if value is not None and math.isfinite(value) and value >= 0 else None


class _Score(NamedTuple):
    share: float | None
    shared: bool
    pct_of_peak: float | None
    headroom: float | None
    priority: float | None


def _captured_inputs(result: ProfilingResult) -> dict:
    """Attach graph evidence only to unambiguous symbols."""
    if not result.graph_inputs:
        return {}
    counts = Counter(replay_key(k.kernel_name) for k in result.kernels)
    matches = {}
    for symbol, inputs in result.graph_inputs.items():
        key = replay_key(symbol)
        if key and counts[key] == 1:
            matches[key] = inputs if key not in matches else None
    return matches


def _profile_rows(result, analysis_results):
    """Share the same timing and scores across all renderers."""
    contexts = build_kernel_context_map(analysis_results) if analysis_results else {}
    counts = Counter(k.kernel_name for k in result.kernels)
    captured = _captured_inputs(result)
    for kernel in result.kernels:
        context = lookup_kernel(contexts, kernel.kernel_name)
        share = _available(context.e2e_pct) if context else None
        shared = counts[kernel.kernel_name] > 1
        score = _Score(share, shared, None, None, None)
        if kernel.mfma_flops and kernel.mfma_flops > 0 and not kernel.timing_issue:
            measured = compute_headroom(kernel.mfma_util_pct, kernel.bw_util_pct, kernel.bottleneck, share or 0.0)
            weighted = share is not None and not shared and not result.trace_warning
            score = _Score(share, shared, _available(measured.pct_of_peak), _available(measured.headroom),
                           _available(measured.priority_score) if weighted else None)
        inputs = captured.get(replay_key(kernel.kernel_name)) if captured else None
        yield kernel, context, score, inputs


def _rate_aggregation(kernel: KernelProfile) -> str:
    if kernel.rate_timing_source is None:
        return "unavailable"
    if kernel.rate_timing_source == "original_trace":
        return "representative_counters_per_dispatch_divided_by_original_trace_mean"
    if kernel.duration_samples_us:
        return "median_of_per_dispatch_rates"
    return "rank_representative_work_divided_by_mean_dispatch_duration"


def _trace_fields(kernel, context: KernelContext | None, shape="", op="", shared=False):
    fields = []
    if context:
        if context.module != "unknown":
            fields.append(("Module", context.module))
        if context.op != "unknown":
            op = op or context.op
        shape = shape or context.shape
    if op:
        fields.append(("Op", op))
    if shape:
        fields.append(("Shape", shape))
    if kernel.detected_dtype and kernel.detected_dtype != UNKNOWN_DTYPE:
        fields.append(("Data types", kernel.detected_dtype))
    if context:
        if _available(context.e2e_pct) is not None:
            label = "GPU time share (kernel name)" if shared else "GPU time share"
            fields.append((label, percent(context.e2e_pct)))
        fields.append(("Trace timing", f"{_duration(context.avg_us)} avg · "
                       f"{context.total_ms:.3f} ms total · {context.dispatch_count} dispatches"))
    return fields


def _metrics(result: ProfilingResult, k: KernelProfile, score: _Score) -> dict:
    """Map standalone metrics to the shared report fields."""
    return {
        "category": k.bottleneck, "compute_dtype": k.detected_dtype, "unmeasured_dtypes": k.missing_families,
        "work_flop_per_call": k.mfma_flops, "work_flop_per_call_by_family": k.mfma_flops_by_family,
        "traffic_bytes_per_call": k.hbm_bytes, "traffic_bytes_per_call_by_kind": k.hbm_bytes_by_kind,
        "hbm_bytes_source": k.hbm_bytes_source,
        "flop_per_byte": k.ai_hbm, "mfma_tflops": k.achieved_tflops, "dram_tbps": k.achieved_bw_tbps,
        "compute_util_pct": _available(k.mfma_util_pct), "bw_util_pct": _available(k.bw_util_pct),
        "mfma_roof_tflops": k.mfma_roof_tflops,
        "hbm_roof_tbps": result.roofline_peaks.peak_bw_tbps.get("hbm") if result.roofline_peaks else None,
        "occupancy_pct": _available(k.occupancy_pct), "valu_busy_pct": _available(k.valu_busy_pct),
        "valu_lanes_pct": _available(k.valu_lane_utilization_pct), "issue_wait_pct": _available(k.stall_issue_pct),
        "lds_wait_pct": _available(k.stall_lds_pct), "vmem_wait_pct": _available(k.stall_vmem_pct),
        "l1_hit_rate_pct": _available(k.l1_hit_rate_pct), "l1_hit_rate_source": k.l1_hit_rate_source,
        "l2_hit_rate_pct": _available(k.l2_hit_rate_pct), "l2_hit_rate_source": k.l2_hit_rate_source,
        "headroom_pct": score.headroom * 100 if score.headroom is not None else None,
        "priority_pct": score.priority * 100 if score.priority is not None else None,
        "rate_timing_source": k.rate_timing_source, "timing_issue": k.timing_issue,
        "roofline_point": k.bottleneck != "COLLECTIVE" and all(
            v is not None and math.isfinite(v) and v > 0 for v in (k.ai_hbm, k.achieved_tflops)),
    }


def _fmt_shape_sig(sig: str) -> str:
    if not sig:
        return ""
    try:
        args = sig.split("-")
        return "x".join(
            "[]" if arg == "scalar"
            else "[" + ",".join(arg.split("x")) + "]"
            for arg in args
        )
    except Exception:
        return sig


def _format_peaks_bullet(result) -> str:
    if not result.roofline_peaks:
        return ""
    hbm = result.roofline_peaks.peak_bw_tbps.get("hbm", 0.0)
    parts = [f"HBM {hbm:.2f} TB/s"] if hbm > 0 else []
    peaks = result.peaks_by_dtype or {result.detected_dtype: result.roofline_peaks}
    parts.extend(
        f"{dt} {p.peak_compute_tflops['mfma']:,.2f} TFLOP/s"
        for dt, p in peaks.items()
        if dt != UNKNOWN_DTYPE and p.peak_compute_tflops.get("mfma", 0) > 0
    )
    return " · ".join(parts)


def print_profiling_rich(
    result: ProfilingResult,
    console: Console,
    analysis_results: list[QueryResult] | None = None,
) -> None:
    names = {k.kernel_name for k in result.kernels}
    label, value = _selection_label(result)
    console.print(DEFAULT_TITLE, style="bold")
    if result.trace_warning:
        console.print("Incomplete trace", style="yellow")
    console.print(f"GPU: {result.gpu_model} ({result.gpu_arch})", markup=False)
    if value:
        console.print(f"{label}: {value}", markup=False)
    if peaks := _format_peaks_bullet(result):
        console.print(f"Empirical peaks: {peaks}", markup=False)

    headings = ("#", "Kernel", "GPU time %", "Calls", "Category", "Compute util %", "BW util %", "Headroom %", "Priority %")
    summary, details = [], []
    missing = percent(None, suffix=False)
    for index, (kernel, context, score, captured) in enumerate(_profile_rows(result, analysis_results), 1):
        values = _metrics(result, kernel, score)
        calls = context.dispatch_count if context else kernel.dispatch_count
        category = kernel.bottleneck.title() if kernel.bottleneck != "UNKNOWN" else "Unclassified"
        summary.append((
            str(index), Text(kernel.kernel_name), percent(score.share, 2, suffix=False),
            str(calls) if calls is not None else missing, category,
            percent(values["compute_util_pct"], suffix=False), percent(values["bw_util_pct"], suffix=False),
            percent(values["headroom_pct"], suffix=False), percent(values["priority_pct"], 2, suffix=False),
        ))
        trace = _trace_fields(kernel, context, _fmt_shape_sig(kernel.shape_sig), shared=score.shared)
        for op, shape, types, count in graph_rows(captured):
            trace.append(("Captured operator", " · ".join(filter(None, (op, shape, types, f"count {count}")))))
        details.append((kernel.kernel_name, trace, counter_fields(values, kernel.raw_counters)))

    if summary:
        table = Table(title=f"Top-{len(names)} Kernels", show_lines=True)
        columns = [i for i in range(len(headings)) if any(row[i] != missing for row in summary)]
        for i in columns:
            table.add_column(headings[i], max_width=40 if headings[i] == "Kernel" else None)
        for row in summary:
            table.add_row(*(row[i] for i in columns))
        console.print(table)
    if result.counters_used:
        console.print("Kernels profiled and counters used", style="bold")
        console.print(f"Counters ({len(result.counters_used)}): " + ", ".join(result.counters_used), markup=False)
        if families := _mfma_families(result):
            console.print("MFMA families counted · " + ", ".join(families), markup=False)
    for index, (name, trace, counters) in enumerate(details, 1):
        if trace or counters:
            console.print()
            console.print(f"Kernel {index}: {name}", style="bold", markup=False)
        for title, fields in (("Trace analysis", trace), ("Perf counter analysis", counters)):
            if fields:
                console.print(title, style="bold")
                for field, value in fields:
                    console.print(f"  - {field}: {value}", markup=False)


def format_profiling_json(
    result: ProfilingResult,
    analysis_results: list[QueryResult] | None = None,
) -> str:
    name_counts = Counter(k.kernel_name for k in result.kernels)
    rates = {_rate_aggregation(kernel) for kernel in result.kernels}
    rates.discard("unavailable")
    throughput = "per_kernel" if len(rates) > 1 else next(iter(rates), "unavailable")
    partial = any(k.missing_families or k.timing_issue for k in result.kernels)

    out: dict[str, Any] = {
        "schema_version": 2,
        "status": "partial" if partial or result.trace_warning else "complete",
        **({"trace_warning": result.trace_warning} if result.trace_warning else {}),
        "profilelens_version": __version__,
        "gpu": {"arch": result.gpu_arch, "model": result.gpu_model},
        "detected_dtype": result.detected_dtype,
        "observed_dtypes": [dt for dt in result.observed_dtypes if dt != UNKNOWN_DTYPE],
        "counter_set": result.counter_set_name,
        "counter_set_detail": _counter_set_record(result),
        "counter_selection": {
            "caller_dtype_hints": list(result.counter_dtype_hints),
            "automatic_dtype_coverage": list(result.counter_dtypes),
            "unresolved_kernels": list(result.unresolved_kernels),
            "note": ("MFMA counters measure only the listed families. Kernel data types are resolved "
                     "independently. Unknown types have no dtype-specific compute roof or headroom."),
        },
        "trace_context_source": getattr(result, "trace_context_source", "perfetto_sql"),
        "audit": {
            "aggregation": {
                "counters": result.counter_aggregation,
                "rank_summary": "mean_of_rank_representatives",
                "throughput": throughput,
                "duration_samples": "raw",
                "duration_median": "separate_descriptive_statistic",
            },
            "phase1_workload_s": result.phase1_workload_s,
            "phase2_workload_s": result.phase2_workload_s,
            # Measuring overhead requires an unprofiled baseline.
            "phase2_overhead_s": None,
            "workload_wall_times_note": (
                "wall times of the trace pass and of the counter pass; neither is an unprofiled baseline"
            ),
            "sample_iteration_ids": list(result.sample_iteration_ids),
            "sample_dispatches_per_kernel": result.sample_dispatches_per_kernel,
            "counters_used": list(result.counters_used),
            "kernels_profiled": list(name_counts),
            "unique_kernel_count": len(name_counts),
            "profile_row_count": len(result.kernels),
        },
    }

    if result.roofline_peaks:
        out["roofline_peaks"] = {
            "source": "empirical",
            "mfma_source": result.roofline_peaks.mfma_source,
            "peak_bw_tbps": result.roofline_peaks.peak_bw_tbps,
            "peak_compute_tflops": result.roofline_peaks.peak_compute_tflops,
            "ridge_point": result.roofline_peaks.ridge_point,
        }
    if result.peaks_by_dtype:
        out["roofline_peaks_by_dtype"] = {
            dt: {
                "peak_mfma_tflops": p.peak_compute_tflops.get("mfma", 0.0),
                "mfma_source": p.mfma_source,
                "ridge_point": p.ridge_point,
            }
            for dt, p in result.peaks_by_dtype.items()
        }

    kernels_json = []
    for k, context, score, captured in _profile_rows(result, analysis_results):
        values = _metrics(result, k, score)
        entry: dict[str, Any] = {"kernel_name": k.kernel_name}
        display_name = _display_name(k.kernel_name)
        if display_name != k.kernel_name:
            entry["kernel_display_name"] = display_name
        if k.shape_sig:
            entry["shape_sig"] = k.shape_sig
            entry["shape"] = _fmt_shape_sig(k.shape_sig)
        if k.variant_label:
            entry["variant"] = k.variant_label
        if captured:
            entry["captured_operator_shapes"] = captured
        entry["dtype"] = k.detected_dtype
        entry["dtype_source"] = k.dtype_source
        if getattr(k, "dtype_evidence", ""):
            entry["dtype_evidence_before_measurement"] = k.dtype_evidence
        if context:
            entry["trace_context"] = {
                "scope": "kernel_name",
                "e2e_pct": score.share,
                "trace_total_ms": context.total_ms,
                "trace_avg_ms": round(context.avg_us / 1000.0, 4),
                "trace_count": context.dispatch_count,
                "shared_across_variants": score.shared,
                **({"op": context.op} if context.op != "unknown" else {}),
            }
        entry["gpu_time_pct"] = score.share
        entry["profiled_timing"] = {
            "dispatch_count": k.dispatch_count,
            "average_us": k.avg_duration_us,
            "median_us": getattr(k, "median_duration_us", None),
            "total_us": k.total_duration_us,
            "samples_us": list(getattr(k, "duration_samples_us", ())),
            "source": ("original_trace" if k.rate_timing_source == "original_trace" or
                       (k.timing_issue and k.avg_duration_us is not None)
                       else "hardware_counter_dispatch_timestamps" if k.avg_duration_us is not None else None),
        }
        if k.timing_issue:
            entry["timing_issue"] = k.timing_issue
        entry["hw_counters"] = {
            "dispatch_count": k.counter_dispatch_count,
            "mfma_flops": k.mfma_flops,
            "mfma_flops_by_family": getattr(k, "mfma_flops_by_family", {}),
            "mfma_fraction_by_family": getattr(k, "mfma_fraction_by_family", {}),
            "valu_flops": k.valu_flops,
            "valu_flops_note": "Unavailable from untyped instruction counts; excluded from FLOPs",
            "valu_lane_instructions": k.valu_lane_instructions,
            "valu_lane_instructions_basis": (
                "SQ_INSTS_VALU * wave_size; untyped full-wave estimate, not FLOPs"
            ),
            "mfma_counter_families": list(k.mfma_counter_families),
            "missing_families": list(k.missing_families),
            "flops_basis": (
                "sum of collected floating-point MFMA families * 512; uncollected work unknown"
            ),
            "hbm_bytes": k.hbm_bytes,
            "hbm_bytes_by_kind": getattr(k, "hbm_bytes_by_kind", {}),
            "hbm_bytes_source": k.hbm_bytes_source,
            "l2_bytes": k.l2_bytes,
            "l1_bytes": k.l1_bytes,
            "l2_bytes_source": k.l2_bytes_source,
            "l1_bytes_source": k.l1_bytes_source,
            "raw": k.raw_counters,
        }
        entry["derived_metrics"] = {
            "ai_hbm": k.ai_hbm,
            "ai_l2": k.ai_l2,
            "ai_l1": k.ai_l1,
            "ai_l2_source": k.l2_bytes_source,
            "ai_l1_source": k.l1_bytes_source,
            "achieved_bw_tbps": k.achieved_bw_tbps,
            "achieved_tflops": k.achieved_tflops,
            "mfma_util_pct": values["compute_util_pct"],
            "valu_busy_pct": values["valu_busy_pct"],
            "valu_busy_source": "SDK VALUBusy" if "VALUBusy" in k.raw_counters else "unavailable",
            "valu_lane_utilization_pct": values["valu_lanes_pct"],
            "valu_lane_utilization_source": (
                "SDK VALUUtilization" if "VALUUtilization" in k.raw_counters else "unavailable"
            ),
            "bw_util_pct": values["bw_util_pct"],
            "bw_util_exceeds_reference": getattr(k, "bw_util_exceeds_reference", False),
            "rate_timing_source": k.rate_timing_source,
            "rate_aggregation": _rate_aggregation(k),
            "mfma_roof_tflops": getattr(k, "mfma_roof_tflops", None),
            "mfma_roof_weights": getattr(k, "mfma_roof_weights", {}),
            "calibration_warnings": list(getattr(k, "calibration_warnings", ())),
            "occupancy_pct": values["occupancy_pct"],
            "occupancy_source": (
                "SDK OccupancyPercent" if "OccupancyPercent" in k.raw_counters else "unavailable"
            ),
            "l1_hit_rate_pct": values["l1_hit_rate_pct"],
            "l2_hit_rate_pct": values["l2_hit_rate_pct"],
            "l1_hit_rate_source": k.l1_hit_rate_source,
            "l2_hit_rate_source": k.l2_hit_rate_source,
        }
        entry["stalls"] = {
            "issue_pct": values["issue_wait_pct"],
            "vmem_pct": values["vmem_wait_pct"],
            "lds_pct": values["lds_wait_pct"],
            "source": k.stall_source,
            "dominant": k.dominant_stall if k.stall_source != "unavailable" else None,
        }
        entry["classification"] = {
            "bottleneck": k.bottleneck,
            "basis": k.classification_basis,
            "pct_of_peak": score.pct_of_peak,
            "headroom": score.headroom,
            "priority_score": score.priority,
            "priority_score_scope": ("incomplete_original_trace" if result.trace_warning else
                                     "unavailable_timing_mismatch" if k.timing_issue else
                                     "unavailable_without_kernel_timing" if score.share is None else
                                     "unavailable_without_variant_timing" if score.shared else "kernel_name"),
        }
        kernels_json.append(entry)

    out["kernels"] = kernels_json
    return json.dumps(out, indent=2, default=str)


def render_standalone(
    result: ProfilingResult, analysis_results: list[QueryResult] | None = None, *,
    chart: bool = True, flydsl_args: dict[str, Any] | None = None,
) -> tuple[str, bytes | None, str | None]:
    """Render the Markdown and chart together."""
    from profilelens.profile.dtype_detect import (
        _flydsl_args_lookup,
        _flydsl_stem,
        flydsl_stem_collisions,
        format_flydsl_arg_shapes,
    )

    names = Counter(k.kernel_name for k in result.kernels)
    if flydsl_args:
        for warning in flydsl_stem_collisions([k.kernel_name for k in result.kernels], flydsl_args):
            logger.warning(warning)

    details = []
    inputs = kernel_dtype_candidates(analysis_results) if analysis_results else {}
    for kernel, context, score, captured in _profile_rows(result, analysis_results):
        shape = _fmt_shape_sig(kernel.shape_sig) or (context.shape if context else "")
        op = context.op if context and context.op != "unknown" else ""
        args = (_flydsl_args_lookup(kernel.kernel_name, flydsl_args)
                if flydsl_args and kernel.dtype_source in ("worker", "flydsl_hook") else None)
        if not shape and args:
            shape = format_flydsl_arg_shapes(args)
        if not op and not captured and (args or kernel.dtype_source == "flydsl_hook"):
            stem = _flydsl_stem(kernel.kernel_name)
            op = f"flydsl::{stem}" if stem else ""
        trace = []
        if context:
            # Do not assign the full symbol time to each variant.
            trace.append(("All shapes" if score.shared or captured else shape,
                          "" if captured else ", ".join(inputs.get(context.kernel_name, ())),
                          score.share, context.avg_us, context.total_ms, context.dispatch_count))
        calls = context.dispatch_count if context else kernel.dispatch_count
        counted = kernel.counter_dispatch_count
        coverage = (f"{counted:,} counter samples" if counted is not None and counted != calls else "")
        details.append(KernelRow(
            kernel.kernel_name, shape or kernel.variant_label, score.share, calls, _metrics(result, kernel, score),
            tuple(kernel.raw_counters), (op,) if op else (), trace, captured=captured, coverage=coverage,
            shared_timing=score.shared and score.share is not None,
        ))

    hbm, ceilings = reference_peaks(result.roofline_peaks, result.peaks_by_dtype)
    return render_markdown(
        details, title=DEFAULT_TITLE, status="Incomplete trace" if result.trace_warning else "",
        peaks=_format_peaks_bullet(result), hbm=hbm, ceilings=ceilings,
        settings=[
            ("GPU", f"{result.gpu_model} ({result.gpu_arch})"),
            _selection_label(result),
            ("Measured", f"{len(names)} kernel names · {len(result.kernels)} profile rows"),
            ("MFMA families counted", ", ".join(_mfma_families(result))),
            (f"PMC counters captured ({len(result.counters_used)})", result.counters_used),
        ],
        chart=chart,
    )


def format_profiling_markdown(
    result: ProfilingResult,
    analysis_results: list[QueryResult] | None = None,
    output_dir: str | None = None,
    flydsl_args: dict[str, Any] | None = None,
) -> str:
    """Return Markdown and optionally write the chart to disk."""
    from pathlib import Path

    text, image, error = render_standalone(
        result, analysis_results, chart=bool(output_dir), flydsl_args=flydsl_args,
    )
    if error:
        logger.warning("Unable to draw the roofline: %s", error)
    if output_dir and image:
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / IMAGE_NAME).write_bytes(image)
    return text


def load_analysis_results(json_path: str) -> list[QueryResult]:
    try:
        with open(json_path) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return []

    if not isinstance(data, list):
        return []

    results = []
    for entry in data:
        label = entry.get("label", "")
        sql = entry.get("sql", "")
        rows = entry.get("rows")
        columns = entry.get("columns")
        error = entry.get("error")
        results.append(QueryResult(
            sql=sql, label=label,
            rows=tuple(rows) if rows else (),
            columns=tuple(columns) if columns else (),
            error=error,
        ))
    return results
