# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared trace, counter and roofline result types."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real
from typing import Any


@dataclass(frozen=True)
class TraceInfo:
    path: str
    tables: tuple[str, ...] = ()
    row_count: int = 0


@dataclass(frozen=True)
class QueryResult:
    sql: str
    label: str
    rows: tuple[dict[str, Any], ...] = ()
    columns: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class KernelProfile:
    """Per-kernel metrics from hardware counters."""

    kernel_name: str
    dispatch_count: int | None
    avg_duration_us: float | None
    total_duration_us: float | None
    detected_dtype: str
    mfma_flops: float | None
    valu_flops: float | None
    total_flops: float | None
    hbm_bytes: float | None
    l2_bytes: float | None
    l1_bytes: float | None
    ai_hbm: float | None
    ai_l2: float | None
    ai_l1: float | None
    achieved_bw_tbps: float | None
    achieved_tflops: float | None
    mfma_util_pct: float
    bw_util_pct: float
    occupancy_pct: float
    l1_hit_rate_pct: float
    l2_hit_rate_pct: float
    bottleneck: str
    l1_hit_rate_source: str = "unavailable"
    l2_hit_rate_source: str = "unavailable"
    l1_bytes_source: str = "unavailable"
    l2_bytes_source: str = "unavailable"
    valu_busy_pct: float = -1.0
    valu_lane_utilization_pct: float = -1.0
    valu_lane_instructions: float | None = None
    mfma_counter_families: tuple[str, ...] = ()
    hbm_bytes_source: str = "unavailable"
    stall_issue_pct: float = -1.0
    stall_vmem_pct: float = -1.0
    stall_lds_pct: float = -1.0
    stall_source: str = "unavailable"
    dominant_stall: str = "N/A"
    raw_counters: dict[str, Any] = field(default_factory=dict)
    dtype_source: str = "global"
    shape_sig: str = ""
    variant_label: str = ""
    median_duration_us: float | None = None
    duration_samples_us: tuple[float, ...] = ()
    mfma_flops_by_family: dict[str, float] = field(default_factory=dict)
    mfma_fraction_by_family: dict[str, float] = field(default_factory=dict)
    hbm_bytes_by_kind: dict[str, float] = field(default_factory=dict)
    # Two-pass rates use original trace time.
    rate_timing_source: str | None = "counter_run"
    classification_basis: str | None = None
    bw_util_exceeds_reference: bool = False
    missing_families: tuple[str, ...] = ()
    # Operand evidence before refinement by measured MFMA counts.
    dtype_evidence: str = ""
    mfma_roof_tflops: float | None = None
    mfma_roof_weights: dict[str, float] = field(default_factory=dict)
    calibration_warnings: tuple[str, ...] = ()
    counter_dispatch_count: int | None = None
    timing_issue: str | None = None


@dataclass(frozen=True)
class RooflinePeaks:
    """Measured GPU bandwidth and compute ceilings."""

    gpu_model: str
    detected_dtype: str
    peak_bw_tbps: dict[str, float] = field(default_factory=dict)
    peak_compute_tflops: dict[str, float] = field(default_factory=dict)
    ridge_point: float = 0.0
    mfma_source: str | None = None  # Source column in the rocprof-compute CSV

    def __post_init__(self) -> None:
        for name in ("gpu_model", "detected_dtype"):
            label = getattr(self, name)
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"{name} must be a nonempty string")

        def validate_value(name: str, value: Any) -> None:
            try:
                valid = (isinstance(value, Real) and not isinstance(value, bool)
                         and math.isfinite(value) and value >= 0)
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"{name} must be a finite nonnegative number")

        for name in ("peak_bw_tbps", "peak_compute_tflops"):
            peaks = getattr(self, name)
            if not isinstance(peaks, dict):
                raise ValueError(f"{name} must be a mapping of named peaks")
            for key, value in peaks.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(f"{name} requires nonempty string keys")
                validate_value(f"{name}[{key!r}]", value)
        validate_value("ridge_point", self.ridge_point)


@dataclass(frozen=True)
class ProfilingResult:
    gpu_arch: str
    gpu_model: str
    detected_dtype: str
    kernels: tuple[KernelProfile, ...] = ()
    roofline_peaks: RooflinePeaks | None = None
    counter_set_name: str = "unknown"
    output_dir: str = ""
    profiling_duration_s: float = 0.0
    kernel_cv: dict[str, Any] = field(default_factory=dict)
    sample_iteration_ids: tuple[int, ...] = ()
    sample_dispatches_per_kernel: int = 0
    phase1_workload_s: float = 0.0
    phase2_workload_s: float = 0.0
    counters_used: tuple[str, ...] = ()
    observed_dtypes: tuple[str, ...] = ()
    peaks_by_dtype: dict[str, "RooflinePeaks"] = field(default_factory=dict)
    per_region_kernels: dict[str, tuple["KernelProfile", ...]] = field(default_factory=dict)
    trace_context_source: str = "perfetto_sql"
    counter_dtype_hints: tuple[str, ...] = ()
    counter_dtypes: tuple[str, ...] = ()
    unresolved_kernels: tuple[str, ...] = ()
    counter_selection: str | None = None
    counter_aggregation: str = "median_per_rank_with_sparse_mfma_filter"
    trace_warning: str = ""
    graph_inputs: dict[str, list[dict]] = field(default_factory=dict)
