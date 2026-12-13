# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Derive kernel performance metrics from hardware counters."""

from __future__ import annotations

import math
import re
import statistics
from typing import Any

from profilelens.dtypes import KernelProfile, RooflinePeaks
from profilelens.profile._worker_shim._pl_types import FLOAT_FAMILIES, mfma_suffix
from profilelens.profile.counter_sets import (
    DRAM_REQUEST_BYTE_COUNTERS,
    DRAM_REQUEST_COUNT_COUNTERS,
)
from profilelens.profile.dtype_detect import UNKNOWN_DTYPE
from profilelens.profile.kernel_context import KernelContext
from profilelens.profile.parser import AggregatedKernel

UNKNOWN_UTIL_PCT = -1.0
MFMA_FLOAT_COUNTERS = tuple(FLOAT_FAMILIES)

# ROCm 10.2 counter units from rocprofiler-sdk/config.yaml
# https://github.com/ROCm/rocm-systems/blob/therock-10.2/projects/rocprofiler-sdk/source/share/rocprofiler-sdk/config.yaml
_MFMA_OPS_PER_MOPS = 512  # SQ_INSTS_VALU_MFMA_MOPS_* (lines 5680, 7367)
_DRAM_UNIT_BYTES = 32  # *_DRAM_32B_sum includes multi-unit requests (lines 10856, 10883, 11037)
_KIB = 1024  # FETCH_SIZE and WRITE_SIZE report KiB (lines 784, 13738)

# rocprofiler-compute 1600_vector_l1_data_cache.yaml, gfx942 lines 79/104 and gfx950 lines 89/114.
# https://github.com/ROCm/rocm-systems/tree/therock-10.2/projects/rocprofiler-compute/src/rocprof_compute_soc/analysis_configs
_CACHE_ESTIMATE_ARCHES = {"gfx942", "gfx950"}

# MI300X streaming calibration (1 GiB sum/copy/add/fill, November 2026), mean bytes per read and write.
_DRAM_REQUEST_BYTES = {"gfx942": (128, 64)}


_COLLECTIVE_PATTERNS = (
    "cross_device",
    "reduce_scatter",
    "all_reduce", "allreduce",
    "all_gather", "allgather",
    "all_to_all", "alltoall", "all2all",
    "reducescatter",
    "sendrecv", "send_recv",
    "rccl", "nccl",
)


def is_collective_kernel(name: str) -> bool:
    low = (name or "").lower()
    return any(p in low for p in _COLLECTIVE_PATTERNS) or bool(re.search(r"(?<![a-z0-9])ar_ll_", low))


def _counter_sum(counters: dict[str, float], names: tuple[str, ...]) -> float:
    values = [counters[name] for name in names]
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError(f"Counter values must be finite and nonnegative: {names}")
    return sum(values)


def compute_mfma_flops_by_family(counters: dict[str, float]) -> dict[str, float]:
    return {
        mfma_suffix(name): _counter_sum(counters, (name,)) * _MFMA_OPS_PER_MOPS
        for name in MFMA_FLOAT_COUNTERS if name in counters
    }


def compute_mfma_flops(counters: dict[str, float], dtype: str | None) -> float | None:
    """Distinguish a missing matrix counter from a measured zero."""
    families = compute_mfma_flops_by_family(counters)
    return sum(families.values()) if families else None


def compute_valu_lane_instructions(
    counters: dict[str, float], wave_size: int | None
) -> float | None:
    """Estimate lane instructions without assuming floating-point arithmetic."""
    if not wave_size or wave_size <= 0 or "SQ_INSTS_VALU" not in counters:
        return None
    return _counter_sum(counters, ("SQ_INSTS_VALU",)) * float(wave_size)


def calibrated_dram_requests(arch: str | None) -> bool:
    return (arch or "").lower() in _DRAM_REQUEST_BYTES


def _hbm_traffic(counters: dict[str, float], arch: str | None) -> tuple[dict[str, float], str]:
    """Decode a complete DRAM traffic source and identify its units."""
    if all(name in counters for name in DRAM_REQUEST_BYTE_COUNTERS):
        return {
            kind: _DRAM_UNIT_BYTES * _counter_sum(counters, (name,))
            for kind, name in zip(("read", "write", "atomic"), DRAM_REQUEST_BYTE_COUNTERS)
        }, "sdk_dram_request_32b_units"

    read = next((name for name in ("FETCH_SIZE", "FetchSize") if name in counters), None)
    write = next((name for name in ("WRITE_SIZE", "WriteSize") if name in counters), None)
    if read and write:
        return {
            "read": _counter_sum(counters, (read,)) * _KIB,
            "write": _counter_sum(counters, (write,)) * _KIB,
        }, "sdk_fetch_write_kib"

    arch = (arch or "").lower()
    sizes = _DRAM_REQUEST_BYTES.get(arch)
    if sizes and all(name in counters for name in DRAM_REQUEST_COUNT_COUNTERS):
        return {
            kind: size * _counter_sum(counters, (name,))
            for kind, size, name in zip(("read", "write"), sizes, DRAM_REQUEST_COUNT_COUNTERS)
        }, f"sdk_dram_request_counts_{arch}_estimated"
    return {}, "unavailable"


def compute_hbm_bytes_by_kind(
    counters: dict[str, float], arch: str | None = None
) -> dict[str, float]:
    return _hbm_traffic(counters, arch)[0]


def compute_hbm_bytes(counters: dict[str, float], arch: str | None = None) -> float | None:
    components = compute_hbm_bytes_by_kind(counters, arch)
    return sum(components.values()) if components else None


def memory_traffic_source(counters: dict[str, float], arch: str | None = None) -> str:
    return _hbm_traffic(counters, arch)[1]


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def compute_l2_bytes(
    counters: dict[str, float], arch: str | None = None
) -> float | None:
    for key in ("L2_BYTES", "L2Bytes"):
        if key in counters:
            return counters[key]
    if (arch or "").lower() not in _CACHE_ESTIMATE_ARCHES:
        return None
    if "TCP_TCC_READ_REQ_sum" not in counters or "TCP_TCC_WRITE_REQ_sum" not in counters:
        return None
    writes = ("TCP_TCC_WRITE_REQ_sum", "TCP_TCC_ATOMIC_WITH_RET_REQ_sum", "TCP_TCC_ATOMIC_WITHOUT_RET_REQ_sum")
    read_count = _counter_sum(counters, ("TCP_TCC_READ_REQ_sum",))
    write_count = _counter_sum(counters, tuple(key for key in writes if key in counters))
    return 128 * read_count + 64 * write_count


def compute_l1_bytes(
    counters: dict[str, float], arch: str | None = None
) -> float | None:
    for key in ("L1_BYTES", "L1Bytes"):
        if key in counters:
            return counters[key]
    if (arch or "").lower() in _CACHE_ESTIMATE_ARCHES and "TCP_TOTAL_CACHE_ACCESSES_sum" in counters:
        return 128 * _counter_sum(counters, ("TCP_TOTAL_CACHE_ACCESSES_sum",))
    return None


def _cache_bytes_source(
    counters: dict[str, float],
    sdk_keys: tuple[str, ...],
    raw_keys: tuple[str, ...],
    arch: str,
) -> str:
    if any(key in counters for key in sdk_keys):
        return "sdk"
    if arch.lower() in _CACHE_ESTIMATE_ARCHES and all(
        key in counters for key in raw_keys
    ):
        return f"rocprofiler_compute_{arch.lower()}_estimated"
    return "unavailable"


def _bounded_pct(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return UNKNOWN_UTIL_PCT
    return min(max(numerator / denominator * 100.0, 0.0), 100.0)


def compute_l1_hit_rate(counters: dict[str, float]) -> tuple[float, str]:
    """Return the L1 hit percentage and its source."""
    direct = ("TCP_TOTAL_CACHE_ACCESSES_sum", "TCP_CACHE_MISS")
    if all(name in counters for name in direct):
        total = _counter_sum(counters, (direct[0],))
        misses = _counter_sum(counters, (direct[1],))
        if total <= 0 or misses > total:
            return UNKNOWN_UTIL_PCT, "unavailable"
        return (total - misses) / total * 100.0, "raw_direct_tcp_miss_request_ratio"

    required = (
        "TCP_TOTAL_CACHE_ACCESSES_sum",
        "TCP_TCC_READ_REQ_sum",
        "TCP_TCC_WRITE_REQ_sum",
        "TCP_TCC_ATOMIC_WITH_RET_REQ_sum",
    )
    if not all(key in counters for key in required):
        return UNKNOWN_UTIL_PCT, "unavailable"

    total = counters["TCP_TOTAL_CACHE_ACCESSES_sum"]
    misses = sum(counters[key] for key in required[1:])
    source = "raw_estimated"
    without_return = "TCP_TCC_ATOMIC_WITHOUT_RET_REQ_sum"
    if without_return in counters:
        misses += counters[without_return]
        source = "raw_exact"
    return _bounded_pct(total - misses, total), source


def compute_l2_hit_rate(counters: dict[str, float]) -> tuple[float, str]:
    """Return the L2 hit percentage and its source."""
    for key in ("L2CacheHit", "L2CacheHitRate"):
        if key in counters:
            return min(max(counters[key], 0.0), 100.0), "sdk"

    if "TCC_HIT_sum" in counters and "TCC_MISS_sum" in counters:
        hits = counters["TCC_HIT_sum"]
        misses = counters["TCC_MISS_sum"]
        return _bounded_pct(hits, hits + misses), "raw_exact"

    proxy_keys = (
        "TCP_TCC_READ_REQ_sum",
        "TCP_TCC_WRITE_REQ_sum",
        "TCP_TCC_ATOMIC_WITH_RET_REQ_sum",
        "TCC_EA0_RDREQ_sum",
        "TCC_EA0_WRREQ_sum",
    )
    if all(key in counters for key in proxy_keys):
        l2_requests = sum(counters[key] for key in proxy_keys[:3])
        if "TCP_TCC_ATOMIC_WITHOUT_RET_REQ_sum" in counters:
            l2_requests += counters["TCP_TCC_ATOMIC_WITHOUT_RET_REQ_sum"]
        memory_requests = counters["TCC_EA0_RDREQ_sum"] + counters["TCC_EA0_WRREQ_sum"]
        return _bounded_pct(l2_requests - memory_requests, l2_requests), "raw_estimated"

    return UNKNOWN_UTIL_PCT, "unavailable"


def _per_dispatch_roofline(
    dispatches: "tuple[tuple[dict[str, float], int], ...]",
    dtype: str | None,
    arch: str,
) -> "dict[str, float | None] | None":
    """Use median per-dispatch rates for direct counter profiles."""
    bws: list[float] = []
    tfs: list[float] = []
    ai_hbm: list[float] = []
    ai_l2: list[float] = []
    ai_l1: list[float] = []
    valid_duration = False
    for counters, dur_ns in dispatches:
        if dur_ns <= 0 or not math.isfinite(dur_ns):
            continue
        valid_duration = True
        dur_s = dur_ns / 1e9
        flops = compute_mfma_flops(counters, dtype)
        hbm = compute_hbm_bytes(counters, arch)
        l2 = compute_l2_bytes(counters, arch)
        l1 = compute_l1_bytes(counters, arch)
        if hbm is not None:
            bws.append(hbm / dur_s)
        if flops is not None:
            tfs.append(flops / dur_s / 1e12)
        if flops is not None and hbm is not None and hbm > 0:
            ai_hbm.append(flops / hbm)
        if flops is not None and l2 is not None and l2 > 0:
            ai_l2.append(flops / l2)
        if flops is not None and l1 is not None and l1 > 0:
            ai_l1.append(flops / l1)
    if not valid_duration:
        return None
    return {
        "achieved_bw": statistics.median(bws) if bws else None,
        "achieved_tflops": statistics.median(tfs) if tfs else None,
        "ai_hbm": statistics.median(ai_hbm) if ai_hbm else None,
        "ai_l2": statistics.median(ai_l2) if ai_l2 else None,
        "ai_l1": statistics.median(ai_l1) if ai_l1 else None,
    }


def roofline_metrics(
    name: str,
    dtype: str | None,
    tflops: float | None,
    tbps: float | None,
    mfma_roof: float | None,
    hbm_roof: float | None,
    *,
    work: float | None,
    traffic: float | None,
) -> tuple[float, float, str, list[str]]:
    """Evaluate aggregate rates against the measured reference peaks."""
    from profilelens.profile.bottleneck import classify_bottleneck

    if is_collective_kernel(name):
        return UNKNOWN_UTIL_PCT, UNKNOWN_UTIL_PCT, "COLLECTIVE", []
    compute = (100.0 * tflops / mfma_roof if dtype and dtype != UNKNOWN_DTYPE
               and tflops is not None and mfma_roof and mfma_roof > 0 else UNKNOWN_UTIL_PCT)
    memory = (100.0 * tbps / hbm_roof if tbps is not None and hbm_roof and hbm_roof > 0
              else UNKNOWN_UTIL_PCT)
    category = classify_bottleneck(compute, memory) if work and traffic else "UNKNOWN"
    warnings = []
    if memory > 100.0:
        warnings.append(
            f"HBM bandwidth {tbps:.2f} TB/s is {memory:.1f}% of the reference peak "
            f"{hbm_roof:.2f} TB/s: this reference cannot establish memory headroom for this row."
        )
    if compute > 100.0:
        warnings.append(
            f"Matrix throughput {tflops:.0f} TFLOP/s is {compute:.1f}% of the {dtype} "
            f"reference peak {mfma_roof:.0f} TFLOP/s: the compute ceiling or the dtype is wrong."
        )
    return compute, memory, category, warnings


def compute_kernel_metrics(
    kernel: AggregatedKernel,
    roofline_peaks: RooflinePeaks | None,
    dtype: str | None,
    gpu_info: Any = None,
    dtype_source: str = "global",
    dtype_evidence: str = "",
    mfma_roof_weights: dict[str, float] | None = None,
    *, missing_families: tuple[str, ...] = (),
    original_trace: KernelContext | None = None,
    timing_issue: str | None = None,
) -> KernelProfile:
    """Use original trace time for two-pass rates and counter timing only for direct profiles."""
    c = kernel.avg_counters
    has_counter_data = bool(c)
    direct = original_trace is None and timing_issue is None
    if direct:
        avg_us = kernel.avg_duration_ns / 1000.0
        total_us = kernel.total_duration_ns / 1000.0
        count = kernel.dispatch_count
        duration_samples_us = tuple(
            duration_ns / 1000.0 for _, duration_ns in kernel.dispatches
            if math.isfinite(duration_ns) and duration_ns > 0
        )
    elif original_trace is not None:
        avg_us = original_trace.avg_us if original_trace.dispatch_count else None
        total_us = original_trace.total_ms * 1000.0
        count = original_trace.dispatch_count
        duration_samples_us = original_trace.duration_samples_us
    else:
        avg_us = total_us = None
        count = None
        duration_samples_us = ()
    dur_s = avg_us / 1e6 if not timing_issue and avg_us and avg_us > 0 else None

    wave_size = getattr(gpu_info, "wave_size", 0) if gpu_info else 0
    arch = getattr(gpu_info, "arch", "") if gpu_info else ""
    mfma_families = compute_mfma_flops_by_family(c)
    mfma_flops = sum(mfma_families.values()) if mfma_families and not missing_families else None
    mfma_fractions = ({family: operations / mfma_flops
                       for family, operations in mfma_families.items()}
                      if mfma_flops is not None and mfma_flops > 0 else {})
    valu_lane_instructions = compute_valu_lane_instructions(c, wave_size)
    valu_flops = None
    total_flops = mfma_flops

    hbm_components, hbm_source = _hbm_traffic(c, arch)
    hbm_bytes = sum(hbm_components.values()) if hbm_components else None
    l2_bytes = compute_l2_bytes(c, arch)
    l1_bytes = compute_l1_bytes(c, arch)
    l2_bytes_source = _cache_bytes_source(
        c,
        ("L2_BYTES", "L2Bytes"),
        ("TCP_TCC_READ_REQ_sum", "TCP_TCC_WRITE_REQ_sum"),
        arch,
    )
    l1_bytes_source = _cache_bytes_source(
        c,
        ("L1_BYTES", "L1Bytes"),
        ("TCP_TOTAL_CACHE_ACCESSES_sum",),
        arch,
    )

    ai_hbm = _ratio(total_flops, hbm_bytes)
    ai_l2 = _ratio(total_flops, l2_bytes)
    ai_l1 = _ratio(total_flops, l1_bytes)

    achieved_bw = _ratio(hbm_bytes, dur_s)
    achieved_tflops = _ratio(_ratio(total_flops, dur_s), 1e12)
    achieved_bw_tbps = _ratio(achieved_bw, 1e12)

    _pd = _per_dispatch_roofline(kernel.dispatches, dtype, arch) if direct else None
    if _pd is not None:
        ai_hbm = _pd["ai_hbm"]
        ai_l2 = _pd["ai_l2"]
        ai_l1 = _pd["ai_l1"]
        achieved_bw = _pd["achieved_bw"]
        achieved_tflops = _pd["achieved_tflops"]
        achieved_bw_tbps = _ratio(achieved_bw, 1e12)

    if missing_families:
        # Missing matrix families invalidate FLOP totals but leave bandwidth usable.
        ai_hbm = ai_l2 = ai_l1 = achieved_tflops = None
        if not dtype_evidence and dtype and dtype != UNKNOWN_DTYPE:
            dtype_evidence = f"{dtype}/{dtype_source}"
        dtype = UNKNOWN_DTYPE
        dtype_source = "partial_matrix_coverage"
        mfma_roof_weights = None

    peak_bw = roofline_peaks.peak_bw_tbps.get("hbm", 0.0) if roofline_peaks else 0.0
    peak_tflops = (roofline_peaks.peak_compute_tflops.get("mfma", 0.0)
                   if roofline_peaks and dtype and dtype != UNKNOWN_DTYPE else 0.0)
    mfma_util, bw_util, bottleneck, calibration_warnings = roofline_metrics(
        kernel.kernel_name, dtype, achieved_tflops, achieved_bw_tbps, peak_tflops, peak_bw,
        work=mfma_flops, traffic=hbm_bytes,
    )

    valu_busy_pct = c.get("VALUBusy", UNKNOWN_UTIL_PCT)
    valu_lane_utilization_pct = c.get("VALUUtilization", UNKNOWN_UTIL_PCT)
    # Wait and wave counters share quad-cycle units (config.yaml lines 6753, 7256).
    wave_cycles = c.get("SQ_WAVE_CYCLES", 0.0)
    occupancy = c.get("OccupancyPercent", UNKNOWN_UTIL_PCT)

    l1_hit, l1_hit_source = compute_l1_hit_rate(c)
    l2_hit, l2_hit_source = compute_l2_hit_rate(c)

    def wait_pct(counter: str) -> float:
        return _bounded_pct(c[counter], wave_cycles) if counter in c else UNKNOWN_UTIL_PCT

    stall_issue = wait_pct("SQ_WAIT_INST_ANY")
    stall_vmem = wait_pct("SQ_WAIT_INST_VMEM")
    stall_lds = wait_pct("SQ_WAIT_INST_LDS")
    dominant_stall = "N/A"

    if stall_vmem >= 0 and stall_lds >= 0:
        stall_source = "vmem_lds"
        dominant_stall = "VMEM" if stall_vmem >= stall_lds else "LDS"
    elif stall_issue >= 0:
        stall_source = "total_issue_lds" if stall_lds >= 0 else "total_issue"
        dominant_stall = "Issue wait"
    elif stall_lds >= 0:
        stall_source = "lds_only"
        dominant_stall = "LDS"
    else:
        stall_source = "unavailable"

    classification_basis = "mfma_and_memory" if bottleneck not in ("UNKNOWN", "COLLECTIVE") else None
    rate_source = None
    if has_counter_data and (dur_s or (direct and duration_samples_us)):
        rate_source = "counter_run" if direct else "original_trace"
    return KernelProfile(
        kernel_name=original_trace.kernel_name if original_trace else kernel.kernel_name,
        dispatch_count=count,
        avg_duration_us=avg_us,
        total_duration_us=total_us,
        counter_dispatch_count=len(kernel.dispatches) or (kernel.dispatch_count if has_counter_data else 0),
        timing_issue=timing_issue,
        detected_dtype=dtype or "mixed",
        mfma_flops=mfma_flops,
        valu_flops=valu_flops,
        total_flops=total_flops,
        hbm_bytes=hbm_bytes,
        l2_bytes=l2_bytes,
        l1_bytes=l1_bytes,
        ai_hbm=ai_hbm,
        ai_l2=ai_l2,
        ai_l1=ai_l1,
        achieved_bw_tbps=achieved_bw_tbps,
        achieved_tflops=achieved_tflops,
        mfma_util_pct=mfma_util,
        bw_util_pct=bw_util,
        occupancy_pct=occupancy,
        l1_hit_rate_pct=l1_hit,
        l2_hit_rate_pct=l2_hit,
        bottleneck=bottleneck,
        l1_hit_rate_source=l1_hit_source,
        l2_hit_rate_source=l2_hit_source,
        l1_bytes_source=l1_bytes_source,
        l2_bytes_source=l2_bytes_source,
        valu_busy_pct=valu_busy_pct,
        valu_lane_utilization_pct=valu_lane_utilization_pct,
        valu_lane_instructions=valu_lane_instructions,
        mfma_counter_families=tuple(name for name in MFMA_FLOAT_COUNTERS if name in c),
        hbm_bytes_source=hbm_source,
        stall_issue_pct=stall_issue,
        stall_vmem_pct=stall_vmem,
        stall_lds_pct=stall_lds,
        stall_source=stall_source,
        dominant_stall=dominant_stall,
        raw_counters=dict(c),
        dtype_source=dtype_source,
        rate_timing_source=rate_source,
        classification_basis=classification_basis,
        bw_util_exceeds_reference=bw_util > 100.0,
        shape_sig=kernel.shape_sig,
        variant_label=getattr(kernel, "variant_label", ""),
        median_duration_us=(statistics.median(duration_samples_us)
                            if duration_samples_us else None),
        duration_samples_us=duration_samples_us,
        mfma_flops_by_family=mfma_families,
        mfma_fraction_by_family=mfma_fractions,
        hbm_bytes_by_kind=hbm_components,
        dtype_evidence=dtype_evidence,
        missing_families=tuple(missing_families),
        mfma_roof_tflops=peak_tflops if peak_tflops > 0 else None,
        mfma_roof_weights=dict(mfma_roof_weights or {}),
        calibration_warnings=tuple(calibration_warnings),
    )
