# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Build single-pass counter plans from runtime ROCprofiler-SDK capabilities."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from profilelens.profile.dtype_detect import mfma_counter_for_dtype

CompatibilityCheck = Callable[[tuple[str, ...]], tuple[bool, str]]

# All three 32-byte events are required for complete DRAM traffic.
DRAM_REQUEST_BYTE_COUNTERS = (
    "TCC_EA0_RDREQ_DRAM_32B_sum",
    "TCC_EA0_WRREQ_WRITE_DRAM_32B_sum",
    "TCC_EA0_WRREQ_ATOMIC_DRAM_32B_sum",
)

# gfx942 has four TCC slots. FETCH_SIZE and WRITE_SIZE need five, so use the metrics.py calibration.
DRAM_REQUEST_COUNT_COUNTERS = (
    "TCC_EA0_RDREQ_DRAM_sum",
    "TCC_EA0_WRREQ_DRAM_sum",
)


@dataclass(frozen=True)
class CounterSet:
    name: str
    counters: tuple[str, ...]


@dataclass(frozen=True)
class CounterGroup:
    """The counters for one signal must fit together."""

    name: str
    counters: tuple[str, ...]
    priority: int
    signal: str = ""


_BASE_GROUPS = (
    CounterGroup("gui_activity", ("GRBM_GUI_ACTIVE",), priority=80),
    CounterGroup(
        "valu_lane_instructions",
        ("SQ_INSTS_VALU",),
        priority=20,
    ),
    CounterGroup(
        "valu_busy",
        ("VALUBusy",),
        priority=80,
    ),
    CounterGroup(
        "occupancy",
        ("OccupancyPercent",),
        priority=85,
    ),
    CounterGroup(
        "wave_cycles",
        ("SQ_WAVE_CYCLES",),
        priority=75,
    ),
    CounterGroup(
        "valu_lane_utilization",
        ("VALUUtilization",),
        priority=60,
    ),
)


_DIAGNOSTIC_GROUPS = (
    CounterGroup(
        "l1_hit_rate_direct",
        ("TCP_TOTAL_CACHE_ACCESSES_sum", "TCP_CACHE_MISS"),
        priority=70,
        signal="l1_hit_rate",
    ),
    CounterGroup(
        "l1_hit_rate_exact",
        (
            "TCP_TOTAL_CACHE_ACCESSES_sum",
            "TCP_TCC_READ_REQ_sum",
            "TCP_TCC_WRITE_REQ_sum",
            "TCP_TCC_ATOMIC_WITH_RET_REQ_sum",
            "TCP_TCC_ATOMIC_WITHOUT_RET_REQ_sum",
        ),
        priority=65,
        signal="l1_hit_rate",
    ),
    CounterGroup(
        "l2_hit_rate_sdk",
        ("L2CacheHit",),
        priority=65,
        signal="l2_hit_rate",
    ),
    CounterGroup(
        "l2_hit_rate_raw",
        ("TCC_HIT_sum", "TCC_MISS_sum"),
        priority=64,
        signal="l2_hit_rate",
    ),
    CounterGroup(
        "l1_hit_rate_estimated",
        (
            "TCP_TOTAL_CACHE_ACCESSES_sum",
            "TCP_TCC_READ_REQ_sum",
            "TCP_TCC_WRITE_REQ_sum",
            "TCP_TCC_ATOMIC_WITH_RET_REQ_sum",
        ),
        priority=60,
        signal="l1_hit_rate",
    ),
    CounterGroup(
        "l2_hit_rate_estimated",
        (
            "TCP_TCC_READ_REQ_sum",
            "TCP_TCC_WRITE_REQ_sum",
            "TCP_TCC_ATOMIC_WITH_RET_REQ_sum",
            "TCC_EA0_RDREQ_sum",
            "TCC_EA0_WRREQ_sum",
        ),
        priority=60,
        signal="l2_hit_rate",
    ),
    # Wait percentages require wave cycles in the same pass.
    CounterGroup("issue_wait", ("SQ_WAVE_CYCLES", "SQ_WAIT_INST_ANY"), priority=55),
    CounterGroup("lds_wait", ("SQ_WAVE_CYCLES", "SQ_WAIT_INST_LDS"), priority=54),
    CounterGroup("vmem_wait", ("SQ_WAVE_CYCLES", "SQ_WAIT_INST_VMEM"), priority=53),
)


def captured_diagnostics(counters: Iterable[str]) -> set[str]:
    """A complete group may still have a zero denominator."""
    captured = set(counters)
    return {group.signal or group.name for group in _DIAGNOSTIC_GROUPS if captured.issuperset(group.counters)}


def _matrix_groups(dtypes: Iterable[str]) -> tuple[CounterGroup, ...]:
    """Preserve target order when deduplicating matrix families."""
    names = dict.fromkeys(mfma_counter_for_dtype(dtype) for dtype in dtypes)
    return tuple(CounterGroup(f"mfma_{name.rsplit('_', 1)[-1].lower()}", (name,), 95)
                 for name in names if name)


def _flatten_groups(groups: Iterable[CounterGroup]) -> tuple[str, ...]:
    counters: dict[str, None] = {}
    for group in groups:
        for counter in group.counters:
            counters[counter] = None
    return tuple(counters)


def _traffic_sources(gpu_arch: str | None, available: frozenset[str]):
    """Use only complete counter groups with a known byte conversion."""
    from profilelens.profile.metrics import calibrated_dram_requests

    sources = [DRAM_REQUEST_BYTE_COUNTERS, ("FETCH_SIZE", "WRITE_SIZE"), ("FetchSize", "WriteSize")]
    if calibrated_dram_requests(gpu_arch):
        sources.append(DRAM_REQUEST_COUNT_COUNTERS)
    for source in sources:
        if available.issuperset(source):
            yield CounterGroup("hbm_traffic", source, 100)


def _extend(selected, candidates, available, compatibility: CompatibilityCheck | None = None, log=None):
    signals = set()
    for group in candidates:
        if group.signal and group.signal in signals:
            continue
        if not available.issuperset(group.counters):
            continue
        if compatibility is not None:
            supported, reason = compatibility(_flatten_groups([*selected, group]))
            if not supported:
                if log:
                    log(f"Skipping {group.name}: {reason}")
                continue
        selected.append(group)
        if group.signal:
            signals.add(group.signal)


def explicit_counters(counters: Iterable[str] | None) -> tuple[str, ...] | None:
    """Only an omitted list delegates counter selection to the planner."""
    if counters is None:
        return None
    if isinstance(counters, (str, bytes)):
        raise ValueError("custom_counters must be a sequence of counter names")
    names = tuple(counters)
    if not names or any(not isinstance(name, str) or not name.strip() or name.strip().startswith("-")
                        for name in names):
        raise ValueError("Expected a nonempty list of valid counter names")
    return tuple(dict.fromkeys(name.strip() for name in names))


def select_counter_set(
    dtype: str | None,
    observed_dtypes: set[str] | tuple[str, ...] | list[str] | None = None,
    *,
    available_counters: frozenset[str],
    compatibility: CompatibilityCheck,
    log=None,
    gpu_arch: str | None = None,
    allow_partial: bool = False,
) -> CounterSet:
    """Try all traffic sources before allowing partial matrix coverage in one pass."""
    dtypes = observed_dtypes or ()
    matrix = _matrix_groups(sorted(dtypes) if isinstance(dtypes, set) else dtypes)
    if not matrix and dtype:
        matrix = _matrix_groups((dtype,))
    if not matrix:
        # With no dtype evidence, probe candidate families without requiring full coverage.
        matrix = _matrix_groups(("BF16", "FP16", "FP8", "F6F4"))
        allow_partial = True
    activity = CounterGroup("runtime_cycles", ("GRBM_COUNT",), 100)
    if not available_counters.issuperset(activity.counters):
        raise RuntimeError("required GRBM_COUNT is unavailable")

    diagnostics = sorted((*_BASE_GROUPS, *_DIAGNOSTIC_GROUPS), key=lambda group: -group.priority)
    feasible = []
    for traffic in _traffic_sources(gpu_arch, available_counters):
        base = [activity, traffic]
        all_families = _flatten_groups([*base, *matrix])
        if available_counters.issuperset(all_families):
            # Reserve matrix coverage before filling remaining slots with diagnostics.
            proposal = [*base, *matrix]
            _extend(proposal, diagnostics, available_counters)
            if compatibility(_flatten_groups(proposal))[0]:
                selected = proposal
                diagnostics = ()
                break
            if compatibility(all_families)[0]:
                selected = [*base, *matrix]
                break
        if compatibility(_flatten_groups(base))[0]:
            feasible.append(base)
    else:
        if not feasible:
            raise RuntimeError("No complete HBM traffic source fits one pass with GRBM_COUNT")
        if not allow_partial:
            raise RuntimeError("The requested matrix counters cannot be collected together with HBM traffic: "
                               + ", ".join(_flatten_groups(matrix)))
        # Prefer higher-ranked targets, breaking ties in favor of direct byte measurements.
        for groups in feasible:
            _extend(groups, matrix, available_counters, compatibility)
        selected = max(feasible, key=lambda groups: tuple(group in groups for group in matrix))
        if log:
            for group in matrix:
                if group not in selected:
                    log(f"No common one-pass slot for {group.counters[0]}")

    _extend(selected, diagnostics, available_counters, compatibility, log)
    return CounterSet("runtime_" + "_".join(group.name for group in selected), _flatten_groups(selected))
