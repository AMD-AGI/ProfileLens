# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared measurement preparation for workload replay and external capture."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache

from rich.console import Console

from profilelens.dtypes import RooflinePeaks
from profilelens.profile.counter_sets import CounterSet
from profilelens.profile.dtype_detect import (
    UNKNOWN_DTYPE,
    counter_dtype_coverage,
    mfma_counter_for_dtype,
    mfma_families_collected,
    normalize_counter_dtype_hints,
)
from profilelens.profile.rocprofv3 import GpuInfo


def target_dtype_hints(scope: str, rows: tuple[dict, ...], selected: list[str], worker: dict) -> dict:
    """Collect candidate counter families and their sources for each selected kernel."""
    from profilelens.profile.dtype_detect import normalize_compute_dtype, symbol_dtype_hints

    trace = {name: [] for name in selected}
    for row in rows:
        name = row.get("kernel")
        if name not in trace:
            continue
        for kind in row.get("input_types") or ():
            hint = normalize_compute_dtype(kind)
            if hint and hint not in trace[name]:
                trace[name].append(hint)

    by_kernel, sources = {}, {}
    for name in selected:
        hooks = worker.get(name, [])
        observed = list(dict.fromkeys([*hooks, *trace[name]]))
        extra = symbol_dtype_hints(name, observed)
        by_kernel[name] = [dt for dt in [*observed, *extra] if mfma_counter_for_dtype(dt)]
        sources[name] = {"worker": hooks, "trace": trace[name], "symbol": extra}

    # Prioritize observed operand types over symbol hints.
    hints = list(dict.fromkeys(dt for keys in (("worker", "trace"), ("symbol",))
                               for name in selected for key in keys for dt in sources[name][key]
                               if mfma_counter_for_dtype(dt)))
    return {"hints": hints, "by_scope": {scope: hints}, "by_kernel": by_kernel,
            "sources": sources, "unresolved": [name for name, types in by_kernel.items() if not types]}


def missing_families(required: Iterable[str], counters: Iterable[str]) -> tuple[str, ...]:
    return tuple(dt for dt in required if (name := mfma_counter_for_dtype(dt)) and name not in counters)


@dataclass(frozen=True)
class CounterPlan:
    counter_set: CounterSet
    dtype_hints: tuple[str, ...]
    dtype_coverage: tuple[str, ...]
    reference_dtypes: tuple[str, ...] = ()
    selection: str = "automatic"
    selection_note: str = ""


def prepare_counter_plan(
    profiler: str,
    *,
    observed_dtypes: Iterable[str] = (),
    counter_dtype_hints: Iterable[str] = (),
    custom_counters: Iterable[str] | None = None,
    device_index: int = 0,
    log: Callable[[str], None] | None = None,
    gpu_arch: str | None = None,
    allow_partial: bool = False,
) -> CounterPlan:
    """Query one representative device for a homogeneous workload."""
    from profilelens.profile.counter_sets import explicit_counters, select_counter_set
    from profilelens.profile.rocprofv3 import counter_set_supported, list_available_counters

    names = explicit_counters(custom_counters)
    hints = tuple(normalize_counter_dtype_hints(list(counter_dtype_hints)))
    coverage = tuple(counter_dtype_coverage(list(observed_dtypes), hints))
    available = list_available_counters(profiler, device_index=device_index)

    @lru_cache(maxsize=None)
    def compatibility(counters: tuple[str, ...]) -> tuple[bool, str]:
        return counter_set_supported(profiler, counters, device_index=device_index)

    if names is not None:
        missing = sorted(set(names) - available)
        if missing:
            raise RuntimeError(
                "counters unavailable on this GPU: " + ", ".join(missing)
            )
        cset = CounterSet("custom", names)
        supported, detail = compatibility(cset.counters)
        if not supported:
            raise RuntimeError("custom counter set cannot be collected in one pass: " + detail)
        return CounterPlan(cset, hints, (), coverage, selection="custom")

    cset = select_counter_set(
        None, list(coverage), available_counters=available, compatibility=compatibility,
        log=log, gpu_arch=gpu_arch, allow_partial=allow_partial,
    )
    measured = tuple(dt for dt in coverage if mfma_counter_for_dtype(dt) in cset.counters)
    if not coverage:
        measured = mfma_families_collected(dict.fromkeys(cset.counters, 0.0))
    missing = [dt for dt in coverage if dt not in measured]
    note = "No one-pass matrix coverage for " + ", ".join(missing) if missing else ""
    return CounterPlan(cset, hints, measured, measured, selection="automatic", selection_note=note)


@dataclass(frozen=True)
class PreparedRoofline:
    csv_path: str
    peaks: RooflinePeaks
    peaks_by_dtype: dict[str, RooflinePeaks]


def prepare_roofline(
    gpu: GpuInfo,
    *,
    counter_plan: CounterPlan,
    observed_dtypes: Iterable[str] = (),
    summary_dtype: str = UNKNOWN_DTYPE,
    cache_dir: str | None = None,
    refresh: bool = False,
    device_index: int = 0,
    console: Console | None = None,
) -> PreparedRoofline:
    """Load the AMD reference peaks for the selected matrix families."""
    from profilelens.config import load_config
    from profilelens.profile.roofline import (
        build_roofline_peaks_multi,
        roof_dtypes_for_counters,
    )
    from profilelens.profile.roofline_bench import run_roofline_benchmark

    result_path = run_roofline_benchmark(
        cache_dir or load_config().profiling.roofline_cache_dir,
        gpu.model, console=console, force=refresh, device_index=device_index,
    )
    reference_dtypes = list(dict.fromkeys([
        *(dt for dt in observed_dtypes if dt != UNKNOWN_DTYPE),
        *counter_plan.dtype_hints,
        *(counter_plan.reference_dtypes or counter_plan.dtype_coverage),
        *roof_dtypes_for_counters(counter_plan.counter_set.counters),
    ]))
    peaks = build_roofline_peaks_multi(
        result_path, gpu.model, list(dict.fromkeys([summary_dtype, *reference_dtypes])),
        device_index=device_index,
    )
    return PreparedRoofline(str(result_path), peaks[summary_dtype],
                            {dt: peaks[dt] for dt in reference_dtypes if dt in peaks})
