# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Plan, run and analyze standalone counter collection."""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Console

from profilelens.dtypes import KernelProfile, ProfilingResult, QueryResult
from profilelens.profile.kernel_context import trace_timings
from profilelens.profile.kernel_names import (
    add_canonical_aliases,
    boundary_kernel_name,
    lookup_kernel,
    replay_key,
)

if TYPE_CHECKING:
    from profilelens.profile.rocprofv3 import GpuInfo
    from profilelens.profile.planning import CounterPlan, PreparedRoofline


def _raise_if_namespace_mismatch(dispatched: set[str], kernel_names: tuple[str, ...]) -> None:
    if not dispatched or not kernel_names:
        return

    wanted = {boundary_kernel_name(n) for n in kernel_names}
    if wanted & {boundary_kernel_name(n) for n in dispatched}:
        return

    want, saw, best = kernel_names[0], sorted(dispatched)[0], -1
    for w in kernel_names:
        cw = boundary_kernel_name(w)
        for d in dispatched:
            common = len(os.path.commonprefix([cw, boundary_kernel_name(d)]))
            if common > best:
                want, saw, best = w, d, common

    raise RuntimeError(
        f"rocprofv3 dispatched {len(dispatched)} kernels but --kernel-include-regex "
        f"matched none of the {len(kernel_names)} requested, so no hardware counters "
        f"were collected. Phase 1 and Phase 2 disagree on kernel naming.\n"
        f"  Phase 1 (trace) wants:   {want[:140]}\n"
        f"  Phase 2 (rocprofv3) saw: {saw[:140]}\n"
        f"  (longest shared prefix: {best} chars)\n"
        f"If these differ only by decoration, profilelens.profile.kernel_names needs "
        f"to learn the new spelling."
    )


def extract_top_k_from_results(
    results: list[QueryResult],
    top_k: int = 10,
) -> list[str]:
    for r in results:
        if r.label == "Aggregate Time per Kernel Name" and r.rows:
            return [row["name"] for row in r.rows[:top_k] if row.get("name")]
    return []


def _merge_aggregate_rows(per_rank_rows: list[tuple[Any, ...]]) -> tuple[dict, ...]:
    from profilelens.trace.queries import pool_symbols

    totals = pool_symbols(
        (row.get("name", ""), round((row.get("total_ms") or 0) * 1_000_000), row.get("count") or 0)
        for rows in per_rank_rows for row in rows or ()
    )
    return tuple({"name": name, "total_ms": ns / 1_000_000, "count": count,
                  "avg_ms": ns / (count * 1_000_000) if count else 0.0}
                 for name, ns, count, _ in totals)


def merge_rank_analyses(
    primary: list[QueryResult],
    extra_per_rank: list[tuple[int, list[QueryResult]]],
    *, primary_rank: int = 0, top_k: int = 20, keep_names: tuple[str, ...] = (),
) -> tuple[list[QueryResult], dict[str, Any]]:
    """Pool times and dispatches across workers and distinct cycles before selecting names."""
    aggregate = "Aggregate Time per Kernel Name"
    dispatch = "Kernel Dispatch Durations"
    grouped: dict[int, list[tuple[dict, ...]]] = {}
    durations = []
    for rank, results in [(primary_rank, primary), *extra_per_rank]:
        for result in results:
            if result.label == aggregate and result.rows:
                grouped.setdefault(rank, []).append(result.rows)
            elif result.label == dispatch:
                durations.append(result)

    per_rank = {rank: _merge_aggregate_rows(groups) for rank, groups in grouped.items()}
    pooled = _merge_aggregate_rows([rows for groups in grouped.values() for rows in groups])
    names = {rank: [row["name"] for row in rows[:top_k]] for rank, rows in per_rank.items()}
    keep = set(keep_names) | {row["name"] for row in pooled[:top_k]}
    for local in names.values():
        keep.update(local)

    replacements = {}
    if pooled:
        # Rank order can change, but per-rank dispatch counts must still match.
        counts = defaultdict(list)
        for rows in per_rank.values():
            for row in rows:
                counts[row["name"]].append(row["count"])
        for row in pooled:
            row["rank_counts"] = sorted(counts[row["name"]])
        replacements[aggregate] = QueryResult(
            sql="(merged across ranks)", label=aggregate, rows=pooled,
            columns=("name", "total_ms", "count", "avg_ms", "rank_counts"),
        )
    if durations:
        replacements[dispatch] = QueryResult(
            sql="(merged across ranks, top-K only)", label=dispatch,
            rows=tuple(row for result in durations for row in result.rows if row.get("name") in keep),
            columns=durations[0].columns,
        )
    merged = [replacements.pop(result.label, result) for result in primary]
    merged.extend(replacements.values())
    return merged, {
        "n_ranks": len(names), "ranks": sorted(names),
        "ep_asymmetric": len({frozenset(local) for local in names.values()}) > 1,
        "per_rank_topk": {str(rank): local for rank, local in sorted(names.items())},
    }


@dataclass
class RankTrace:
    """One worker's export of one active profiler interval."""

    path: Path
    rank: int | None = None
    tp: int | None = None
    ep: int | None = None
    trace_rank: int | None = None
    world_size: int | None = None
    pid: int | None = None
    region: str | None = None
    kernel_events: int = 0


def _recording(path: Path, pid: int, region: str) -> RankTrace:
    """Prefer the distributed rank over filename tags and use the exporting worker's PID."""
    import gzip

    tags = {tag: int(index) for tag, index in re.findall(r"(?:^|[._])(rank|tp|ep)(\d+)(?=[._]|$)", path.name)}
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rb") as stream:
            header = stream.read(4 << 20)
    except (OSError, EOFError) as exc:
        raise ValueError(f"Cannot read trace header {path}: {exc}") from exc
    match = re.search(rb'"distributedInfo"\s*:\s*(?=\{)', header)
    info = {}
    if match:
        try:
            info, _ = json.JSONDecoder().raw_decode(header[match.end():].decode("utf-8", "replace"))
        except ValueError as exc:
            raise ValueError(f"Invalid distributedInfo in {path}: {exc}") from exc
    rank, world = info.get("rank"), info.get("world_size")
    if ((world is not None and (type(world) is not int or world < 1))
            or (rank is not None and (type(rank) is not int or rank < 0 or (world is not None and rank >= world)))):
        raise ValueError(f"Invalid distributed rank {rank!r} or world size {world!r} in {path}")
    return RankTrace(path, pid=pid, region=region, rank=rank if rank is not None else tags.get("rank"),
                     tp=tags.get("tp"), ep=tags.get("ep"), trace_rank=rank, world_size=world)


def collect_recorded_traces(audit_dir: str | Path) -> list[RankTrace]:
    """Validate triggers and collect every worker's active intervals in one audit pass."""
    traces, files, owners = [], set(), set()
    started = False
    for audit in sorted(Path(audit_dir).glob("*.json")):
        try:
            data = json.loads(audit.read_bytes())
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read worker audit {audit}: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("region_paths"), dict):
            raise ValueError(f"Invalid worker audit {audit}: expected region_paths")
        pid = data.get("pid")
        if type(pid) is not int or pid <= 0:
            raise ValueError(f"Invalid worker PID in {audit}")
        for name in ("torch_profiler_start", "torch_cuda_profiler_start"):
            count = data.get(name, 0)
            if type(count) is not int or count < 0:
                raise ValueError(f"Invalid {name} count in {audit}")
            started |= count > 0
        for region, raw in data["region_paths"].items():
            if not re.fullmatch(r"pl_region_[0-9]+", region):
                raise ValueError(f"Invalid profiler region name {region!r} in {audit}")
            if not isinstance(raw, str) or not Path(raw).is_file():
                raise ValueError(f"{region} has no readable trace at {raw}")
            path = Path(raw)
            stat = path.stat()
            file_id = stat.st_dev, stat.st_ino
            if file_id in files:
                raise ValueError(f"Several recordings share {path}. Export each cycle to a distinct file.")
            files.add(file_id)
            trace = _recording(path, pid, region)
            worker = ("rank", trace.rank) if trace.rank is not None else ("pid", pid)
            if (worker, region) in owners:
                raise ValueError(f"Multiple exports for {worker[0]} {worker[1]} in {region}: {path}")
            owners.add((worker, region))
            traces.append(trace)
    if not started:
        raise ValueError(f"No torch.profiler trigger fired. Check the workload's start/stop calls and {audit_dir}.")
    if not traces:
        raise ValueError("Workload did not export a Chrome trace. Call export_chrome_trace or set on_trace_ready.")
    return traces


@dataclass
class KernelCV:
    """Variation in original dispatch durations for one kernel."""

    name: str
    count: int
    cv_pct: float
    mean_us: float
    min_us: float
    max_us: float
    high_cv: bool
    is_collective: bool = False


CV_THRESHOLD = 20.0


def _representative_ranges(
    counts: list[int],
    *,
    fractions: tuple[float, ...] = (0.12, 0.5, 0.88),
    width: int = 2,
    merge_rel: float = 0.18,
    max_ranges: int = 14,
) -> list[tuple[int, int]]:
    """Pick early/mid/late dispatch-index ranges covering every kernel."""
    counts = [c for c in counts if c and c > 2 * width]
    if not counts:
        return []
    pts: set[int] = {1}
    for c in counts:
        for f in fractions:
            pts.add(max(1, min(c - width, int(round(f * c)))))
    ordered = sorted(pts)
    kept: list[int] = []
    for p in ordered:
        if kept and (p - kept[-1]) <= merge_rel * max(p, 1):
            continue
        kept.append(p)
    while len(kept) > max_ranges:
        gaps = [(kept[i + 1] - kept[i], i) for i in range(1, len(kept) - 1)]
        if not gaps:
            kept = kept[:max_ranges]
            break
        kept.pop(min(gaps)[1])
    return [(p, p + width - 1) for p in kept]


def _compute_dispatch_sample(
    analysis_results: list[QueryResult],
    kernel_names: list[str],
    sample_n: int,
    console: Console,
) -> tuple[list[int] | None, dict[str, KernelCV]]:
    """Compute dispatch variability and optional sampling indices."""
    import math
    from profilelens.profile.metrics import is_collective_kernel

    agg = None
    dispatch_dur = None
    for r in analysis_results:
        if r.label == "Aggregate Time per Kernel Name" and r.rows:
            agg = r
        if r.label == "Kernel Dispatch Durations" and r.rows:
            dispatch_dur = r

    kernel_cv_map: dict[str, KernelCV] = {}

    if dispatch_dur and dispatch_dur.rows:
        dur_by_name: dict[str, list[float]] = defaultdict(list)
        name_set = set(kernel_names)
        for row in dispatch_dur.rows:
            name = row.get("name", "")
            if name in name_set:
                dur_by_name[name].append(row.get("dur", 0) / 1000.0)

        for name in kernel_names:
            is_coll = is_collective_kernel(name)
            durs = dur_by_name.get(name, [])
            if len(durs) < 2:
                kernel_cv_map[name] = KernelCV(
                    name=name, count=len(durs), cv_pct=0.0,
                    mean_us=durs[0] if durs else 0, min_us=durs[0] if durs else 0,
                    max_us=durs[0] if durs else 0, high_cv=False,
                    is_collective=is_coll,
                )
                continue
            mean = sum(durs) / len(durs)
            variance = sum((d - mean) ** 2 for d in durs) / (len(durs) - 1)
            std = math.sqrt(variance)
            cv = (std / mean * 100) if mean > 0 else 0

            kernel_cv_map[name] = KernelCV(
                name=name, count=len(durs), cv_pct=round(cv, 1),
                mean_us=round(mean, 2), min_us=round(min(durs), 2),
                max_us=round(max(durs), 2),
                high_cv=(cv >= CV_THRESHOLD and not is_coll),
                is_collective=is_coll,
            )

    # Report trace variability even when sampling is disabled.
    if sample_n <= 0 or not agg or not agg.rows:
        return None, kernel_cv_map
    name_to_count = {row["name"]: row.get("count", 0) for row in agg.rows if row.get("name")}
    window_names = [n for n in kernel_names if not is_collective_kernel(n)]
    if not window_names:
        window_names = kernel_names
    n_collectives = len(kernel_names) - len(window_names)

    min_dispatches = float("inf")
    total_dispatches = 0
    for name in window_names:
        count = name_to_count.get(name, 0)
        if count > 0:
            min_dispatches = min(min_dispatches, count)
            total_dispatches += count

    if min_dispatches <= sample_n * 2:
        console.print(f"  [dim]Dispatch sampling skipped: smallest kernel has only "
                       f"{min_dispatches} dispatches[/dim]")
        return None, kernel_cv_map

    window_counts = [name_to_count.get(n, 0) for n in window_names]
    ranges = _representative_ranges(window_counts, width=max(2, sample_n // 5))
    if not ranges:
        return None, kernel_cv_map
    iteration_ids = sorted({i for lo, hi in ranges for i in range(lo, hi + 1)})
    max_cv = max(
        (cv.cv_pct for cv in kernel_cv_map.values() if cv.cv_pct >= 0),
        default=0.0,
    )
    per_kernel = len(iteration_ids)
    console.print(
        f"  Dispatch sampling: per-kernel representative coverage — "
        f"{len(ranges)} ranges "
        f"{' '.join(f'[{lo}-{hi}]' for lo, hi in ranges)} "
        f"(~{per_kernel} samples/kernel, max kernel CV {max_cv:.1f}%)"
    )
    has_high_cv = False
    has_collective = False
    for name in kernel_names:
        count = name_to_count.get(name, 0)
        cv_info = kernel_cv_map.get(name)
        short = name[:45]
        cv_str = f"CV={cv_info.cv_pct:.1f}%" if cv_info else ""
        marker = ""
        if cv_info and cv_info.is_collective:
            marker = " [cyan](collective)[/cyan]"
            has_collective = True
        elif cv_info and cv_info.high_cv:
            marker = " [bold red]*[/bold red]"
            has_high_cv = True
        hit = sum(1 for i in iteration_ids if i <= count)
        console.print(f"    {short}: {count} total, {cv_str}{marker} -> ~{hit} samples")
    console.print(f"  Expected counter rows: ~{per_kernel * len(kernel_names) * 20} "
                   f"(vs ~{total_dispatches * 20} without sampling)")
    if has_high_cv:
        console.print(
            "  [yellow]* = high dispatch variance (CV > 20%). Input sizes may vary across dispatches.[/yellow]\n"
            "  [yellow]  For those kernels, consider: --sample-dispatches 0[/yellow]"
        )
    if has_collective:
        console.print(
            f"  [cyan]{n_collectives} collective/comm kernel(s) in top-K: their "
            "CV is sync-driven, not input-size-driven.[/cyan]\n"
            "  [cyan]  They do not drive the sample window and are reported "
            "separately (XGMI-bound, off-roofline).[/cyan]\n"
            "  [cyan]  For trustworthy collective counters use --sample-dispatches 0 "
            "(profile all, not a mid-window slice).[/cyan]"
        )

    return iteration_ids, kernel_cv_map


def _write_rank_breakdown(profiled, profile_output: str, console: Console) -> int:
    """Record per-rank counter coverage independently of original trace timings."""
    max_ranks = max((getattr(a, "n_ranks", 1) for a in profiled), default=1)
    if max_ranks <= 1:
        return max_ranks

    agents: set[str] = set()
    breakdown: dict[str, Any] = {}
    for a in profiled:
        ranks = getattr(a, "per_rank", ())
        for r in ranks:
            if r.agent_id:
                agents.add(r.agent_id)
        breakdown[a.kernel_name] = {
            "n_ranks": getattr(a, "n_ranks", 1),
            "per_rank": [
                {
                    "rank_key": r.rank_key,
                    "agent_id": r.agent_id,
                    "dispatch_count": r.dispatch_count,
                    "counted_dispatches": len(r.dispatches),
                }
                for r in ranks
            ],
        }

    out = Path(profile_output) / "phase2_rank_breakdown.json"
    try:
        out.write_text(json.dumps(
            {"n_ranks": max_ranks, "n_gpu_agents": len(agents),
             "agents": sorted(agents), "kernels": breakdown},
            indent=2,
        ))
    except OSError:
        pass

    console.print(f"  Counter coverage: {max_ranks} ranks across {len(agents)} GPU agents. See {out.name}")
    return max_ranks


def _warn_if_ranks_missing(profile_output: str, observed: int, console: Console) -> None:
    ranks_json = Path(profile_output).parent / "phase1_ranks.json"
    try:
        expected = int(json.loads(ranks_json.read_text()).get("n_ranks", 0))
    except (OSError, ValueError, TypeError):
        return
    if expected <= observed:
        return

    console.print(
        f"  [yellow]Rank coverage: Phase 2 collected counters for {observed} of "
        f"the {expected} ranks Phase 1 observed.[/yellow]\n"
        f"  [dim]A rank killed during server shutdown leaves its counters "
        f"unconverted in rocprofv3's staging directory (.rocprofv3/"
        f"*-counter_values.dat) instead of writing a *_counter_collection.csv. "
        f"Counters below describe the ranks that did exit cleanly; on an "
        f"expert-sharded model the missing ranks run different kernels, so treat "
        f"this as a partial view.[/dim]"
    )


@dataclass(frozen=True)
class _ProfilePlan:
    """Profiler and measurement settings fixed before launch."""

    profiler: str
    gpu: GpuInfo
    counters: CounterPlan
    roofline: PreparedRoofline | None
    output_dir: str
    kernel_names: tuple[str, ...]
    kernel_regex: str
    kernel_dtypes: dict[str, tuple[str, str]]
    detected_dtype: str
    observed_dtypes: tuple[str, ...]
    sample_dispatches: int
    iteration_ids: tuple[int, ...] | None
    kernel_cv: dict[str, KernelCV]
    kineto_collection: bool
    expected_regions: frozenset[str] | None
    region_contexts: dict[str, list[QueryResult]]
    requirements: dict[str, list[str]]
    graph_plan_dir: str | None

    @property
    def profile_output(self) -> str:
        return os.path.join(self.output_dir, "profile")


def _prepare_profile(
    kernel_names: list[str], *, dtype: str | None, observed_dtypes: list[str] | None,
    custom_counters: list[str] | None, counter_dtype_hints: list[str] | None,
    run_roofline: bool, refresh_roofline: bool, output_dir: str,
    sample_dispatches: int, analysis_results: list[QueryResult] | None, con: Console,
    cfg: dict[str, Any], per_kernel_dtype: dict[str, tuple[str, str]] | None,
) -> _ProfilePlan:
    """Select counters from operand evidence and the workload's GPU capabilities."""
    from profilelens.profile.counter_sets import explicit_counters
    from profilelens.profile.dtype_detect import (
        UNKNOWN_DTYPE, counter_dtype_coverage, normalize_counter_dtype_hints, operand_sources, summarize_operands,
    )
    from profilelens.profile.planning import prepare_counter_plan, prepare_roofline
    from profilelens.profile.rocprofv3 import build_kernel_regex, find_rocprofv3, gpu_info

    requested = explicit_counters(custom_counters)
    evidence = cfg.get("target_evidence") or {}
    requirements = evidence.get("by_kernel") or cfg.get("requirements")
    if per_kernel_dtype is None:
        sources = operand_sources(kernel_names)
        resolved_dtypes, detected = summarize_operands(sources)
        observed_dtypes = [*(observed_dtypes or ()), *detected]
        requirements = {name: list(kinds) for name, kinds in sources.items()}
    else:
        resolved_dtypes = dict(per_kernel_dtype)
        requirements = requirements or {name: [dt] for name, (dt, _) in resolved_dtypes.items()}
    pkd = add_canonical_aliases(dict(resolved_dtypes))
    observed_dtypes = list(dict.fromkeys([
        *(observed_dtypes or ()), *(dt for dt, _source in resolved_dtypes.values()),
    ]))
    unresolved = [name for name in kernel_names
                  if lookup_kernel(pkd, name, (UNKNOWN_DTYPE, "unresolved"))[0] == UNKNOWN_DTYPE]
    hints = normalize_counter_dtype_hints(counter_dtype_hints or [])
    coverage = counter_dtype_coverage(observed_dtypes, hints)
    if not coverage and dtype and dtype != UNKNOWN_DTYPE:
        # A workload dtype guides counter selection without identifying individual kernels.
        coverage = counter_dtype_coverage([dtype])
        observed_dtypes.extend(coverage)
    resolution = {"target_sources": evidence.get("sources", {}),
                  "kernels": {name: {"dtype": dt, "source": source}
                               for name, (dt, source) in resolved_dtypes.items()},
                  "unresolved_kernels": unresolved,
                  "caller_counter_dtype_hints": hints,
                  "automatic_counter_dtype_coverage": coverage if requested is None else [],
                  "explicit_counters": list(requested or ()),
                  "note": "Counter selection is measurement configuration, not evidence of a kernel's dtype. "
                          "Collected MFMA families may cover only part of its arithmetic."}
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    (Path(output_dir) / "dtype_resolution.json").write_text(json.dumps(resolution, indent=2) + "\n")
    if unresolved:
        selection = "explicit counters" if requested is not None else "automatic counter selection"
        con.print("Compute dtype unresolved for selected kernel(s): "
                  + ", ".join(unresolved) + ". Continuing with " + selection + ".",
                  style="yellow", markup=False)
        con.print("[yellow]Matrix counters can resolve ambiguous operands. Kernels that remain UNKNOWN "
                  "receive no dtype-specific compute ceiling. Use --dtypes to guide collection or "
                  "--counters for an explicit list.[/yellow]")
    if requested is not None and hints:
        con.print("[yellow]Explicit --counters take precedence over --dtypes for collection.[/yellow]")
    profiler = cfg.get("profiler") or find_rocprofv3(cfg.get("rocprofv3_path"))

    con.print("[bold]Step 1:[/bold] Reading workload GPU properties...")
    gpu = gpu_info(profiler)
    con.print(f"  {gpu.model} ({gpu.arch})")

    con.print("[bold]Step 2:[/bold] Selecting counter set...")
    counter_plan = prepare_counter_plan(
        profiler,
        observed_dtypes=observed_dtypes,
        counter_dtype_hints=hints,
        custom_counters=requested,
        gpu_arch=gpu.arch, allow_partial=bool(evidence),
        log=lambda m: con.print(f"  {m}", style="yellow", markup=False),
    )
    cset = counter_plan.counter_set
    if observed_dtypes:
        con.print(f"  Observed dtypes: {', '.join(observed_dtypes)}")
    con.print(f"  Counter set: {cset.name} ({len(cset.counters)} counters)")

    roofline = None
    if run_roofline:
        con.print("[bold]Step 3:[/bold] Roofline benchmark...")
        try:
            roofline = prepare_roofline(
                gpu, counter_plan=counter_plan, observed_dtypes=observed_dtypes,
                summary_dtype=UNKNOWN_DTYPE if unresolved else (dtype or UNKNOWN_DTYPE),
                cache_dir=cfg.get("roofline_cache_dir"), refresh=refresh_roofline, console=con,
            )
        except RuntimeError as exc:
            con.print(f"  [yellow]Roofline benchmark skipped: {exc}[/yellow]")
    else:
        con.print("[bold]Step 3:[/bold] Roofline benchmark [dim](skipped)[/dim]")

    if roofline:
        roofline_peaks = roofline.peaks
        peaks_by_dtype = roofline.peaks_by_dtype
        con.print(
            f"  HBM BW: {roofline_peaks.peak_bw_tbps.get('hbm', 0):.2f} TB/s, "
            f"MFMA: {roofline_peaks.peak_compute_tflops.get('mfma', 0):.1f} TFLOPS, "
            f"Ridge: {roofline_peaks.ridge_point} FLOP/byte"
        )
        if len(peaks_by_dtype) > 1:
            con.print(
                "  Per-dtype MFMA ceilings: "
                + ", ".join(
                    f"{dt} {p.peak_compute_tflops.get('mfma', 0):.0f} TFLOPS"
                    for dt, p in peaks_by_dtype.items()
                )
            )

    iteration_ids = None
    kernel_cv_map: dict[str, KernelCV] = {}
    if analysis_results:
        con.print("[bold]Step 3b:[/bold] Dispatch analysis...")
        iteration_ids, kernel_cv_map = _compute_dispatch_sample(
            analysis_results, kernel_names, sample_dispatches, con,
        )

    region_contexts = cfg.get("region_contexts") or {}
    regions = cfg.get("expected_regions") or region_contexts.keys()
    return _ProfilePlan(
        profiler=profiler, gpu=gpu, counters=counter_plan, roofline=roofline, output_dir=output_dir,
        kernel_names=tuple(kernel_names), kernel_regex=build_kernel_regex(kernel_names), kernel_dtypes=pkd,
        detected_dtype=UNKNOWN_DTYPE if unresolved else (dtype or UNKNOWN_DTYPE),
        observed_dtypes=tuple(observed_dtypes),
        sample_dispatches=sample_dispatches, iteration_ids=tuple(iteration_ids) if iteration_ids else None,
        kernel_cv=kernel_cv_map,
        kineto_collection=analysis_results is None and not region_contexts and cfg.get("kineto_collection", True),
        expected_regions=frozenset(regions) if regions else None,
        region_contexts=region_contexts,
        requirements=add_canonical_aliases(dict(requirements)), graph_plan_dir=cfg.get("graph_plan_dir"),
    )


def _collect_profile(
    plan: _ProfilePlan, user_command: list[str], *, con: Console,
    workload_timeout: float, workload_idle_timeout: float,
) -> float:
    """Run the original command once under the prepared profiler and return its elapsed seconds."""
    from profilelens.profile.rocprofv3 import run_profile as run_rocprofv3

    con.print("[bold]Step 4:[/bold] Profiling kernels...")
    started = time.monotonic()
    success, stderr = run_rocprofv3(
        plan.profiler, plan.profile_output, plan.counters.counter_set.counters, plan.kernel_regex,
        user_command, console=con, iteration_ids=list(plan.iteration_ids) if plan.iteration_ids else None,
        workload_timeout=workload_timeout, workload_idle_timeout=workload_idle_timeout,
        kineto_collection=plan.kineto_collection, graph_plan_dir=plan.graph_plan_dir,
    )
    duration = time.monotonic() - started
    if not success:
        con.print(f"[bold red]Profiling failed:[/bold red] {stderr[:500]}")
        raise RuntimeError(f"rocprofv3 failed: {stderr[:500]}")
    con.print(f"  Profiling completed in {duration:.1f}s")
    return duration


def _timed_rows(aggregates, queries, selected, *, trace_order: bool):
    """Compare dispatch populations by symbol without pairing individual launches."""
    if queries is None:
        for aggregate in aggregates:
            yield aggregate, None, None
        return

    trace = trace_timings(queries, samples_for=set(selected))
    by_symbol = {}
    for name, timing in trace.items():
        key = replay_key(name)
        by_symbol[key] = None if key in by_symbol else timing
    variants = Counter(replay_key(row.kernel_name) for row in aggregates)
    order = {replay_key(name): index for index, name in enumerate(trace if trace_order else selected)}

    def position(row):
        return (order.get(replay_key(row.kernel_name), len(order)), row.kernel_name, row.shape_sig, row.variant_sig)

    for row in sorted(aggregates, key=position):
        key = replay_key(row.kernel_name)
        timing = by_symbol.get(key)
        if not timing or not timing.dispatch_count or timing.avg_us <= 0:
            yield row, None, "Original trace timing unavailable or ambiguous"
        elif variants[key] > 1:
            yield row, None, "Multiple variants share the original symbol timing"
        else:
            # Per-rank counts include unsampled launches. The aggregate count averages ranks.
            counts = sorted(rank.dispatch_count for rank in row.per_rank) or [row.dispatch_count]
            replayed = sum(counts)
            issue = None
            if timing.dispatch_count != replayed:
                issue = f"Dispatch count differs (trace {timing.dispatch_count}, replay {replayed})"
            elif timing.rank_counts and timing.rank_counts != tuple(counts):
                issue = "Dispatch counts differ across ranks"
            yield row, timing, issue


def _finalize_profile(
    plan: _ProfilePlan, profiling_duration: float, *,
    analysis_results: list[QueryResult] | None, con: Console,
) -> ProfilingResult:
    """Read the collected dispatches and compute per-kernel and per-region metrics."""
    from profilelens.profile.dtype_detect import UNKNOWN_DTYPE, refine_dtype_with_measurement
    from profilelens.profile.metrics import compute_kernel_metrics
    from profilelens.profile.planning import missing_families
    from profilelens.profile.roofline import kernel_roofline_peaks
    from profilelens.profile import parser

    profile_output, gpu = plan.profile_output, plan.gpu
    roofline_peaks = plan.roofline.peaks if plan.roofline else None
    peaks_by_dtype = plan.roofline.peaks_by_dtype if plan.roofline else {}
    con.print("[bold]Step 5:[/bold] Computing metrics...")
    if plan.kineto_collection:
        aggregated, region_aggs = parser.parse_profile_views(profile_output, sample_iteration_ids=plan.iteration_ids)
    else:
        # Only closed replay ranges can contribute to either view.
        try:
            aggregated, region_aggs = parser.parse_standalone_regions(
                profile_output, sample_iteration_ids=plan.iteration_ids,
                kernel_names=plan.kernel_names, counters=plan.counters.counter_set.counters,
            )
        except ValueError as error:
            raise RuntimeError(f"Invalid counter regions: {error}") from error
        if plan.expected_regions is not None and plan.expected_regions != set(region_aggs):
            raise RuntimeError(
                f"Counter regions do not match the trace. Expected {sorted(plan.expected_regions)}, "
                f"found {sorted(region_aggs)}."
            )

    profiled = [a for a in aggregated if a.avg_counters]
    if not plan.kineto_collection:
        if not plan.iteration_ids:
            # Check the union because a kernel may appear in only one region.
            measured = {boundary_kernel_name(row.kernel_name) for row in profiled}
            missing = [name for name in plan.kernel_names if boundary_kernel_name(name) not in measured]
            if missing:
                raise RuntimeError("No counter measurements for selected kernels: " + ", ".join(missing))
        if not profiled:
            raise RuntimeError("No measured dispatches for the selected kernels in the replay regions")
    unprofiled_count = len(aggregated) - len(profiled)
    if not profiled:
        if plan.kernel_regex:
            _raise_if_namespace_mismatch({row.kernel_name for row in aggregated if row.kernel_name}, plan.kernel_names)
        profiled = aggregated
    con.print(
        f"  Parsed {len(profiled)} profiled kernels"
        + (f" ({unprofiled_count} without counters excluded)" if unprofiled_count else "")
    )

    _warn_if_ranks_missing(
        profile_output, _write_rank_breakdown(profiled, profile_output, con), con
    )

    def _profiles_from(aggs, queries, mismatched_cycles=()) -> list[KernelProfile]:
        out: list[KernelProfile] = []
        for agg, timing, issue in _timed_rows(aggs, queries, plan.kernel_names, trace_order=bool(plan.region_contexts)):
            name = agg.kernel_name
            if not issue and replay_key(name) in mismatched_cycles:
                issue = "Original and counter dispatch populations differ within a recording cycle"
            evidence = lookup_kernel(plan.kernel_dtypes, name, (UNKNOWN_DTYPE, "unresolved"))
            required = lookup_kernel(plan.requirements, name, ())
            missing = missing_families(required, agg.avg_counters)
            dtype, source, mix = refine_dtype_with_measurement(name, evidence, agg.avg_counters)
            if missing:
                dtype, source = evidence
                mix = {}
            peaks = kernel_roofline_peaks(dtype, mix, peaks_by_dtype, roofline_peaks)
            out.append(compute_kernel_metrics(
                agg, peaks, dtype, gpu_info=gpu, dtype_source=source, missing_families=missing,
                original_trace=timing, timing_issue=issue,
                dtype_evidence="/".join(evidence) if (dtype, source) != evidence else "",
                mfma_roof_weights=mix if dtype == "MIXED" else None,
            ))
        return out

    per_region_kernels: dict[str, tuple[KernelProfile, ...]] = {}
    if len(region_aggs) > 1:
        for rname, raggs in region_aggs.items():
            rprofiled = [a for a in raggs if a.avg_counters] or raggs
            context = plan.region_contexts.get(rname, [] if analysis_results is not None else None)
            per_region_kernels[rname] = tuple(_profiles_from(rprofiled, context))
        con.print(f"  Per-scenario regions detected: {', '.join(sorted(per_region_kernels))}")

    # Opposite count changes in different cycles can cancel in the pooled totals.
    mismatched = {replay_key(k.kernel_name) for rows in per_region_kernels.values()
                  for k in rows if plan.region_contexts and k.timing_issue}
    kernel_profiles = _profiles_from(profiled, analysis_results, mismatched)

    return ProfilingResult(
        gpu_arch=gpu.arch,
        gpu_model=gpu.model,
        detected_dtype=plan.detected_dtype,
        kernels=tuple(kernel_profiles),
        roofline_peaks=roofline_peaks,
        observed_dtypes=plan.observed_dtypes,
        peaks_by_dtype=peaks_by_dtype,
        per_region_kernels=per_region_kernels,
        counter_set_name=plan.counters.counter_set.name,
        counter_selection=plan.counters.selection,
        output_dir=plan.output_dir,
        profiling_duration_s=round(profiling_duration, 1),
        kernel_cv={name: {"cv_pct": cv.cv_pct, "mean_us": cv.mean_us,
                          "min_us": cv.min_us, "max_us": cv.max_us,
                          "high_cv": cv.high_cv, "count": cv.count,
                          "is_collective": cv.is_collective}
                   for name, cv in plan.kernel_cv.items()},
        sample_iteration_ids=plan.iteration_ids or (),
        sample_dispatches_per_kernel=plan.sample_dispatches,
        phase2_workload_s=round(profiling_duration, 1),
        counters_used=plan.counters.counter_set.counters,
        counter_dtype_hints=plan.counters.dtype_hints,
        counter_dtypes=plan.counters.dtype_coverage,
        unresolved_kernels=tuple(dict.fromkeys(kernel.kernel_name for kernel in kernel_profiles
                                                if kernel.detected_dtype == UNKNOWN_DTYPE)),
    )


def run_profile(
    kernel_names: list[str],
    user_command: list[str],
    dtype: str | None = None,
    *,
    custom_counters: list[str] | None = None,
    counter_dtype_hints: list[str] | None = None,
    run_roofline: bool = True,
    refresh_roofline: bool = False,
    output_dir: str = "./profilelens_run",
    sample_dispatches: int = 10,
    analysis_results: list[QueryResult] | None = None,
    console: Console | None = None,
    profiling_config: dict[str, Any] | None = None,
    per_kernel_dtype: dict[str, tuple[str, str]] | None = None,
    observed_dtypes: list[str] | None = None,
    workload_timeout: float = 0.0,
    workload_idle_timeout: float = 1800.0,
) -> ProfilingResult:
    """Prepare one standalone profile, collect the counters, then analyze the saved output."""
    con = console or Console()
    plan = _prepare_profile(
        kernel_names, dtype=dtype, observed_dtypes=observed_dtypes,
        custom_counters=custom_counters, counter_dtype_hints=counter_dtype_hints,
        run_roofline=run_roofline, refresh_roofline=refresh_roofline, output_dir=output_dir,
        sample_dispatches=sample_dispatches, analysis_results=analysis_results,
        con=con, cfg=profiling_config or {}, per_kernel_dtype=per_kernel_dtype,
    )
    duration = _collect_profile(
        plan, user_command, con=con, workload_timeout=workload_timeout, workload_idle_timeout=workload_idle_timeout,
    )
    return _finalize_profile(plan, duration, analysis_results=analysis_results, con=con)
