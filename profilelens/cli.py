# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ProfileLens CLI."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
import json
import math
import os
import sys
import time
from enum import Enum
from functools import wraps
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from profilelens import __version__
from profilelens.config import load_config
from profilelens.dtypes import QueryResult
from profilelens.trace.formatter import format_json, format_markdown, print_rich
from profilelens.trace.processor import TraceProc
from profilelens.trace.queries import get_default_queries, get_profiling_queries

app = typer.Typer(
    name="profilelens",
    help="GPU trace analysis and hardware-counter profiling with Perfetto SQL.",
    no_args_is_help=True,
)
console = Console()
stderr_console = Console(stderr=True)


class OutputFormat(str, Enum):
    rich = "rich"
    json = "json"
    markdown = "markdown"


def _input_errors(function):
    """Report invalid inputs without a traceback."""

    @wraps(function)
    def checked(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (ValueError, OSError) as exc:
            stderr_console.print(f"Error: {exc}", style="bold red", markup=False, soft_wrap=True)
            raise typer.Exit(1) from exc

    return checked


def _read_json(path: Path, schema: str):
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{path}: invalid {schema} JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc


def _validate_trace(path: str, *, strict: bool = True) -> TraceProc:
    p = Path(path)
    if not p.exists():
        console.print(f"[bold red]Error:[/] trace file not found: {path}")
        raise typer.Exit(1)
    try:
        return TraceProc(str(p), strict_gzip=strict)
    except Exception as exc:
        console.print(f"[bold red]Error:[/] failed to open trace: {exc}")
        raise typer.Exit(1) from exc


def _run_queries(lens: TraceProc, queries):
    for query in queries:
        started = time.monotonic()
        result, _ = lens.query(query.sql, label=query.label)
        elapsed = time.monotonic() - started
        error = f" ERROR: {result.error}" if result.error else ""
        console.print(f"    {query.label}: {len(result.rows or ())} rows ({elapsed:.1f}s){error}",
                      style="dim", markup=False)
        yield query, result


def _run_prebuilt(lens: TraceProc) -> list[QueryResult]:
    from profilelens.trace.queries import build_category_summary, build_cpu_op_gpu_time, build_shape_breakdowns

    visible_results = []
    internal = {}
    for query, result in _run_queries(lens, get_default_queries()):
        if not query.internal:
            visible_results.append(result)
        internal[query.label] = result

    t0 = time.monotonic()
    cpu_ext = internal.get("CPU Op External IDs")
    gpu_ext = internal.get("GPU Kernel External IDs")
    dims = internal.get("CPU Op Input Dimensions")
    id_names = internal.get("CPU Op ID to Name Mapping")

    if cpu_ext and gpu_ext:
        cpu_op_gpu = build_cpu_op_gpu_time(cpu_ext, gpu_ext)
        visible_results.append(cpu_op_gpu)
        console.print(f"    [dim]CPU Op GPU Kernel Time (Python): {len(cpu_op_gpu.rows)} rows[/dim]")

        parent_chain = _build_parent_chain(cpu_ext, gpu_ext)
        if parent_chain and id_names:
            cat_summary = build_category_summary(parent_chain, id_names)
            visible_results.append(cat_summary)
            console.print(f"    [dim]Compute Category Summary: {len(cat_summary.rows)} rows[/dim]")

        if dims:
            gemm_bd, op_bd = build_shape_breakdowns(cpu_ext, gpu_ext, dims)
            visible_results.append(gemm_bd)
            visible_results.append(op_bd)
            console.print(f"    [dim]GEMM Shape Breakdown: {len(gemm_bd.rows)} rows[/dim]")
            console.print(f"    [dim]Op Shape Breakdown: {len(op_bd.rows)} rows[/dim]")

    console.print(f"    [dim]Python post-processing: {time.monotonic() - t0:.1f}s[/dim]")

    input_types = internal.get("CPU Op Input Types")
    if input_types and input_types.rows:
        visible_results.append(input_types)

    return visible_results


def _run_profiling_queries(lens: TraceProc) -> list[QueryResult]:
    return [result for _, result in _run_queries(lens, get_profiling_queries())]


def _build_parent_chain(cpu_ext: "QueryResult", gpu_ext: "QueryResult") -> "QueryResult":
    from profilelens.dtypes import QueryResult

    ext_to_gpu_dur: dict[int, float] = {}
    for row in (gpu_ext.rows or ()):
        eid = row["ext_id"]
        ext_to_gpu_dur[eid] = ext_to_gpu_dur.get(eid, 0) + (row["dur"] or 0)

    rows = []
    for row in (cpu_ext.rows or ()):
        eid = row["ext_id"]
        gpu_ns = ext_to_gpu_dur.get(eid, 0)
        if gpu_ns > 0:
            rows.append({
                "cpu_id": row["id"],
                "cpu_op": row["name"],
                "parent_id": row.get("parent_id"),
                "gpu_ms": round(gpu_ns / 1_000_000, 4),
            })

    return QueryResult(
        sql="(Python join)", label="CPU Op Parent Chain with GPU Kernel Time",
        rows=tuple(rows),
        columns=("cpu_id", "cpu_op", "parent_id", "gpu_ms"),
    )


from profilelens.profile._proc_utils import WorkloadTimeout as _WorkloadTimeout  # noqa: E402
from profilelens.profile._proc_utils import reap_process_group as _reap_process_group
from profilelens.profile._proc_utils import wait_with_watchdog as _wait_with_watchdog  # noqa: E402


def _output_results(results: list[QueryResult], fmt: OutputFormat) -> None:
    if fmt is OutputFormat.json:
        console.print(format_json(results))
    elif fmt is OutputFormat.markdown:
        console.print(format_markdown(results))
    else:
        print_rich(results, console)


def _load_external_ranking(path: str) -> list[str]:
    """Load an ordered, de-duplicated kernel ranking from JSON or plain text."""
    p = Path(path)
    if not p.exists():
        console.print(f"[bold red]Error:[/] ranking file not found: {path}")
        raise typer.Exit(1)
    text = p.read_text()
    names: list[str] = []
    try:
        data = json.loads(text)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, str):
                    names.append(item.strip())
                elif isinstance(item, dict):
                    n = item.get("kernel_name") or item.get("name")
                    if n:
                        names.append(str(n).strip())
    except json.JSONDecodeError:
        for line in text.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line)
    seen: set[str] = set()
    ordered: list[str] = []
    for n in names:
        if n and n not in seen:
            seen.add(n)
            ordered.append(n)
    return ordered


def _load_trace_context(path: str) -> dict:
    """Read original GPU times and optional explicit percentages from an external ranker."""
    data = _read_json(Path(path), "trace-context")
    items = data.get("kernels") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("trace-context must contain a list of kernels")
    out = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        name = (item.get("kernel_name") or item.get("name") or "").strip()
        if not name:
            continue
        total = item.get("total_ms")
        if total is None and item.get("total_us") is not None:
            total = float(item["total_us"]) / 1000
        pct = item.get("e2e_pct")
        if total is None and pct is None:
            continue
        if total is not None and (not math.isfinite(float(total)) or float(total) < 0):
            raise ValueError(f"Invalid original GPU time for {name}")
        if pct is not None and not 0 <= float(pct) <= 100:
            raise ValueError(f"Invalid external e2e_pct for {name}: {pct}")
        if name in out:
            raise ValueError(f"Duplicate trace-context entry for {name}")
        out[name] = {"total_ms": float(total) if total is not None else None,
                     "e2e_pct": float(pct) if pct is not None else None}
    return out


def _apply_external_trace_context(
    analysis_results: list[QueryResult], ext: dict,
) -> tuple[list[QueryResult], int]:
    """Partial timing overrides must preserve the original denominator."""
    results, applied = [], 0
    for result in analysis_results:
        if result.label == "Aggregate Time per Kernel Name" and ext:
            complete = set(ext) == {row["name"] for row in result.rows} and all(
                item.get("total_ms") is not None for item in ext.values()
            )
            total = math.fsum(item["total_ms"] for item in ext.values()) if complete else 0
            rows = []
            for row in result.rows:
                timing = ext.get(row["name"], {})
                share = timing.get("e2e_pct")
                if share is None and total > 0:
                    share = 100 * timing["total_ms"] / total
                if share is not None:
                    row = {**row, "e2e_pct": share}
                    applied += 1
                rows.append(row)
            result = replace(result, rows=tuple(rows))
        results.append(result)
    return results, applied


def _counter_options(counters: str | None, dtypes: str | None):
    """Explicit counters take precedence over dtype hints."""
    from profilelens.profile.counter_sets import explicit_counters
    from profilelens.profile.dtype_detect import normalize_counter_dtype_hints

    try:
        names = explicit_counters(counters.split(",") if counters is not None else None)
        hints = normalize_counter_dtype_hints([dt.strip() for dt in (dtypes or "").split(",") if dt.strip()])
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if dtypes is not None and not hints:
        raise typer.BadParameter("--dtypes must contain at least one dtype")
    return list(names) if names else None, hints


# Pass flags after the executable or -- through to the workload.
_WORKLOAD_CONTEXT = {"allow_extra_args": True, "allow_interspersed_args": False}


@app.command(context_settings=_WORKLOAD_CONTEXT)
@_input_errors
def profile(
    ctx: typer.Context,
    kernel_names: Optional[str] = typer.Option(None, "--kernel-names", help="Comma-separated kernel names to profile."),
    from_analysis: Optional[str] = typer.Option(None, "--from-analysis", help="Path to a prior analyze JSON output."),
    trace: Optional[str] = typer.Option(None, "--trace", help="Reuse an existing kineto/torch.profiler trace for sampling/context/dtype instead of a prior analyze JSON. Pair with --rank-from to let an upstream tool (e.g. TraceLens) choose the top-K."),
    rank_from: Optional[str] = typer.Option(None, "--rank-from", help="Path to an external kernel ranking (JSON list or one-name-per-line). Selects the top-K kernels; requires --trace for sampling/dtype context."),
    trace_context_from: Optional[str] = typer.Option(None, "--trace-context-from", help="Original per-kernel GPU times or shares for --trace or --from-analysis."),
    dtype_dir: Optional[str] = typer.Option(None, "--dtype-dir", help="Directory of Phase-1 shim dtype sidecars (PROFILELENS_DTYPE_DIR) for dtype-aware counter selection of non-aten kernels."),
    top_k: int = typer.Option(10, "--top-k", min=1, help="Number of top kernels from analysis."),
    counters: Optional[str] = typer.Option(None, "--counters", help="Collect these comma-separated counter names in one pass. Omit to let ProfileLens choose."),
    dtypes: Optional[str] = typer.Option(None, "--dtypes", help="Comma-separated counter-coverage hints, e.g. BF16,FP8,FP4. Does not assign a dtype to unresolved kernels."),
    run_roofline: bool = typer.Option(True, "--run-roofline/--no-roofline", help="Run roofline microbenchmark."),
    refresh_roofline: bool = typer.Option(False, "--refresh-roofline", help="Force re-run of roofline benchmark."),
    sample_dispatches: int = typer.Option(10, "--sample-dispatches", min=0, help="Dispatches to sample per kernel (0 = profile all)."),
    output_dir: str = typer.Option("./profilelens_run", "--output-dir", help="Output directory."),
    output: OutputFormat = typer.Option(OutputFormat.rich, "--output", "-o", help="Output format."),
    workload_timeout: float = typer.Option(
        0.0, "--workload-timeout",
        help="Total seconds to allow the workload to run; 0 (the default) means "
             "no limit -- profiler should not cap how long your workload legitimately takes to complete.",
    ),
    workload_idle_timeout: float = typer.Option(
        1800.0, "--workload-idle-timeout",
        help="Stop the workload if it makes no progress, no CPU time and no new "
             "output for this many seconds; 0 disables. Catches deadlocks "
             "without stopping long-running work.",
    ),
) -> None:
    """Profile GPU kernels with HW counters and empirical roofline analysis."""

    custom_ctr, counter_dtype_hints = _counter_options(counters, dtypes)

    output_dir = os.path.abspath(output_dir)
    from profilelens.profile.dtype_detect import UNKNOWN_DTYPE, merge_dtype_sidecar, operand_sources, summarize_operands
    from profilelens.profile.kernel_context import kernel_dtype_candidates
    from profilelens.profile.runner import extract_top_k_from_results, run_profile as _run
    from profilelens.profile.report import (
        format_profiling_json,
        format_profiling_markdown,
        load_analysis_results,
        print_profiling_rich,
    )

    user_command = ctx.args
    if not user_command:
        console.print("[bold red]Error:[/] provide a workload command after --")
        raise typer.Exit(1)

    analysis_results = None
    if trace:
        console.print(f"  Analyzing supplied trace: {Path(trace).name}")
        with closing(_validate_trace(trace)) as lens:
            analysis_results = _run_profiling_queries(lens)
    elif from_analysis:
        analysis_results = load_analysis_results(from_analysis)
        if not analysis_results:
            raise ValueError(f"No readable analysis results in {from_analysis}")

    applied = 0
    if trace_context_from:
        if analysis_results is None:
            raise typer.BadParameter("--trace-context-from needs --trace or --from-analysis")
        analysis_results, applied = _apply_external_trace_context(
            analysis_results, _load_trace_context(trace_context_from),
        )
        console.print(f"  Applied {applied} external time shares from {Path(trace_context_from).name}")

    if rank_from:
        names = _load_external_ranking(rank_from)[:top_k]
    elif analysis_results is not None:
        names = extract_top_k_from_results(analysis_results, top_k)
    elif kernel_names:
        names = [name.strip() for name in kernel_names.split(",") if name.strip()]
    else:
        console.print("[bold red]Error:[/] provide --trace (+ --rank-from), --from-analysis, or --kernel-names")
        raise typer.Exit(1)
    if not names:
        raise ValueError("No kernels selected from the supplied inputs")

    sidecar = merge_dtype_sidecar(dtype_dir) if dtype_dir else {}
    sources = operand_sources(names, sidecar, kernel_dtype_candidates(analysis_results or []))
    per_kernel_dtype, observed_dtypes = summarize_operands(sources)
    dtype = observed_dtypes[0] if len(observed_dtypes) == 1 else UNKNOWN_DTYPE
    requirements = {name: list(kinds) for name, kinds in sources.items()}

    console.print(f"\n[bold]ProfileLens v{__version__}[/bold]  |  profile\n")

    cfg = load_config()
    profiling_cfg = {
        "rocprofv3_path": cfg.profiling.rocprofv3_path,
        "roofline_cache_dir": cfg.profiling.roofline_cache_dir,
        "requirements": requirements,
    }
    try:
        result = _run(
            kernel_names=names,
            user_command=user_command,
            dtype=dtype,
            custom_counters=custom_ctr,
            counter_dtype_hints=counter_dtype_hints,
            run_roofline=run_roofline,
            refresh_roofline=refresh_roofline,
            output_dir=output_dir,
            sample_dispatches=sample_dispatches,
            analysis_results=analysis_results,
            console=console,
            profiling_config=profiling_cfg,
            per_kernel_dtype=per_kernel_dtype,
            observed_dtypes=observed_dtypes,
            workload_timeout=workload_timeout,
            workload_idle_timeout=workload_idle_timeout,
        )
    except (RuntimeError, ValueError, OSError) as exc:
        console.print(f"Error: {exc}", style="bold red", markup=False)
        raise typer.Exit(1) from exc

    if applied:
        result = replace(result, trace_context_source="external")

    if output is OutputFormat.json:
        console.print(format_profiling_json(result, analysis_results), markup=False, highlight=False)
    elif output is OutputFormat.markdown:
        console.print(format_profiling_markdown(result, analysis_results), markup=False, highlight=False)
    else:
        print_profiling_rich(result, console, analysis_results)

    _save_standalone_report(Path(output_dir), result, analysis_results)


def _save_standalone_report(folder, result, queries, **details):
    """Preserve JSON and Markdown if HTML conversion fails."""
    from profilelens.profile.report import format_profiling_json, render_standalone
    from profilelens.report_html import IMAGE_NAME, MARKDOWN_NAME, REPORT_NAME, to_html

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(format_profiling_json(result, queries), encoding="utf-8")
    text, image, problem = render_standalone(result, queries, **details)
    if image:
        (folder / IMAGE_NAME).write_bytes(image)
    else:
        (folder / IMAGE_NAME).unlink(missing_ok=True)
        if problem:
            console.print(f"Roofline unavailable: {problem}", markup=False, style="yellow")
    (folder / MARKDOWN_NAME).write_text(text, encoding="utf-8")
    try:
        (folder / REPORT_NAME).write_text(to_html(text, image=image), encoding="utf-8")
    except Exception as exc:
        # Remove stale output if rendering fails.
        (folder / REPORT_NAME).unlink(missing_ok=True)
        console.print(f"HTML conversion failed: {exc}. See {folder / MARKDOWN_NAME}", markup=False, style="yellow")
    else:
        console.print(f"  Reports in {folder}: report.json, REPORT.md and report.html", markup=False)


def _trace_workload(user_command, output_dir, workload_timeout, workload_idle_timeout):
    import subprocess

    console.print("[bold]Phase 1:[/bold] Running workload for trace collection...")
    import tempfile
    from profilelens.profile.trace_observer import SETUP_SCHEMA, prepare_trace
    from profilelens.profile.runner import collect_recorded_traces

    root = Path(tempfile.mkdtemp(prefix="trace-", dir=output_dir))
    setup = prepare_trace({"schema": SETUP_SCHEMA, "run_id": root.name, "evidence_root": str(root)},
                          standalone=True)
    phase1_audit_dir, phase1_dtype_dir = root / "audit", root / "dtype"
    hooks = setup["environment"]
    phase1_env = {k: v for k, v in os.environ.items() if k not in hooks["unset"]}
    phase1_env.update(hooks["set"])
    for name, paths in hooks["prepend_path"].items():
        phase1_env[name] = os.pathsep.join([*paths, *filter(None, [phase1_env.get(name)])])

    t_before = time.monotonic()
    try:
        proc = subprocess.Popen(user_command, env=phase1_env, start_new_session=True)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/] command not found: {exc}")
        raise typer.Exit(1) from exc
    try:
        returncode = _wait_with_watchdog(
            proc,
            wall_timeout=workload_timeout,
            idle_timeout=workload_idle_timeout,
        )
    except _WorkloadTimeout as exc:
        console.print(
            f"[bold red]Error:[/] Phase 1 workload {exc.reason}; stopping it."
        )
        raise typer.Exit(1) from None
    finally:
        _reap_process_group(proc.pid, console=console, label="Phase 1")
    phase1_workload_s = time.monotonic() - t_before
    console.print(f"  Workload exited with code {returncode}")
    console.print(f"  Workload duration (with tracing): {phase1_workload_s:.1f}s")

    if returncode:
        raise RuntimeError(f"Phase 1 workload exited with code {returncode}")
    return collect_recorded_traces(phase1_audit_dir), phase1_dtype_dir, phase1_workload_s


def _analyze_exports(traces, dtype_dir: Path, top_k: int):
    """Pool ranks within each recording cycle."""
    from profilelens.profile.runner import extract_top_k_from_results, merge_rank_analyses

    from profilelens.profile.kernel_context import kernel_dtype_candidates
    from profilelens.profile.planning import target_dtype_hints
    from profilelens.profile.trace_observer import standalone_observations

    exports_root = dtype_dir.parent
    output = exports_root.parent
    traces.sort(key=lambda t: (t.rank if t.rank is not None else 1 << 30, t.path.name))
    by_region = {}
    manifest = []
    workers, candidates, symbols = {}, [], set()
    for trace in traces:
        # Use the worker PID when rank metadata is absent.
        worker = ("rank", trace.rank) if trace.rank is not None else ("pid", trace.pid)
        rank = workers.setdefault(worker, trace.rank if trace.rank is not None else -1 - len(workers))
        region = trace.region or "pl_region_0"
        group = by_region.setdefault(region, [])
        lens = _validate_trace(str(trace.path))
        try:
            queries = _run_profiling_queries(lens)
            # External IDs can repeat across ranks and cycles.
            candidates.extend({"kernel": name, "input_types": kinds}
                              for name, kinds in kernel_dtype_candidates(queries).items())
            for result in queries:
                if result.label == "Aggregate Time per Kernel Name":
                    symbols.update(row["name"] for row in result.rows)
                    trace.kernel_events = sum(row["count"] for row in result.rows)
        finally:
            lens.close()
        if group:
            # Only timings and dispatch counts are pooled across workers.
            queries = [q for q in queries if q.label in ("Aggregate Time per Kernel Name",
                                                        "Kernel Dispatch Durations")]
        group.append((rank, queries))
        manifest.append({
            "logical_rank": trace.rank, "trace_rank": trace.trace_rank, "world_size": trace.world_size,
            "tp": trace.tp, "ep": trace.ep, "phase1_worker_pid": trace.pid,
            "trace_file": trace.path.name, "region": region,
            "shim_sidecar": trace.pid is not None and (dtype_dir / f"{trace.pid}.json").is_file(),
        })

    def pool(entries, keep=()):
        (rank, primary), *others = entries
        if not others:
            return primary, None
        return merge_rank_analyses(primary, others, primary_rank=rank, top_k=top_k, keep_names=keep)

    if len(by_region) == 1:
        region, entries = next(iter(by_region.items()))
        results, breakdown = pool(entries)
        contexts = {region: results}
    else:
        contexts = {region: pool(entries)[0] for region, entries in by_region.items()}
        # Retain per-cycle targets outside the pooled Top-K for sampling.
        keep = tuple(name for queries in contexts.values() for name in extract_top_k_from_results(queries, top_k))
        results, breakdown = pool([entry for group in by_region.values() for entry in group], keep)
    if len(workers) > 1 or (output / "phase1_ranks.json").exists():
        breakdown = breakdown or {"n_ranks": len(workers), "ep_asymmetric": False}
        breakdown["rank_manifest"] = manifest
        breakdown["join_keys"] = {"phase1_shim_to_trace": "pid", "across_phases_and_replay": "logical_rank",
                                  "note": "Phase-1 and Phase-2 PIDs differ (separate launches)."}
        (output / "phase1_ranks.json").write_text(json.dumps(breakdown, indent=2))
        if breakdown["ep_asymmetric"]:
            console.print("[yellow]Ranks have different Top-K sets. Ranking uses pooled GPU time.[/yellow]")
    (output / "analysis.json").write_text(format_json(results), encoding="utf-8")
    selections = {region: extract_top_k_from_results(queries, top_k) for region, queries in contexts.items()}
    selected = list(dict.fromkeys(name for names in selections.values() for name in names))
    if not selected:
        raise RuntimeError("no GPU kernels found in trace")
    hooks, graphs = standalone_observations(exports_root, traces, selected, sorted(symbols))
    evidence = target_dtype_hints("workload", tuple(candidates), selected, hooks)
    return results, contexts, len(workers), selections, evidence, graphs


def _save_full_reports(result, output, analysis, contexts, flydsl_args, names, n_ranks, selections, graphs):
    from profilelens.profile.report import format_profiling_json, format_profiling_markdown, print_profiling_rich
    from profilelens.profile.kernel_names import boundary_kernel_name

    details = {"flydsl_args": flydsl_args}
    if output is OutputFormat.json:
        console.print(format_profiling_json(result, analysis), markup=False, highlight=False)
    elif output is OutputFormat.markdown:
        console.print(format_profiling_markdown(result, analysis, **details), markup=False, highlight=False)
    else:
        print_profiling_rich(result, console, analysis)

    root = Path(result.output_dir)
    if n_ranks == 1 and len(contexts) > 1:
        for region, kernels in result.per_region_kernels.items():
            folder = root / names[region]
            wanted = {boundary_kernel_name(name) for name in selections[region]}
            rows = tuple(k for k in kernels if boundary_kernel_name(k.kernel_name) in wanted)
            missing = wanted - {boundary_kernel_name(k.kernel_name) for k in rows}
            if missing:
                raise RuntimeError(f"Missing selected kernels for {region}: {', '.join(sorted(missing))}")
            observed = graphs.by_region.get(region)
            local = replace(result, kernels=rows, per_region_kernels={},
                            graph_inputs=observed.inputs if observed else {},
                            trace_warning=observed.warning if observed else "")
            _save_standalone_report(folder, local, contexts[region], **details)
    else:
        _save_standalone_report(root, result, analysis, **details)


def _preserve_counter_output(root: Path) -> None:
    """Keep prior counter files out of the next capture."""
    profile = root / "profile"
    if profile.is_symlink() or (profile.exists() and not profile.is_dir()):
        raise ValueError(f"expected a profile directory at {profile}")
    if profile.is_dir() and any(profile.iterdir()):
        number = 1
        while (root / f"profile.previous-{number}").exists():
            number += 1
        profile.rename(root / f"profile.previous-{number}")


@app.command(name="full-analysis", context_settings=_WORKLOAD_CONTEXT)
def full_analysis(
    ctx: typer.Context,
    top_k: int = typer.Option(10, "--top-k", min=1, help="Top kernels to profile."),
    counters: Optional[str] = typer.Option(None, "--counters", help="Collect these comma-separated counter names in one pass. Omit to let ProfileLens choose."),
    dtypes: Optional[str] = typer.Option(None, "--dtypes", help="Comma-separated counter-coverage hints, e.g. BF16,FP8,FP4. Does not assign a dtype to unresolved kernels."),
    output_dir: str = typer.Option("./profilelens_run", "--output-dir", help="Output directory."),
    output: OutputFormat = typer.Option(OutputFormat.rich, "--output", "-o", help="Output format."),
    run_roofline: bool = typer.Option(True, "--run-roofline/--no-roofline", help="Run roofline microbenchmark."),
    refresh_roofline: bool = typer.Option(False, "--refresh-roofline", help="Force re-run of roofline benchmark."),
    sample_dispatches: int = typer.Option(0, "--sample-dispatches", min=0, help="Dispatches to sample per kernel. Default 0 collects all selected dispatches."),
    workload_timeout: float = typer.Option(
        0.0, "--workload-timeout",
        help="Total seconds to allow the workload to run; 0 (the default) means "
             "no limit -- profiler should not cap how long your workload legitimately takes to complete.",
    ),
    workload_idle_timeout: float = typer.Option(
        1800.0, "--workload-idle-timeout",
        help="Stop the workload if it makes no progress, no CPU time and no new "
             "output for this many seconds; 0 disables. Catches deadlocks "
             "without stopping long-running work.",
    ),
) -> None:
    """Trace the workload, collect hardware counters with Kineto off, then publish the analysis."""
    from profilelens.profile.dtype_detect import UNKNOWN_DTYPE, load_flydsl_args, summarize_operands
    from profilelens.profile.runner import run_profile

    custom_ctr, hints = _counter_options(counters, dtypes)
    if not ctx.args:
        console.print("[bold red]Error:[/] provide a workload command after --")
        raise typer.Exit(1)

    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    console.print(f"\n[bold]ProfileLens v{__version__}[/bold]  |  full-analysis\n")
    cfg = load_config()
    from profilelens.profile.rocprofv3 import find_rocprofv3

    try:
        profiler = find_rocprofv3(cfg.profiling.rocprofv3_path)
        traces, dtype_dir, seconds = _trace_workload(ctx.args, root, workload_timeout, workload_idle_timeout)
        console.print("[bold]Phase 1:[/bold] Analyzing trace (fast profiling path)...")
        analysis, contexts, n_ranks, selections, evidence, graphs = _analyze_exports(traces, dtype_dir, top_k)
        # Only active-window observations inform counter selection.
        flydsl_args = load_flydsl_args(dtype_dir)
        kernels = list(evidence["by_kernel"])
        sources = {}
        for name in kernels:
            origins = sources[name] = {}
            for source, candidates in evidence["sources"].get(name, {}).items():
                for dt in candidates:
                    origins.setdefault(dt, source)
        types, _ = summarize_operands(sources)
        observed = evidence["hints"]
        dtype = observed[0] if len(observed) == 1 and not evidence["unresolved"] else UNKNOWN_DTYPE
        if len(contexts) > 1 and sample_dispatches:
            console.print("Multiple regions use all dispatches so each scenario retains its own counts.")
            sample_dispatches = 0
        console.print(f"[bold]Phase 2:[/bold] Profiling {len(kernels)} kernels with Kineto off")
        _preserve_counter_output(root)
        result = run_profile(
            kernel_names=kernels, user_command=ctx.args, dtype=dtype,
            custom_counters=custom_ctr, counter_dtype_hints=hints,
            run_roofline=run_roofline, refresh_roofline=refresh_roofline, output_dir=str(root),
            sample_dispatches=sample_dispatches, analysis_results=analysis, console=console,
            profiling_config={"profiler": profiler,
                              "roofline_cache_dir": cfg.profiling.roofline_cache_dir, "kineto_collection": False,
                              "expected_regions": list(contexts), "region_contexts": contexts,
                              "graph_plan_dir": str(dtype_dir), "target_evidence": evidence},
            per_kernel_dtype=types, observed_dtypes=observed, workload_timeout=workload_timeout,
            workload_idle_timeout=workload_idle_timeout)
        result = replace(result, phase1_workload_s=round(seconds, 1),
                         trace_warning=graphs.warning, graph_inputs=graphs.inputs)
        names = {t.region: t.path.name.split(".")[0] for t in traces}
        if len(set(names.values())) != len(names) or any(not name or name == "profile" for name in names.values()):
            names = {region: region for region in contexts}
        console.print("[bold]Consolidated Report[/bold]")
        _save_full_reports(result, output, analysis, contexts, flydsl_args, names, n_ranks, selections, graphs)
    except (RuntimeError, ValueError, OSError) as error:
        console.print(f"Error: {error}", style="bold red", markup=False)
        raise typer.Exit(1) from error
    console.print(f"Trace pass: {seconds:.1f}s. Counter pass: {result.profiling_duration_s:.1f}s.")


@app.command()
def analyze(
    trace_file: str = typer.Argument(..., help="Path to the Perfetto / PyTorch trace file."),
    output: OutputFormat = typer.Option(OutputFormat.rich, "--output", "-o", help="Output format."),
) -> None:
    """Run the deterministic pre-built trace analysis queries."""
    lens = _validate_trace(trace_file, strict=False)

    console.print(f"[bold]ProfileLens v{__version__}[/bold]  |  {trace_file}\n")

    with closing(lens), console.status("Running pre-built queries..."):
        results = _run_prebuilt(lens)
    _output_results(results, output)


@app.command()
def query(
    trace_file: Optional[str] = typer.Argument(None, help="Path to the trace file (not needed with --server)."),
    sql: Optional[str] = typer.Argument(None, help="SQL query to execute."),
    output: OutputFormat = typer.Option(OutputFormat.rich, "--output", "-o", help="Output format."),
    server: Optional[str] = typer.Option(None, "--server", help="Connect to a running trace_processor_shell at host:port instead of loading a trace file."),
) -> None:
    """Execute an arbitrary SQL query against a trace.

    With --server, only the SQL argument is needed (no trace file).
    """
    if server:
        actual_sql = sql if sql else trace_file
        if not actual_sql:
            console.print("[bold red]Error:[/] SQL query argument is required.")
            raise typer.Exit(1)
        lens = TraceProc(addr=server)
    elif trace_file and sql:
        lens = _validate_trace(trace_file, strict=False)
        actual_sql = sql
    else:
        console.print("[bold red]Error:[/] provide TRACE_FILE SQL, or --server SQL.")
        raise typer.Exit(1)
    with closing(lens):
        qr, err = lens.query(actual_sql, label="user_query")
    _output_results([qr], output)
    if err:
        raise typer.Exit(1)


@app.command()
def tables(
    trace_file: str = typer.Argument(..., help="Path to the trace file."),
) -> None:
    """List available Perfetto tables in a trace."""
    lens = _validate_trace(trace_file, strict=False)
    with closing(lens), console.status("Listing tables..."):
        tbl_list, err = lens.list_tables()
    if err:
        console.print(f"[bold red]Error:[/] {err}")
        raise typer.Exit(1)
    for name in tbl_list:
        console.print(f"  {name}")


@app.command()
def schema(
    trace_file: str = typer.Argument(..., help="Path to the trace file."),
    table: str = typer.Argument(..., help="Table name."),
    output: OutputFormat = typer.Option(OutputFormat.rich, "--output", "-o", help="Output format."),
) -> None:
    """Show the column schema for a table in the trace."""
    lens = _validate_trace(trace_file, strict=False)
    with closing(lens):
        cols, err = lens.get_schema(table)
    if err:
        console.print(f"[bold red]Error:[/] {err}")
        raise typer.Exit(1)
    if output is OutputFormat.json:
        console.print(json.dumps(cols, indent=2))
    else:
        from rich.table import Table

        tbl = Table(title=f"Schema: {table}")
        tbl.add_column("Column")
        tbl.add_column("Type")
        for c in cols:
            tbl.add_row(c["name"], c.get("type", ""))
        console.print(tbl)


@app.command(name="setup-roofline")
def setup_roofline(
    refresh: bool = typer.Option(False, "--refresh", help="Install the latest AMD roofline benchmark even if cached."),
    measure: bool = typer.Option(False, "--measure", help="Also run the microbenchmark now to populate the per-GPU peak cache."),
    device: int = typer.Option(0, "--device", help="GPU index to benchmark when --measure is set."),
) -> None:
    """Install rocprof-compute if needed and optionally measure reference peaks."""
    from profilelens.profile.roofline_bench import ensure_roofline_bench, run_roofline_benchmark

    try:
        if measure:
            from profilelens.profile.rocprofv3 import find_rocprofv3, gpu_info

            cfg = load_config()
            profiler = find_rocprofv3(cfg.profiling.rocprofv3_path)
        src = ensure_roofline_bench(console=console, force=refresh)
        console.print(f"Roofline benchmark: {src}", markup=False)
        if measure:
            gpu = gpu_info(profiler, device)
            csv = run_roofline_benchmark(
                cfg.profiling.roofline_cache_dir, gpu.model, console=console,
                force=True, device_index=device,
            )
            console.print(f"Peaks cached: {csv}", markup=False)
    except (OSError, RuntimeError) as exc:
        console.print(f"Roofline setup failed: {exc}", style="bold red", markup=False)
        raise typer.Exit(1) from exc


served_app = typer.Typer(
    name="served",
    help="Set up profiling for workloads launched by the caller.",
    no_args_is_help=True,
)
app.add_typer(served_app, name="served")


@served_app.command("prepare-trace")
@_input_errors
def served_prepare_trace(
    setup: Path = typer.Argument(..., help="profilelens-trace-setup/1 JSON with run_id and an absolute evidence_root."),
    result: Optional[Path] = typer.Option(None, "--result", help="Also save the setup result as JSON."),
) -> None:
    """Prepare the worker hooks before the caller launches the workload."""
    from profilelens.profile.trace_observer import SETUP_SCHEMA, prepare_trace

    document = prepare_trace(_read_json(setup, SETUP_SCHEMA))
    text = json.dumps(document, indent=1) + "\n"
    if result is not None:
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(text)
    console.print_json(text)


@served_app.command("trace-processor")
def served_trace_processor() -> None:
    """Check for a local Perfetto trace processor and exit with code 3 if unavailable."""
    from profilelens.trace.processor import trace_processor_source

    found = trace_processor_source()
    console.print_json(json.dumps(found))
    if not found["present"]:
        raise typer.Exit(3)


@app.command("kernel-report")
@_input_errors
def kernel_report(
    request: Optional[Path] = typer.Argument(None, help="A profilelens-request/4 file for one recorded region."),
    stop: Optional[Path] = typer.Option(None, "--stop", help="Stop verified processes left by an interrupted capture."),
    prepare: bool = typer.Option(False, "--prepare", help="Rank once and save a counter plan for the caller."),
    finalize: bool = typer.Option(False, "--finalize", help="Read the caller's capture and publish the prepared report."),
) -> None:
    """Generate a kernel report for the profiling window described in REQUEST."""
    from profilelens import kernel_report as report
    from profilelens.request import OriginalExportUnreadable, RequestError, load_request

    if (prepare and finalize) or (stop is not None and (prepare or finalize)):
        stderr_console.print("Error: choose only one of --prepare, --finalize and --stop", style="bold red")
        raise typer.Exit(1)
    if (request is None) == (stop is None):
        stderr_console.print("Error: give exactly one of REQUEST or --stop", style="bold red", markup=False)
        raise typer.Exit(1)
    if stop is not None:
        lives = report.stop(stop)
        found = {life["result"] for life in lives}
        status = next((name for name in ("unresolved", "not_verified", "stopped") if name in found), "nothing_running")
        # Write plain JSON even when the terminal forces color.
        sys.stdout.write(json.dumps({"status": status, "lives": lives}, indent=2) + "\n")
        sys.stdout.flush()
        if status in ("unresolved", "not_verified"):
            # Exit 4 means worker shutdown could not be verified.
            raise typer.Exit(4)
        return
    try:
        parsed = load_request(request, prepared=finalize)
        stage = "prepare" if prepare else "finalize" if finalize else None
        code, result = report.run(parsed, stage=stage)
    except OriginalExportUnreadable as exc:
        stderr_console.print(f"Error: {exc}", style="bold red", markup=False, soft_wrap=True)
        written = report.unreadable_export_result(request, exc)
        if written is None:
            raise typer.Exit(1) from exc
        result, where = written
        console.print_json(json.dumps({
            "result": str(where / report.RESULT_NAME), "status": result["status"], "final": result["final"],
            "report": result["report"], "gaps": [item["code"] for item in result["gaps"]]}))
        raise typer.Exit(report.EXIT_CODES["failed"]) from exc
    except RequestError as exc:
        stderr_console.print(f"Error: {exc}", style="bold red", markup=False, soft_wrap=True)
        raise typer.Exit(1) from exc
    console.print_json(json.dumps({
        "result": str(parsed.out / report.RESULT_NAME), "status": result["status"], "final": result["final"],
        "report": result["report"], "gaps": [item["code"] for item in result["gaps"]]}))
    if code:
        raise typer.Exit(code)


@app.command()
def version() -> None:
    """Print the ProfileLens version."""
    console.print(f"profilelens {__version__}")


if __name__ == "__main__":
    app()
