# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Combine original trace timing with counters from matching dispatches."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

from profilelens.profile.trace_observer import GraphEvidence, target_dtype_evidence
from profilelens.profile.kernel_names import replay_key
from profilelens.profile._worker_shim._pl_types import (
    display_dtype as _type, is_tensor_dtype as _tensor_type, normalize_compute_dtype,
)
from profilelens.targets import TargetRow, Targets

REPORT_DATA_SCHEMA = "profilelens-report-data/2"
NO_DISPATCH = "selected_kernels_missing_from_roi"
_FRAMEWORKS = {"sglang": "SGLang", "vllm": "vLLM"}
_HUB_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")
_HUB_CACHE = re.compile(r"(?:^|/)models--([^/]+?)--([^/]+)/snapshots/")
def model_name(model: str) -> str:
    """Display the Hub model ID or the local checkpoint name."""
    model = model.replace("\\", "/")
    cached = _HUB_CACHE.search(model)
    return model if _HUB_ID.fullmatch(model) else f"{cached[1]}/{cached[2]}" if cached else model.rstrip("/").rsplit("/", 1)[-1]


def header_of(workload: dict, top_k: int, replay: dict | None) -> dict:
    """Use the recorded workload metadata even when analyzing on a different host."""
    def plain(value):
        return value if type(value) in (str, int, float) and value != "" else None

    profile = workload.get("profile")
    profile = profile if isinstance(profile, dict) else {}
    name = str(plain(workload.get("framework")) or "")
    model = str(plain(workload.get("model")) or "")
    concurrency, isl, osl = (plain(workload.get(k)) for k in ("concurrency", "isl", "osl"))
    requests = plain(profile.get("requests")) or plain(workload.get("requests"))
    warmup, seed = profile.get("warmup_prompts"), profile.get("seed")
    parts = [f"Concurrency {concurrency}" if concurrency else None,
             f"{isl} input / {osl} output tokens" if isl and osl else None,
             (f"{warmup} warmup + {requests} measured requests" if type(warmup) is int and warmup > 0 else
              f"{requests} measured requests") if requests else None,
             f"seed {seed}" if type(seed) is int else None]
    tp = workload.get("tp")
    return {
        "framework": {"name": _FRAMEWORKS.get(name.lower(), name) or None,
                      "version": plain(profile.get("framework_version"))},
        "model": {"name": model_name(model) or None, "precision": normalize_compute_dtype(profile.get("dtype"))},
        "gpu": (replay or {}).get("gpu"), "tp": tp if type(tp) is int and tp >= 1 else None,
        "workload": " · ".join(part for part in parts if part) or None,
        "top_k": top_k,
        "counters": (replay or {}).get("captured_counters") or None}


def _sized(dim: Any) -> bool:
    return isinstance(dim, list) and all(type(size) is int for size in dim)


def _tensor_list(dim: Any) -> bool:
    return isinstance(dim, list) and bool(dim) and all(isinstance(item, list) and _sized(item) for item in dim)


def _has_size(dim) -> bool:
    return any(type(size) is int or bool(size) for size in dim)


def variants_of(row: TargetRow, shapes: list[dict]) -> tuple[list[dict], list[str]]:
    """Pool timed variants across ranks and group unassigned calls in a final row."""
    found: dict[tuple, dict] = {}
    operators: dict[str, float] = {}
    for shape in shapes:
        time, count = shape.get("original_gpu_us"), shape.get("dispatches")
        if (type(time) not in (int, float) or not math.isfinite(time) or time < 0
                or type(count) is not int or count <= 0):
            continue
        operator = str(shape.get("operator") or "")
        if operator:
            operators[operator] = operators.get(operator, 0.0) + float(time)
        dims, types = shape.get("input_dims"), shape.get("input_types")
        if not isinstance(dims, list):
            continue
        types = types if isinstance(types, list) and len(types) == len(dims) else [None] * len(dims)
        # Keep operand positions, including typed scalars ([]) and nested tensor lists.
        tensors = [(tuple(tuple(item) if isinstance(item, list) else item for item in dim), _type(kind))
                   for dim, kind in zip(dims, types)
                   if _tensor_list(dim) or (_sized(dim) and (dim or _tensor_type(kind)))]
        if not any(_has_size(dim) for dim, _kind in tensors):
            continue
        key = (operator, tuple(dim for dim, _kind in tensors), tuple(kind for _dim, kind in tensors))
        entry = found.setdefault(key, {
            "operator": operator or None,
            "shape": [[list(item) if isinstance(item, tuple) else item for item in dim] for dim in key[1]],
            "types": list(key[2]), "gpu_us": 0.0, "dispatches": 0})
        entry["gpu_us"] += float(time)
        entry["dispatches"] += count
    variants = sorted(found.values(), key=lambda entry: (-entry["gpu_us"], str(entry["shape"]), entry["types"]))
    used_us, used = sum(entry["gpu_us"] for entry in variants), sum(entry["dispatches"] for entry in variants)
    if used > row.dispatches or used_us > row.original_gpu_us + 0.001 * (len(variants) + 1):
        variants, used_us, used = [], 0.0, 0  # Discard variants that exceed the original totals.
    if row.dispatches > used:
        variants.append({"operator": None, "shape": None, "types": None,
                         "gpu_us": max(0.0, row.original_gpu_us - used_us), "dispatches": row.dispatches - used})
    return variants, sorted(operators, key=lambda name: (-operators[name], name))


def original_observations(request, table: Targets) -> tuple[dict, GraphEvidence]:
    """Use worker observations bound to the ranked trace exports."""
    graphs = GraphEvidence({entry["sha256"]: entry["kernel_events"] for entry in table.inputs
                            if entry.get("sha256") and "kernel_events" in entry})
    if request.observations_root is None:
        return {}, graphs
    hints = target_dtype_evidence(
        request.run_id, request.observations_root, table.names(), [row.kernel for row in table.all_rows],
        {entry["rank"]: entry.get("sha256") for entry in table.inputs},
        graphs=None if table.ranks["missing"] else graphs,
    )
    return hints, graphs


def wanted_keys(table: Targets) -> set[str]:
    return {replay_key(row.kernel) for row in table.rows}


class _Symbols:
    """Index original and replay symbols, including collisions outside the Top-K."""

    def __init__(self, table: Targets, ranks: list[dict]):
        self.keys = {row.kernel: replay_key(row.kernel) for row in table.all_rows}
        self.original: dict[str, list[str]] = defaultdict(list)
        for name, key in self.keys.items():
            self.original[key].append(name)
        self.replay: list[tuple[dict, dict[str, list[str]]]] = []
        for rank in ranks:
            names: dict[str, list[str]] = defaultdict(list)
            for symbol, sums in rank["kernels"].items():
                names[sums["key"]].append(symbol)
            self.replay.append((rank, names))

    def unique(self, kernels: list[str]) -> dict[str, str]:
        return {self.keys[name]: name for name in kernels if len(self.original[self.keys[name]]) == 1}


def _bound(symbols: _Symbols, row: TargetRow, scope: str) -> tuple[list[tuple[dict, dict]], list[tuple[str, str]], int]:
    """Match one original symbol per rank and count incomplete vectors only toward coverage."""
    from profilelens.profile.kernel_names import canonical_kernel_name, demanglers_found

    key, name = symbols.keys[row.kernel], repr(row.kernel[:160])
    same = symbols.original[key]
    if len(same) > 1:
        other = same[1] if same[0] == row.kernel else same[0]
        return [], [("target_symbols_collide", f"{name} and {len(same) - 1} other kernel(s) of the original run "
                     f"({other[:120]!r}) have one exact spelling in the counter run: its dispatches cannot be "
                     "attributed to one of them")], 0
    found = []
    for rank, names_by_key in symbols.replay:
        names = names_by_key.get(key, ())
        if len(names) > 1:
            return [], [("target_symbol_not_unique", f"rank {rank['rank']} of the counter run has {len(names)} "
                         f"symbols with the exact spelling of {name}")], 0
        if names:
            found.append((rank, {**rank["kernels"][names[0]], "symbol": names[0]}))
    gaps = []
    defects = [f"rank {rank['rank']}: {defect['count']} x {code} ({defect['first']})"
               for rank, sums in found for code, defect in sums["defects"].items()]
    if defects:
        gaps.append(("counter_records_inconsistent", f"counter records of {name} do not bind to their dispatch or are "
                     "no complete counter vector; these dispatches are in no sum: " + "; ".join(defects[:4])))
    without = [f"rank {rank['rank']}: {sums['uncounted']} of {sums['dispatches']}"
               for rank, sums in found if sums["uncounted"]]
    if without:
        gaps.append(("counter_coverage_incomplete", f"dispatches of {name} inside the region of interest have no "
                     "counter record and are in no sum (" + "; ".join(without) + ")"))
    if not gaps and not any(sums["dispatches"] for _rank, sums in found):
        mangled = canonical_kernel_name(row.kernel).startswith("_Z") and key.startswith("_Z")
        gaps.append(("target_symbol_not_demangled", f"{name} is a mangled symbol that "
                     + (f"the demangler(s) of this host ({', '.join(demanglers_found())}) leave unchanged"
                        if demanglers_found() else "this host has no demangler for (llvm-cxxfilt, c++filt)")
                     + f", and no dispatch of the counter run{scope} has this very spelling") if mangled else
                    (NO_DISPATCH, f"no dispatch of {name} is inside the region of interest of the counter run{scope}"))
    return ([(rank, sums) for rank, sums in found if sums["counted"]], gaps,
            sum(sums["dispatches"] for _rank, sums in found))


def _peaks(rank: dict):
    from profilelens.dtypes import RooflinePeaks

    stated = rank["peaks"]
    return (RooflinePeaks(**stated["reference"]) if stated.get("reference") else None,
            {dtype: RooflinePeaks(**peaks) for dtype, peaks in (stated.get("by_dtype") or {}).items()})


def _roofs(rank: dict, dtype: str, mix: dict) -> tuple[float | None, float | None]:
    """Return measured bandwidth in TB/s and matrix throughput in TFLOP/s."""
    from profilelens.profile.roofline import kernel_roofline_peaks

    reference, by_dtype = _peaks(rank)
    peaks = kernel_roofline_peaks(dtype, mix, by_dtype, reference)
    hbm = ((peaks or reference).peak_bw_tbps.get("hbm") if (peaks or reference) is not None else None) or None
    return hbm, (peaks.peak_compute_tflops.get("mfma") if peaks is not None else None) or None


def _timing_issue(row, bound, in_roi, by_rank, complete):
    if not row.original_gpu_us or not row.dispatches:
        return "No original kernel timing."
    if not complete:
        return "Original and counter ranks do not cover the same workload."
    measured = {rank["rank"]: sums["counted"] for rank, sums in bound}
    counted = sum(measured.values())
    if row.dispatches != counted or in_roi != counted:
        return f"Original {row.dispatches} calls, counter run {in_roi}, fully counted {counted}."
    if row.ranks is not None and row.ranks != len(measured):
        return "The number of participating ranks changed between passes."
    if by_rank and {rank: local.dispatches for rank, local in by_rank.items() if local.dispatches} != measured:
        return "The dispatch counts differ by rank."
    return None


def replay_of(row: TargetRow, bound, in_roi: int, arch: str, *,
              share: float | None, timing_issue: str | None,
              unmeasured_dtypes: list[str] | None = None) -> dict:
    """Keep counter sums when dispatch counts preclude a timing comparison."""
    from profilelens.profile.bottleneck import compute_headroom
    from profilelens.profile.dtype_detect import MIXED_DTYPE, UNKNOWN_DTYPE, refine_dtype_with_measurement
    from profilelens.profile.metrics import (
        UNKNOWN_UTIL_PCT,
        _bounded_pct,
        compute_hbm_bytes_by_kind,
        compute_l1_hit_rate,
        compute_l2_hit_rate,
        compute_mfma_flops_by_family,
        memory_traffic_source,
        roofline_metrics,
    )

    dispatches = sum(sums["counted"] for _rank, sums in bound)
    original_us = row.original_gpu_us if not timing_issue else None
    counters: dict[str, float] = {}
    for _rank, sums in bound:
        for name, value in sums["counters"].items():
            counters[name] = counters.get(name, 0.0) + value
    flop_by_family = compute_mfma_flops_by_family(counters)
    # An unmeasured matrix family invalidates the total, but individual counts remain valid.
    flop = sum(flop_by_family.values()) if flop_by_family and not unmeasured_dtypes else None
    bytes_by_kind = compute_hbm_bytes_by_kind(counters, arch)
    moved = sum(bytes_by_kind.values()) if bytes_by_kind else None
    tflops = flop / original_us / 1e6 if flop is not None and original_us else None
    tbps = moved / original_us / 1e6 if moved is not None and original_us else None
    by_family = {family: value / dispatches for family, value in flop_by_family.items()}
    by_kind = {kind: value / dispatches for kind, value in bytes_by_kind.items()}
    work, traffic = (flop / dispatches if flop is not None else None), (moved / dispatches if moved is not None else None)
    # SDK percentages are per-dispatch means across the counted launches.
    per_call = {name: value / dispatches for name, value in counters.items()}
    key = bound[0][1]["key"]

    def settled(counted: dict) -> tuple[str, dict]:
        if unmeasured_dtypes:
            return UNKNOWN_DTYPE, {}
        kind, _source, shares = refine_dtype_with_measurement(key, (UNKNOWN_DTYPE, "unresolved"), counted)
        return kind, shares

    dtype, mix = settled(per_call)
    hbm_roof, mfma_roof = _roofs(bound[0][0], dtype, mix)
    held = list(mix) if dtype == MIXED_DTYPE else [dtype]
    compute_util, bw_util, category, warnings = roofline_metrics(
        row.kernel, dtype, tflops, tbps, mfma_roof, hbm_roof, work=work, traffic=traffic,
    )
    headroom = compute_headroom(compute_util, bw_util, category, share or 0.0)
    cycles = per_call.get("SQ_WAVE_CYCLES", 0.0)
    waits = {key: (_bounded_pct(per_call[counter], cycles) if counter in per_call and cycles > 0 else UNKNOWN_UTIL_PCT)
             for key, counter in (("issue", "SQ_WAIT_INST_ANY"), ("lds", "SQ_WAIT_INST_LDS"))}
    l1, l1_source = compute_l1_hit_rate(per_call)
    l2, l2_source = compute_l2_hit_rate(per_call)

    return {
        "measured": {
            "symbols": sorted({sums["symbol"] for _rank, sums in bound}), "dispatches": dispatches,
            "dispatches_in_roi": in_roi,
            "counters": counters,
            "per_rank": [{"rank": rank["rank"], "dispatches": sums["counted"],
                          "dispatches_in_roi": sums["dispatches"], "dispatches_without_counter_record": sums["uncounted"],
                          "dispatches_with_malformed_counter_records": sums["malformed"], "counters": sums["counters"],
                          "hbm_roof_tbps": hbm_roof, "mfma_roof_tflops": mfma_roof}
                         for rank, sums in bound]},
        "derived": {
            **({"unmeasured_dtypes": list(unmeasured_dtypes)} if unmeasured_dtypes else {}),
            "work_flop": flop, "traffic_bytes": moved, "hbm_bytes_source": memory_traffic_source(counters, arch),
            "work_flop_per_call": work, "work_flop_per_call_by_family": by_family,
            "traffic_bytes_per_call": traffic, "traffic_bytes_per_call_by_kind": by_kind,
            "flop_per_byte": flop / moved if flop is not None and moved else None, "mfma_tflops": tflops, "dram_tbps": tbps, "compute_dtype": dtype,
            "hbm_roof_tbps": hbm_roof, "mfma_roof_tflops": mfma_roof,
            "compute_util_pct": compute_util if compute_util >= 0 else None,
            "bw_util_pct": bw_util if bw_util >= 0 else None, "category": category,
            "headroom_pct": headroom.headroom * 100.0 if headroom.headroom >= 0 else None,
            "priority_pct": headroom.priority_score * 100.0 if share is not None and headroom.priority_score >= 0 else None,
            "rate_timing_source": "original_trace" if original_us else None,
            "timing_issue": timing_issue,
            "occupancy_pct": per_call.get("OccupancyPercent"), "valu_busy_pct": per_call.get("VALUBusy"),
            "valu_lanes_pct": per_call.get("VALUUtilization"),
            "issue_wait_pct": waits["issue"] if waits["issue"] >= 0 else None,
            "lds_wait_pct": waits["lds"] if waits["lds"] >= 0 else None,
            "l1_hit_rate_pct": l1 if l1 >= 0 else None, "l1_hit_rate_source": l1_source,
            "l2_hit_rate_pct": l2 if l2 >= 0 else None, "l2_hit_rate_source": l2_source,
            "roofline_point": bool(work and traffic and tflops and category != "COLLECTIVE"),
            **({"calibration_warnings": warnings} if warnings else {})},
        "held": held}


def _shown_types(variant: dict) -> list[str] | None:
    """TensorList identifies the container but gives no element dtype."""
    if not variant["shape"]:
        return None
    return ["N/A" if dims and isinstance(dims[0], list) and kind.strip().lower() == "tensorlist" else kind
            for dims, kind in zip(variant["shape"], variant["types"])]


def build(request, table: Targets, replay: dict | None, *, prepared=None):
    ranks = sorted((replay or {}).get("ranks") or [], key=lambda rank: rank["rank"])
    unmeasured = (replay or {}).get("unmeasured_dtypes") or {}
    expected = (replay or {}).get("expected_ranks")
    complete = (not table.ranks["missing"] and len(ranks) == expected
                and set(table.ranks["contributing"]) == {rank["rank"] for rank in ranks})
    by_symbol = defaultdict(dict)
    for rank, rows in table.by_rank.items():
        for local in rows:
            by_symbol[local.kernel][rank] = local
    # Limit missing-dispatch claims to ranks with usable counter records.
    scope = (f" on the {len(ranks)} reporting rank{'' if len(ranks) == 1 else 's'} of {expected}"
             if type(expected) is int and len(ranks) < expected else "")
    gaps: list[dict] = []
    kernels = []
    shapes: dict[str, list[dict]] = defaultdict(list)
    for shape in table.shape_rows:
        shapes[shape["kernel"]].append(shape)
    shaped = {row.kernel: variants_of(row, shapes[row.kernel]) for row in table.rows}
    unassigned = [name for name, (variants, _) in shaped.items()
                  if any(variant["shape"] is None for variant in variants)]
    want_graphs = bool(unassigned) and getattr(request, "observations_root", None) is not None
    symbols = _Symbols(table, ranks) if ranks or want_graphs else None
    graph_inputs = {}
    if prepared is None:
        _, observed = original_observations(request, table)
        context, warning = observed.inputs, observed.warning
    else:
        context, warning = prepared.get("graph_inputs", {}), prepared.get("trace_warning", "")
    if warning:
        gaps.append({"code": "original_graph_coverage", "reason": warning})
    if symbols and want_graphs:
        graph_inputs = {name: context[name] for name in symbols.unique(unassigned).values() if name in context}
    for row in table.rows:
        variants, operators = shaped[row.kernel]
        bound, stated, in_roi = _bound(symbols, row, scope) if symbols and ranks else ([], [], 0)
        gaps += [{"code": code, "reason": reason} for code, reason in stated]
        share = row.share_pct
        by_rank = by_symbol[row.kernel]
        issue = _timing_issue(row, bound, in_roi, by_rank, complete) if bound else None
        if issue and not stated and complete:
            gaps.append({"code": "timing_population_mismatch", "reason": f"{row.kernel}: {issue}"})
        kernels.append({
            "order": row.order, "kernel": row.kernel,
            "original": {"gpu_us": row.original_gpu_us, "dispatches": row.dispatches,
                         "share_pct": share},
            "operators": operators, "variants": variants,
            "types_shown": [_shown_types(variant) for variant in variants],
            # Graph context counts carry no per-shape timing.
            "captured_inputs": graph_inputs.get(row.kernel),
            "replay": replay_of(row, bound, in_roi, str(replay.get("arch") or ""),
                                share=None if warning else share, timing_issue=issue, unmeasured_dtypes=unmeasured.get(row.kernel))
                      if bound else None,
            "no_dispatch": [code for code, _reason in stated] == [NO_DISPATCH]})
    captured = {name for rank in ranks for sums in rank["kernels"].values() for name in sums["counters"]}
    counters = [name for name in dict.fromkeys(name for rank in ranks for name in rank["counters"]) if name in captured]
    types = list(dict.fromkeys(
        kind for kernel in kernels if (entry := kernel["replay"])
        and entry["derived"]["category"] != "COLLECTIVE" and entry["derived"]["work_flop"]
        for kind in entry["held"] if kind not in ("MIXED", "UNKNOWN")
    ))
    hbm = _roofs(ranks[0], "UNKNOWN", {})[0] if ranks else None
    ceilings = [{"dtype": dt, "mfma_tflops": _roofs(ranks[0], dt, {})[1]} for dt in types]
    need_hbm = any(k["replay"] and k["replay"]["derived"]["traffic_bytes"] for k in kernels)
    if (need_hbm and not hbm) or any(not row["mfma_tflops"] for row in ceilings):
        gaps.append({"code": "reference_peaks_incomplete", "reason": "Missing measured reference for the workload GPU."})
    header = header_of(request.workload, request.top_k, {**(replay or {}), "captured_counters": counters})
    tp = expected or header["tp"] or table.ranks["expected"]
    document = {
        "title": request.title, "header": {**header, "tp": tp},
        "trace": {**({"warning": warning} if warning else {}),
                  "dispatches": table.dispatches, "kernel_names": table.kernel_names, "gpu_us": table.gpu_us,
                  "top_share_pct": 100.0 * sum(row.original_gpu_us for row in table.rows) / table.gpu_us
                  if table.gpu_us else None},
        "peaks": {"hbm_tbps": hbm, "hbm_applicable": need_hbm, "mfma": ceilings},
        "kernels": kernels,
        "replay": {"expected_ranks": (replay or {}).get("expected_ranks"),
                   "reporting_ranks": [rank["rank"] for rank in ranks], "counters": counters,
                   "capture": (replay or {}).get("capture"),
                   "native_in_roi": {"dispatches": sum(rank["native"]["dispatches"] for rank in ranks)},
                   "ranks": [{"rank": rank["rank"], "pid": rank["pid"], "region": rank["region"],
                              "native_in_roi": rank["native"], "counter_records": rank["counter_records"]}
                             for rank in ranks]}}
    return document, gaps


def sidecar(document: dict, table: Targets, report: str | None) -> dict:
    """Keep measurements separate from derived values in report.json."""
    return {
        "schema": REPORT_DATA_SCHEMA, "report": report, "title": document["title"],
        "units": {"original time": "us", "work": "FLOP = 512 x MFMA MOPS", "traffic": "bytes of DRAM requests",
                  "rates": "TFLOP/s = FLOP / original us / 1e6, TB/s = bytes / original us / 1e6"},
        "timing": {"rates": "original_trace", "priority_weight": "original_trace_gpu_time_share"},
        "original": {"measured": {"table": "targets.json", "sha256": table.sha256, "owner": table.owner,
                                  "ranks": table.ranks, **document["trace"]}},
        "replay": {"measured": document["replay"], "derived": {
            "reference_peaks": document["peaks"],
            "reference_peaks_are": "One measured reference for the homogeneous workload GPU."}},
        "kernels": [{"order": kernel["order"], "kernel": kernel["kernel"],
                     "measured": {"original": kernel["original"], "variants": kernel["variants"],
                                  **({"captured_operator_shapes": kernel["captured_inputs"]}
                                     if kernel["captured_inputs"] else {}),
                                  "replay": kernel["replay"]["measured"] if kernel["replay"] else None},
                     "derived": kernel["replay"]["derived"] if kernel["replay"] else None}
                    for kernel in document["kernels"]]}
