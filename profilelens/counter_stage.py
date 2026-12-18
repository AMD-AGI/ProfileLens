# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Prepare and verify the counter pass for a caller-managed workload."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable


def _trace_ids(table):
    return {str(item["rank"]): item["sha256"] for item in table.inputs}


def prepare_caller(request, table, log: Callable[[str], None]) -> dict:
    """Write the inputs needed by the instrumentation process."""
    from profilelens.profile.planning import target_dtype_hints
    from profilelens.report_data import original_observations

    directory = Path(request.out).resolve() / "capture"
    directory.mkdir()
    targets = table.names()
    worker, graphs = original_observations(request, table)
    hints = target_dtype_hints(f"{request.window.label}/{request.roi['label']}/targets",
                               table.shape_rows, targets, worker)
    log(f"Preparing one counter pass over {request.roi['label']} for {len(targets)} target kernel(s)")
    plan = directory / "plan.json"
    home = os.environ.get("PROFILELENS_HOME")
    data = json.dumps({
        "run_id": request.run_id, "request_sha256": request.sha256,
        "out": str(directory), "framework": request.workload["framework"],
        "kind": "command" if request.workload.get("client") == "command" else "served",
        "roi": request.roi, "targets": targets, "dtype_hints": hints, "graph_inputs": graphs.inputs,
        "trace_warning": graphs.warning,
        "expected_ranks": request.workload["tp"], "timeout": 5400,
        "traces": _trace_ids(table), "model": request.workload.get("model"),
        "home": str(Path(home).resolve()) if home else None,
    }, indent=1).encode()
    plan.write_bytes(data)
    return {"sha256": hashlib.sha256(data).hexdigest()}


def _verified_plan(directory: Path, prepared, gap, *, run_id: str, request_sha256: str) -> dict | None:
    """Require a successful exit for the exact prepared plan."""
    if prepared is None:
        gap("no_launcher", "This counter pass requires a caller. Use counters.mode=reuse for a saved capture.")
        return None
    try:
        data = (directory / "plan.json").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        plan = json.loads(data)
        if not isinstance(plan, dict):
            raise ValueError
    except (OSError, ValueError):
        gap("capture_identity_mismatch", "The prepared capture/plan.json is missing or unreadable.")
        return None
    if not isinstance(prepared, dict) or prepared.get("sha256") != digest:
        gap("capture_identity_mismatch", "The counter plan changed after preparation.")
        return None
    try:
        status = json.loads((directory / "exit.json").read_bytes())
    except (OSError, ValueError):
        gap("counters_unavailable", "The launcher left no readable capture/exit.json.")
        return None
    if not isinstance(status, dict) or "returncode" not in status:
        gap("counters_unavailable", "The launcher did not record a return code in capture/exit.json.")
        return None
    if (status.get("run_id") != run_id or status.get("request_sha256") != request_sha256
            or status.get("plan_sha256") != digest):
        gap("capture_identity_mismatch", "The launcher exit belongs to another run, request or counter plan.")
        return None
    code = status["returncode"]
    if code is None:
        gap("no_launcher", "No launcher was available to run the counter pass.")
    elif type(code) is not int:
        gap("counters_unavailable", "The return code in capture/exit.json is invalid.")
    elif code:
        gap("counters_unavailable", f"The workload launcher exited with code {code}. See the profiling log and capture/capture_run.json.")
    else:
        return plan
    return None


def read_capture(request, table, result: dict, *, log: Callable[[str], None]) -> dict | None:
    """Verify the plan, exit receipt and run before reading counter files."""
    from profilelens.report_data import wanted_keys
    from profilelens.profile._proc_utils import cause_line
    from profilelens.profile.dispatch_sums import life_markers, worker_sums

    out = Path(request.out)
    window, label = request.window, str(request.roi.get("label") or "roi")
    counters, gaps = result["counters"], result["gaps"]
    stated_before = len(gaps)
    caller = request.counters.mode == "caller"
    sums_by_pid = None
    capture_dir = out / "capture" if caller else Path(request.counters.reuse)

    def gap(code: str, reason: str, rank: int | None = None) -> None:
        gaps.append({"code": code, "window": window.label, "scope": label, "rank": rank, "reason": reason})

    try:
        run = json.loads((capture_dir / "capture_run.json").read_bytes())
    except (OSError, ValueError):
        run = {}
    if not isinstance(run, dict):
        run = {}
    source = run.get("launch") or {}
    prepared = result.get("capture_plan") if caller else source
    plan = _verified_plan(capture_dir, prepared, gap, run_id=request.run_id,
                          request_sha256=request.sha256 if caller else run.get("request_sha256"))
    if plan is None:
        return None
    roi = run.get("roi")
    expected = request.workload["tp"]
    kind = "command" if request.workload.get("client") == "command" else "served"
    workload = run.get("workload", {})
    if (run.get("schema") != "profilelens-capture-run/4"
            or not run.get("request_sha256") or run["request_sha256"] != plan.get("request_sha256")
            or run.get("run_id") != request.run_id or plan.get("run_id") != request.run_id
            or run.get("framework") != request.workload["framework"] or plan.get("framework") != run["framework"]
            or not isinstance(workload, dict) or workload.get("kind", "served") != kind or plan.get("kind") != kind
            or not isinstance(source, dict) or source.get("sha256") != prepared["sha256"]
            or plan.get("targets") != table.names() or plan.get("roi") != request.roi
            or plan.get("traces") != _trace_ids(table) or plan.get("model") != request.workload.get("model")
            or not isinstance(roi, dict) or roi.get("targets") != table.names()
            or any(roi.get(key) != value for key, value in request.roi.items())):
        gap("capture_identity_mismatch", "Expected a ProfileLens 2.0 capture of these traces, targets and workload.")
        return None
    if (roi.get("closure") or {}).get("ranks_expected") != expected or plan.get("expected_ranks") != expected:
        gap("rank_count_conflict", "The worker count differs from the requested tensor parallelism.")
        return None
    if roi.get("pending_analysis"):
        if not caller:
            gap("reuse_unverifiable", "The original capture has not finished validation.")
            return None
        from profilelens.profile.capture_analysis import finalize_capture

        sums_by_pid = finalize_capture(capture_dir, run, log=log)
        roi = run["roi"]

    raw = capture_dir / "life0" / "capture"
    counters["capture"] = Path(os.path.relpath(capture_dir, out.resolve())).as_posix()
    counters["roi"] = {key: value for key, value in roi.items() if key != "gaps"}
    counters["kineto"] = (roi.get("kineto") or {}).get("mode")
    for found in roi.get("gaps", []):
        reason = cause_line(str(found.get("reason", "")))
        gap(found["code"], f"counter run: {reason}", found.get("rank"))
    pause = roi.get("terminal_pause") or {}
    if pause.get("status") != "physically_verified" and not any(
            item["code"].startswith("terminal_pause") for item in gaps):
        reasons = pause.get("not_claimed_for_every_worker") or pause.get("reasons") or []
        if pause.get("status") == "call_returned_zero":
            reason = "counter run: the pause call after the ROI returned 0 on every rank and the stop of the collection is not physically verified"
            gap("terminal_pause_not_verified", cause_line(reason + ": " + "; ".join(reasons or ["no native record"])))
        else:
            gap("terminal_pause_not_shown", cause_line("; ".join(reasons) or "Not every worker returned a pause call."))
    kineto = roi.get("kineto") or {}
    if (kineto.get("mode") != "off" or kineto.get("backend_calls")) and not any(
            found["code"] == "kineto_not_off" for found in gaps):
        gap("kineto_not_off", "the capture's ROI record does not show a counter-only run (kineto: "
            f"{json.dumps(kineto, sort_keys=True)})")
    stating = {}
    for worker in roi.get("workers", []):
        rank = worker.get("rank")
        if type(rank) is int and 0 <= rank < expected:
            stating.setdefault(rank, []).append(worker)
        else:
            gap("rank_identity_conflict", "Worker has no valid rank.")
    wanted, markers, ranks = wanted_keys(table), None, []
    for rank in range(expected):
        found = stating.get(rank) or []
        worker = found[0] if len(found) == 1 else {}
        region = worker.get("region") or {}
        proof = worker.get("kineto_proof")
        if len(found) > 1:
            gap("rank_identity_conflict", f"{len(found)} workers of the capture's record (pids "
                + ", ".join(str(other.get("pid")) for other in found) + f") state rank {rank}: its counters are not "
                "reported", rank)
        elif not found:
            if not any(stated["code"] == "roi_not_opened" for stated in gaps):
                gap("roi_not_opened", f"the capture's record has no worker of rank {rank}: its counters are not reported",
                    rank)
        elif region.get("start_ns") is None or region.get("end_ns") is None:
            gap("roi_not_closed", f"the capture's ROI record shows no opened and closed ROI range on the worker of rank "
                f"{rank}: its counters are not reported", rank)
        elif not isinstance(proof, dict) or proof.get("proved") is not True:
            gap("kineto_not_off", f"the worker of rank {rank} does not itself show a counter-only run ("
                + ("; ".join(map(str, (proof or {}).get("problems") or [])) or "the record states no proof of it")
                + "): its counters are not reported", rank)
        else:
            try:
                if sums_by_pid is None:
                    markers = markers or life_markers(raw)
                    sums = worker_sums(raw, worker["pid"], region["name"], wanted, markers=markers)
                else:
                    sums = sums_by_pid[worker["pid"]]
                if (worker.get("device") != sums["device"]
                        or sums["region"]["start_ns"] != region["start_ns"]
                        or sums["region"]["end_ns"] != region["end_ns"]):
                    raise ValueError("the range or the device of its raw records is not the one the capture's record "
                                     "states for this rank")
            except Exception as error:  # noqa: BLE001 - isolate failures by rank
                gap("roi_analysis_failed", f"the raw dispatch records of rank {rank} are not usable ("
                    + ("" if isinstance(error, (ValueError, OSError)) else f"{type(error).__name__}: ")
                    + f"{error}): its counters are not reported", rank)
                continue
            ranks.append({"rank": rank, **sums})
            cut = sums["counter_records"]["unreadable_rows"]
            if cut:
                gap("counter_records_inconsistent", f"{cut} row(s) of the counter records of rank {rank} are cut off "
                    f"or cannot be read ({sums['counter_records']['first_unreadable_row']}): they are in no sum", rank)
            log(f"rank {rank} (pid {worker['pid']}): {sums['native']['dispatches']} dispatches inside the ROI, "
                f"{sums['counter_records']['dispatches_accepted']} with a complete counter vector")
    # One worker cannot supply counters for multiple ranks.
    pids = [rank["pid"] for rank in ranks]
    if len(set(pids)) != len(pids):
        gap("rank_identity_conflict", "A worker reported more than one rank.")
        ranks = [rank for rank in ranks if pids.count(rank["pid"]) == 1]
    planned = next((rank["counters"] for rank in ranks), None) or (run.get("counter_plan") or {}).get("counters")
    if planned:
        counters["pmc_counters"] = [str(name) for name in planned]
        counters["pmc_dispatches_measured"] = sum(rank["counter_records"]["dispatches_accepted"] for rank in ranks)
    from profilelens.profile.planning import missing_families

    unmeasured = {}
    requirements = (run.get("counter_dtype_hints") or {}).get("by_kernel") or {}
    for name in table.names():
        missing = list(missing_families(requirements.get(name, ()), planned or ()))
        if missing and ranks:
            unmeasured[name] = missing
            gap("matrix_counter_unavailable", f"{name}: no one-pass matrix counter for {', '.join(missing)}")
    if unmeasured:
        counters["unmeasured_dtypes"] = unmeasured
    counters["hardware"] = {
        "source": "capture_metadata.json", "gpu": ranks[0]["gpu"] if ranks else None,
        "ranks": [rank["rank"] for rank in ranks],
    }
    if not ranks and len(gaps) == stated_before:
        gap("counters_unavailable", "No worker supplied usable counter data.")
    return {"gpu": ranks[0]["gpu"] if ranks else None, "arch": ranks[0]["gpu"]["arch"] if ranks else None,
            "ranks": ranks, "expected_ranks": expected, "capture": counters["capture"],
            "unmeasured_dtypes": unmeasured}
