# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Process captured counters by dispatch, rank, and ROCTx range."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Callable

from profilelens.profile._proc_utils import cause_line

RUN_RECORD = "capture_run.json"


# None marks an optional audit field.
_NUMBER, _TEXT, _COUNT, _OBJECT = (int, float, type(None)), (str, type(None)), (int, type(None)), (dict, type(None))
_AUDIT_FORM = {"pid": (int,), "ppid": _COUNT, "roctx_resume": _COUNT, "roctx_pause": _COUNT,
               "kineto": _OBJECT, "environment_hints": _OBJECT,
               "roi_regions": (list, type(None)), "trace_exports": (list, type(None)),
               "trace_paths": (list, type(None)), "exit_waits": (list, type(None)), "exit_requests": _COUNT}
_KINETO_FORM = {"mode": _TEXT, "backend_calls": _COUNT, "suppressed_starts": _COUNT, "suppressed_stops": _COUNT}
_REGION_FORM = {"name": _TEXT, "opened": (bool, type(None)), "rank_source": _TEXT, "opened_unix_ns": _NUMBER,
                "closed_unix_ns": _NUMBER, "terminal_pause": _OBJECT}
_PAUSE_FORM = {"status": _TEXT, "requested_unix_ns": _NUMBER, "returned_unix_ns": _NUMBER, "reason": _TEXT}


def _form_problem(found: dict, form: dict, what: str) -> str | None:
    """Return the first invalid field, rejecting booleans in numeric fields."""
    for field, kinds in form.items():
        value = found.get(field)
        if isinstance(value, bool) and bool not in kinds:
            return f"{what}{field} is a boolean"
        if not isinstance(value, kinds):
            return f"{what}{field} is {'a ' + type(value).__name__ if value is not None else 'missing'}"
        if (type(value) is float and not math.isfinite(value)) or (type(value) in (float, int) and value < 0):
            return f"{what}{field} is not finite or is negative"
    return None


def _audit_problem(payload) -> str | None:
    if not isinstance(payload, dict) or payload.get("pid") is None:
        return "no object with a pid"
    problem = _form_problem(payload, _AUDIT_FORM, "its ") or _form_problem(payload.get("kineto") or {}, _KINETO_FORM,
                                                                             "its kineto record: ")
    if problem or not payload["pid"]:
        return problem or "its pid is 0"
    for region in payload.get("roi_regions") or []:
        if not isinstance(region, dict):
            return "a range record of it is no object"
        problem = _form_problem(region, _REGION_FORM, "a range record of it: ") or _form_problem(
            region.get("terminal_pause") or {}, _PAUSE_FORM, "the pause record of a range of it: ")
        if problem:
            return problem
        if region.get("opened") and not region.get("name"):
            return "an opened range lacks a name"
    return None


def _read_audits(capture_dir: Path) -> tuple[list[dict], list[dict]]:
    """Separate valid worker audits from malformed files."""
    good, malformed = [], []
    for path in sorted((Path(capture_dir) / ".profilelens_audit").glob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            malformed.append({"file": path.name, "why": f"cannot be read as JSON ({type(error).__name__})"})
            continue
        problem = _audit_problem(payload)
        if problem is None and path.stem != str(payload["pid"]):
            problem = "its pid differs from the audit file name"
        if problem is None:
            good.append(payload)
        else:
            malformed.append({"file": path.name, "why": problem})
    return good, malformed


def roi_audits(capture_dir: Path) -> list[dict]:
    return _read_audits(capture_dir)[0]


def roi_region(audit: dict) -> dict | None:
    """Return the first range opened by this worker, if any."""
    return next((region for region in audit.get("roi_regions") or []
                 if isinstance(region, dict) and region.get("opened")), None)


def _workers(audits: list[dict]) -> list[dict]:
    return [{"pid": audit["pid"], "region_audit": region, "audit": audit}
            for audit in audits if (region := roi_region(audit)) is not None]


def rank_counts(audits: list[dict]) -> tuple[int, int]:
    def count(rows):
        stated = {region.get("rank") for region in rows if type(region.get("rank")) is int}
        return len(stated) if stated else len(rows)

    opened = [region for item in audits if (region := roi_region(item)) is not None]
    return count(opened), count([row for row in opened if row.get("closed_unix_ns") is not None])


_PAUSE_TERMINAL = ("paused", "failed")


def pause_settled(capture_dir: Path, expected: int) -> bool:
    """Require one worker per rank and a terminal pause result for every opened range."""
    audits, malformed = _read_audits(capture_dir)
    if malformed:
        return False
    workers = _workers(audits)
    _roi_worker_ranks(workers, expected)
    if not all(region.get("closed_unix_ns") is not None
               and (region.get("terminal_pause") or {}).get("status") in _PAUSE_TERMINAL
               for worker in workers for region in worker["audit"].get("roi_regions") or [] if region.get("opened")):
        return False
    return {worker["rank"] for worker in workers if worker["rank"] is not None} == set(range(expected))


def _terminal_pause(workers: list[dict], expected: int, requested: bool | None, *,
                    malformed: list[dict] | None = None) -> dict:
    """Distinguish a pause request, a successful call and a stop verified by SDK records."""
    ranks: list[dict] = []
    reasons: list[str] = []
    for worker in workers:
        audit = worker.get("audit") or {}
        # The first range defines the ROI. The last pause determines collection state.
        opened = [found for found in audit.get("roi_regions") or [] if isinstance(found, dict) and found.get("opened")]
        region = opened[-1] if opened else worker.get("region_audit") or {}
        stated = region.get("terminal_pause") if isinstance(region.get("terminal_pause"), dict) else None
        native = worker.get("terminal_pause_native") if isinstance(worker.get("terminal_pause_native"), dict) else None
        said = (stated or {}).get("status")
        asked = said in ("requested", "paused", "failed")
        returned_zero = bool(said == "paused" and type(stated.get("result")) is int and stated["result"] == 0
                             and int(audit.get("roctx_pause") or 0) >= 1)
        verified = (bool(native["verified"]) and returned_zero) if native is not None else None
        found: dict = {
            "rank": worker.get("rank"), "pid": worker["pid"], "range": region.get("name"),
            "pause_requested": asked, "call_returned_zero": returned_zero, "physically_verified": verified,
            "status": ("physically_verified" if verified else "call_returned_zero" if returned_zero else
                       "requested_not_returned" if said == "requested" else
                       "failed" if said in ("failed", "paused") else said or "not_recorded"),
            "range_closed_unix_ns": region.get("closed_unix_ns"),
            **{key: (stated or {}).get(key) for key in (
                "requested_unix_ns", "returned_unix_ns", "result", "reason")
               if (stated or {}).get(key) is not None},
            "audit_counts": {key: audit.get(key) for key in ("roctx_resume", "roctx_pause")
                             if audit.get(key) is not None},
            **({"native": native} if native is not None else {}),
            **({"dispatches_outside_roi": worker["dispatches_outside_roi"]}
               if worker.get("dispatches_outside_roi") is not None else {}),
        }
        if said == "paused" and not returned_zero:
            found["reason"] = ("the worker's audit counts no ROCTx pause call" if not int(audit.get("roctx_pause") or 0)
                               else f"the worker states a pause whose return is {(stated or {}).get('result')!r}, "
                                    "not the integer 0")
        if not returned_zero:
            why = {"requested_not_returned": "the pause call was made and had not returned when the worker's last "
                                             "audit was written (it hung, or the worker was ended inside it)",
                   "failed": "the pause call failed",
                   "not_recorded": ("the worker's range did not close" if region.get("closed_unix_ns") is None
                                    else "the worker recorded no pause after its range")}.get(
                       found["status"], f"the worker states the pause as {found['status']!r}")
            reasons.append(f"rank {found['rank']} (pid {found['pid']}): {why}"
                           + (f" ({found['reason']})" if found.get("reason") else ""))
        elif returned_zero and verified is False:
            reasons.append(f"rank {found['rank']} (pid {found['pid']}): the pause call returned 0 and the SDK's own "
                           "records do not show the stop: " + "; ".join(native.get("problems") or ["not verified"]))
        ranks.append(found)
    proved = [found for found in ranks if type(found["rank"]) is int]
    missing = sorted(set(range(expected)) - {found["rank"] for found in proved})
    if missing:
        reasons.append(f"rank(s) {', '.join(map(str, missing))}: no worker of the rank is there to show a pause")
    whole = bool(proved) and not missing
    returned = whole and all(found["call_returned_zero"] for found in proved)
    verified = returned and all(found["physically_verified"] is True for found in proved)
    status = "physically_verified" if verified else "call_returned_zero" if returned else "not_paused"
    limits: list[str] = []
    unresolved = [found for found in ranks if type(found["rank"]) is not int]
    for found in unresolved:
        limits.append(f"pid {found['pid']} opened an ROI range under no proved rank (its pause: {found['status']}): "
                      "it is counted for no rank and the pause is not claimed for every worker")
    if malformed:
        limits.append("file(s) of the audit directory that are no usable worker audit ("
                      + "; ".join(f"{item['file']}: {item['why']}" for item in malformed[:6])
                      + "): such a process may be a worker whose pause is not known")
    # An unreadable marker file may hide another worker's resume.
    unread = sorted({str(name) for found in ranks
                     for name in (found.get("native") or {}).get("marker_files_not_read_whole") or ()})
    if unread:
        limits.append("marker file(s) of the life that were not read whole (" + ", ".join(unread) + "): such a "
                      "file may hold a control row of a worker in the part that was not read, so a resume of "
                      "the collection after its range is not excluded")
    if limits:
        if any(not found["call_returned_zero"] for found in unresolved):
            status = "not_paused"
        elif status == "physically_verified":
            status = "call_returned_zero"
        reasons = [*reasons, *limits]

    def of(key: str) -> list:
        return sorted(found["rank"] for found in proved if found[key] is True)

    return {
        "requested": requested, "status": status,
        "left_unpaused": {"physically_verified": False, "call_returned_zero": None}.get(status, True),
        "ranks_requested": of("pause_requested"), "ranks_returned_zero": of("call_returned_zero"),
        "ranks_physically_verified": of("physically_verified"),
        "ranks": ranks, **({"reasons": reasons} if reasons and status != "physically_verified" else {}),
        **({"not_claimed_for_every_worker": limits} if limits else {}),
        "shown_by": "pause_requested and call_returned_zero: each worker's audit (terminal_pause of its ROI range: "
                    "the ROCTx pause call, its wall-clock times and return code, and the worker's count of pause "
                    "calls). physically_verified: the SDK's own roctxProfilerResume / roctxProfilerPause rows of "
                    "that worker against its measured range, as its ROI analysis read them; never by what "
                    "the driver asked for",
        "limits": "call_returned_zero says the call came back with 0, not that collection stopped. "
                  "physically_verified says the SDK recorded this worker's pause after its range under the "
                  "resume of the range, with no later resume; it is None for a worker without an ROI analysis",
    }


def _portable(value, root: Path):
    """Make paths within the capture relative so the capture can move."""
    base = str(root)
    if isinstance(value, dict):
        return {key: _portable(item, root) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable(item, root) for item in value]
    if isinstance(value, str) and base in value:
        if value == base:
            return "."
        if value.startswith(base + os.sep) and "\n" not in value and " " not in value[len(base):]:
            return Path(value[len(base) + 1:]).as_posix()
        return value.replace(base + os.sep, "").replace(base, ".")
    return value


def write_run_record(out: Path, run: dict) -> Path:
    path = Path(out) / RUN_RECORD
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(_portable(run, Path(out)), indent=1, default=str) + "\n")
    os.replace(temporary, path)
    return path


def _device_key(worker: dict):
    gpu_id = (worker.get("gpu_identity") or {}).get("gpu_id")
    return ("gpu_id", gpu_id) if gpu_id else None


def _roi_worker_ranks(workers: list[dict], expected: int) -> list[dict]:
    """Require a unique rank and device per worker. A lone worker may omit its rank."""
    problems: list[dict] = []
    for worker in workers:
        worker.update(rank=None, rank_source=None, rank_stated=worker["region_audit"].get("rank"))
    if expected == 1 and len(workers) == 1:
        stated = workers[0]["rank_stated"]
        if type(stated) is int and stated != 0:
            problems.append({"code": "rank_unresolved", "pid": workers[0]["pid"], "reason": (
                f"the only worker of a one-rank launch states rank {stated}")})
        else:
            workers[0].update(rank=0, rank_source=workers[0]["region_audit"].get("rank_source")
                              if stated == 0 else "the only worker of a one-rank launch")
        return problems
    stating: dict[int, list[dict]] = {}
    for worker in workers:
        stated = worker["rank_stated"]
        if type(stated) is not int:
            problems.append({"code": "rank_unresolved", "pid": worker["pid"], "reason": (
                f"the worker (pid {worker['pid']}) states no rank of its own; no rank is inferred from the order "
                "of pids or devices")})
        elif not 0 <= stated < expected:
            problems.append({"code": "rank_unresolved", "pid": worker["pid"], "reason": (
                f"the worker (pid {worker['pid']}) states rank {stated}, outside the {expected} rank(s) of the "
                "requested run")})
        else:
            stating.setdefault(stated, []).append(worker)
    resolved = []
    for rank, found in sorted(stating.items()):
        if len(found) > 1:
            problems += [{"code": "rank_unresolved", "pid": worker["pid"], "reason": (
                f"{len(found)} workers (pids {', '.join(str(other['pid']) for other in found)}) state rank {rank}")}
                for worker in found]
        else:
            resolved.append((rank, found[0]))
    devices: dict = {}
    for rank, worker in resolved:
        key = _device_key(worker)
        if key is not None:
            devices.setdefault(key, []).append((rank, worker))
    for rank, worker in resolved:
        others = devices.get(_device_key(worker), ())
        if len(others) > 1:
            problems.append({"code": "rank_device_conflict", "pid": worker["pid"], "reason": (
                f"ranks {', '.join(str(other_rank) for other_rank, _w in others)} ran on one physical device "
                f"({_device_key(worker)[1]}): a tensor-parallel launch has one device per rank")})
        else:
            worker.update(rank=rank, rank_source=worker["region_audit"].get("rank_source"))
    return problems


def _kineto_proof(worker: dict, audit: dict, trace_files: int, native_range: bool) -> dict:
    """Verify that the worker's profiling calls opened a native range without starting Kineto."""
    stated = audit.get("kineto") if isinstance(audit.get("kineto"), dict) else {}
    region = worker["region_audit"]
    exports = len(audit.get("trace_exports") or []) + len(audit.get("trace_paths") or [])
    checks = {
        "switch": stated.get("mode") == "off",
        "backend_guard_installed": audit.get("kineto_backend_guard") == "installed",
        "start_and_stop_in_this_worker": bool(int(stated.get("suppressed_starts") or 0) >= 1
                                              and int(stated.get("suppressed_stops") or 0) >= 1
                                              and region.get("opened") and region.get("closed_unix_ns") is not None),
        "no_backend_call": type(stated.get("backend_calls")) is int and stated["backend_calls"] == 0,
        "no_activity_export": exports == 0 and trace_files == 0,
        "native_profiler_idle": (region.get("profiler_enabled_at_open") is False
                                 and region.get("profiler_enabled_at_close") is False),
        "native_range_recorded": bool(native_range),
    }
    words = {"switch": "its audit does not state the counter-only switch",
             "backend_guard_installed": "the profiler backend guard is not shown installed in it",
             "start_and_stop_in_this_worker": "the profiler start and stop were not both turned into the boundary "
                                              "in this worker",
             "no_backend_call": f"{stated.get('backend_calls')!r} call(s) reached the profiler backend",
             "no_activity_export": f"{exports} activity export(s) of the worker and {trace_files} file(s) in the "
                                   "profiler output directory",
             "native_profiler_idle": "torch does not say its profiler was idle at the open and the close of the "
                                     f"range ({region.get('profiler_enabled_at_open')!r}, "
                                     f"{region.get('profiler_enabled_at_close')!r})",
             "native_range_recorded": "no completed native range of the worker is in the marker records"}
    problems = [words[name] for name, held in checks.items() if not held]
    return {"proved": not problems, **checks, "backend_calls": stated.get("backend_calls"),
            "suppressed_starts": stated.get("suppressed_starts"), "suppressed_stops": stated.get("suppressed_stops"),
            **({"problems": problems} if problems else {})}


def _roi_record(
    life_dir: Path, run: dict, roi: dict, targets: list[str], expected: int, log: Callable[[str], None],
    sums_by_pid: dict[int, dict],
) -> dict:
    """Validate worker audits and bind each measured range to its device and rank."""
    from profilelens.profile.kernel_names import replay_key
    from profilelens.profile.rocprofv3 import build_kernel_regex
    from profilelens.profile.dispatch_sums import RangeNotClosed, life_markers, worker_sums

    command = (run.get("workload") or {}).get("kind") == "command"
    life = (run.get("lives") or [{}])[0]
    passes = life.get("windows") or []
    workload = next((entry["workload"] for entry in passes if entry.get("workload")), None)
    record: dict = {
        **{key: roi.get(key) for key in ("label", "boundary", "delay_steps", "steps", "source")},
        "client_passes": sum(1 for entry in passes if entry.get("client_pass_seconds") is not None),
        "warmup_passes": 0 if command else None,
        "workload": workload,
        "targets": list(targets),
        "acquisition": {"mode": "selected_kernels", "kernels": len(targets),
                        "kernel_include_regex": build_kernel_regex(list(targets))},
        "kineto": {"mode": "not shown", "backend_calls": 0, "trace_files": 0, "suppressed_starts": 0,
                   "suppressed_stops": 0, "processes": 0, "ranks_proved": [], "ranks_not_proved": list(range(expected))},
        "closure": {"ranks_expected": expected, "ranks_opened": 0, "ranks_closed": 0, "all_ranks": False},
        "workers": [], "workers_unresolved": [], "gaps": [],
    }
    pause_requested = next((entry["terminal_pause"].get("requested") for entry in passes
                            if isinstance(entry.get("terminal_pause"), dict)), None)
    record["terminal_pause"] = {"requested": pause_requested, "status": "not_paused", "left_unpaused": True,
                                "ranks_requested": [], "ranks_returned_zero": [], "ranks_physically_verified": [],
                                "ranks": [], "reasons": ["no worker of the life was analysed"]}
    if not life.get("capture_dir"):
        record["gaps"].append({"code": "not_captured",
                               "reason": cause_line(str(life.get("error") or "the life was not served"))})
        return record
    # Resolve paths inside this capture even if the recorded directory has moved.
    capture_dir, trace_dir = life_dir / "capture", life_dir.parent / "torch_trace"
    audits, malformed = _read_audits(capture_dir)
    record["closure"]["rank_authority"] = {"authority": "request_workload_tp", "expected": expected,
                                            "proved": True, "run_id": run.get("run_id")}
    if malformed:
        record["gaps"].append({"code": "worker_audit_malformed", "reason": (
            f"{len(malformed)} file(s) of the life's audit directory are no usable worker audit ("
            + "; ".join(f"{item['file']}: {item['why']}" for item in malformed[:6])
            + "): they are used for nothing; what the other workers, the client and the counters recorded is kept, "
              "and the pause after the ROI is not reported as physically verified for every worker")})
    kineto = record["kineto"]
    stating = [audit["kineto"] for audit in audits if isinstance(audit.get("kineto"), dict)]
    kineto["processes"] = len(stating)
    for name in ("backend_calls", "suppressed_starts", "suppressed_stops"):
        kineto[name] = sum(int(found.get(name) or 0) for found in stating)
    # Native commands choose their own export paths, so check the worker audits.
    written = [] if command else [path for path in sorted(trace_dir.rglob("*")) if path.is_file()]
    traces = [str(path.relative_to(trace_dir)) for path in written if path.name.endswith((".json", ".json.gz"))]
    others = [str(path.relative_to(trace_dir)) for path in written if not path.name.endswith((".json", ".json.gz"))]
    if command:
        kineto["exports_judged_by"] = "the worker audits (a workload command writes where its own script says)"
    kineto["trace_files"] = len(traces)
    if traces:
        kineto["trace_file_names"] = traces[:20]
    if others:
        kineto["other_files"] = others[:20]
    if not stating or any(found.get("mode") != "off" for found in stating):
        record["gaps"].append({"code": "kineto_not_off", "reason": (
            "no worker audit states the counter-only switch" if not stating else
            "a worker audit states another Kineto mode than off")})
    if kineto["backend_calls"] or traces:
        record["gaps"].append({"code": "kineto_not_off", "reason": (
            f"{kineto['backend_calls']} call(s) reached the profiler backend (each was refused) and "
            f"{len(traces)} file(s) are in the profiler output directory of the life")})
    # Keep each worker's validation failure local to its rank.
    workers = _workers(audits)
    wanted = {replay_key(name) for name in targets}
    markers = None
    for worker in workers:
        region, pid = worker["region_audit"], worker["pid"]
        if region.get("closed_unix_ns") is None:
            continue
        try:
            markers = markers or life_markers(capture_dir)
            sums = worker_sums(capture_dir, pid, region["name"], wanted, markers=markers)
        except Exception as error:
            worker["issue"] = "roi_not_closed" if isinstance(error, RangeNotClosed) else "roi_analysis_failed"
            worker["error"] = f"{type(error).__name__}: {error}"
            continue
        sums_by_pid[pid] = sums
        worker.update(gpu_identity=sums["device"],
                      dispatches_outside_roi=sums["native"]["outside"],
                      terminal_pause_native=sums["terminal_pause_native"])
    record["gaps"].extend(_roi_worker_ranks(workers, expected))
    # Keep unranked workers for diagnostics only.
    resolved = sorted((worker for worker in workers if worker["rank"] is not None), key=lambda worker: worker["rank"])
    unresolved = sorted((worker for worker in workers if worker["rank"] is None), key=lambda worker: worker["pid"])
    ordered = [*resolved, *unresolved]
    for worker in ordered:
        rank, region, audit = worker["rank"], worker["region_audit"], worker["audit"]
        sums = sums_by_pid.get(worker["pid"])
        stated: dict = {
            "rank": rank, "rank_source": worker["rank_source"], "rank_stated": worker["rank_stated"],
            "pid": worker["pid"], "device": None,
            "region": {"name": region["name"], "start_ns": None, "end_ns": None,
                       "opened_unix_ns": region.get("opened_unix_ns"), "closed_unix_ns": region.get("closed_unix_ns"),
                       "device_synchronized": region.get("device_synchronized"),
                       "closed_on_opening_thread": region.get("closed_on_opening_thread")},
            "kineto_proof": _kineto_proof(worker, audit, len(traces), sums is not None),
            "kineto": audit.get("kineto"),
        }
        opened = sum(bool(item.get("opened")) for item in audit["roi_regions"])
        if opened > 1:
            stated["ranges_opened"] = opened
            record["gaps"].append({"code": "several_roi_ranges", "rank": rank, "reason": (
                f"the worker opened {opened} ranges; the first is reported as the ROI")})
        name = f"rank{rank}" if rank is not None else f"pid{worker['pid']}"
        if sums is None:
            status = worker.get("error", "the worker opened its ROI range and did not close it")
            record["gaps"].append({"code": worker.get("issue", "roi_not_closed"), "rank": rank, "reason": status})
        else:
            native, rows = sums["native"], sums["counter_records"]
            stated["region"].update(start_ns=sums["region"]["start_ns"], end_ns=sums["region"]["end_ns"])
            stated["device"] = sums["device"]
            stated.update(
                native_in_roi={"dispatches": native["dispatches"]},
                dispatches_in_roi=native["dispatches"], dispatches_outside_roi=native["outside"],
                dispatches_crossing_the_boundary=native["crossing"], kernel_names_in_roi=native["kernel_names"],
                counter_records_in_roi=rows["rows"], counter_records_outside_roi=rows["outside_rows"],
                counter_records_unreadable=rows["unreadable_rows"],
                dispatches_with_a_complete_counter_vector=rows["dispatches_accepted"],
                terminal_pause_native=sums["terminal_pause_native"],
                target_dispatches={symbol: {"dispatches": kernel["dispatches"], "counted": kernel["counted"],
                                            "malformed": kernel["malformed"], "uncounted": kernel["uncounted"]}
                                   for symbol, kernel in sums["kernels"].items()})
            beside = sorted(rows["not_selected"])
            if beside:
                stated["counter_kernels_not_selected"] = beside
                record["gaps"].append({"code": "selective_acquisition_not_effective", "rank": rank, "reason": (
                    f"counter records exist for {len(beside)} kernel(s) the include expression does not name: "
                    "the profiler did not restrict collection to the selected kernels")})
            found_keys = {kernel["key"] for kernel in sums["kernels"].values()}
            absent = [target for target in targets if replay_key(target) not in found_keys]
            if absent:
                record["gaps"].append({"code": "selected_kernels_missing_from_roi", "rank": rank, "kernels": absent,
                                       "reason": "a target kernel has no dispatch inside this rank's ROI range"})
            status = f"{native['dispatches']} dispatches inside, {native['outside']} outside"
        if rank is not None and not stated["kineto_proof"]["proved"]:
            record["gaps"].append({"code": "kineto_not_off", "rank": rank, "reason": (
                "the worker does not itself show a counter-only run: " + "; ".join(stated["kineto_proof"]["problems"]))})
        log(f"ROI {roi['label']} {name} (pid {worker['pid']}): {status[:200]}")
        record["workers" if rank is not None else "workers_unresolved"].append(stated)
    pause = record["terminal_pause"] = _terminal_pause(ordered, expected, pause_requested, malformed=malformed)
    for entry in passes:
        if entry.get("label") == roi["label"]:
            entry["left_unpaused"] = pause["left_unpaused"]
            entry["terminal_pause"] = {"requested": pause_requested, "status": pause["status"],
                                    "ranks_returned_zero": pause["ranks_returned_zero"],
                                       "ranks_physically_verified": pause["ranks_physically_verified"]}
    if pause_requested and pause["status"] not in ("physically_verified", "call_returned_zero"):
        record["gaps"].append({"code": "terminal_pause_not_shown", "reason": (
            "the collection is not shown to have been paused after the ROI range on every rank: "
            + "; ".join(pause.get("reasons") or ["no worker shows a returned pause call"])
            + ": what the workers ran after their range was still open to the collector (it is counted as "
              "outside the range and is in no row)")})
    elif pause_requested and pause["status"] == "call_returned_zero" and pause.get("not_claimed_for_every_worker"):
        record["gaps"].append({"code": "terminal_pause_not_verified", "reason": (
            "the pause after the ROI is not reported as physically verified for every worker: "
            + "; ".join(pause["not_claimed_for_every_worker"]))})
    elif pause_requested and pause["status"] == "call_returned_zero" and any(
            found["physically_verified"] is False for found in pause["ranks"]):
        record["gaps"].append({"code": "terminal_pause_not_verified", "reason": (
            "every worker's pause call returned 0 and the SDK's own records do not show the stop on every rank: "
            + "; ".join(pause.get("reasons") or ["not verified"]))})
    log(f"terminal pause after ROI {roi['label']}: {pause['status']} (asked for: {pause_requested}; returned 0 on "
        f"rank(s) {pause['ranks_returned_zero']}; natively verified on rank(s) {pause['ranks_physically_verified']})")
    ranks = set(range(expected))
    opened = sorted(worker["rank"] for worker in record["workers"])
    closed = sorted(worker["rank"] for worker in record["workers"] if worker["region"]["end_ns"] is not None)
    record["closure"].update(
        ranks_opened=len(opened), ranks_closed=len(closed), all_ranks=set(closed) == ranks,
        ranks={"expected": sorted(ranks), "opened": opened, "closed": closed,
               "missing": sorted(ranks - set(opened)), "workers_without_a_proved_rank": len(unresolved)},
        shown_by="each worker's audit (its own rank, range opened / closed) and its completed pl_region row in "
                 "the worker's marker_api_trace.csv; a rank is one the worker states itself, never an order")
    if ranks - set(opened):
        record["gaps"].append({"code": "roi_not_opened", "reason": (
            f"rank(s) {', '.join(map(str, sorted(ranks - set(opened))))} of the {expected} expected opened no ROI "
            f"range under a proved rank ({len(unresolved)} worker(s) without a proved rank)")})
    proved = sorted(worker["rank"] for worker in record["workers"] if worker["kineto_proof"]["proved"])
    kineto.update(ranks_proved=proved, ranks_not_proved=sorted(ranks - set(proved)))
    if set(proved) == ranks and not kineto["backend_calls"] and not traces and stating and all(
            found.get("mode") == "off" for found in stating):
        kineto["mode"] = "off"
    absent = sorted(ranks - set(proved) - {found.get("rank") for found in record["gaps"]
                                           if found["code"] == "kineto_not_off"})
    if absent:
        record["gaps"].append({"code": "kineto_not_off", "reason": (
            f"rank(s) {', '.join(map(str, absent))}: no worker of the rank is there to prove a counter-only run "
            "(a missing audit is not a zero)")})
    return record


def finalize_capture(out: Path, run: dict, *, log: Callable[[str], None] = print) -> dict[int, dict]:
    """Finish a verified live capture and return the raw reductions indexed by worker PID."""
    roi = run["roi"]
    expected = (roi.get("closure") or {}).get("ranks_expected")
    if roi.get("pending_analysis") is not True or type(expected) is not int or expected < 1:
        raise ValueError("expected a pending live capture with a positive rank count")
    sums_by_pid: dict[int, dict] = {}
    run["roi"] = _roi_record(out / "life0", run, roi, roi["targets"], expected, log, sums_by_pid)
    failed = run["lives"][0].get("error")
    if failed and not any(gap["code"] == "not_captured" for gap in run["roi"]["gaps"]):
        run["roi"]["gaps"].insert(0, {"code": "not_captured", "reason": cause_line(failed)})
    write_run_record(out, run)
    closure, kineto = run["roi"]["closure"], run["roi"]["kineto"]
    log(f"ROI capture written: {closure['ranks_closed']} of {closure['ranks_expected']} rank(s) closed the ROI; "
        f"Kineto {kineto['mode']} (backend calls {kineto['backend_calls']}, trace files {kineto['trace_files']})")
    for gap in run["roi"]["gaps"]:
        log(f"ROI gap {gap['code']}" + (f" (rank {gap['rank']})" if gap.get("rank") is not None else "")
            + f": {str(gap['reason'])[:200]}")
    return sums_by_pid
