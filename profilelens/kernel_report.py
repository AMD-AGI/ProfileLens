# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Prepare and finalize a kernel report from trace analysis and counter data."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any, Callable

from profilelens.profile._proc_utils import cause_line, stop as stop
from profilelens.request import RESULT_SCHEMA, OriginalExportUnreadable, Request, RequestError
from profilelens.targets import TARGETS_NAME, Targets, load_targets, targets_of_ranking, verify_targets, write_targets
from profilelens.profile.trace_observer import sha256_of
from profilelens.trace.processor import TraceProcessorUnavailable
from profilelens.trace.ranking import rank_kernels

RESULT_NAME = "result.json"
REPORT_DATA_NAME = "report.json"
EXIT_CODES = {"complete": 0, "partial": 0, "failed": 2, "interrupted": 130}
EXIT_NO_TRACE_PROCESSOR = 3


class Interrupted(BaseException):
    """SIGINT or SIGTERM arrived."""


def _log(message: str) -> None:
    print(f"[kernel-report] {message}", file=sys.stderr, flush=True)


def _replace(path: Path, data: str | bytes) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    os.replace(temporary, path)


def write_result(out: Path, result: dict) -> Path:
    """Publish the checkpoint or final manifest atomically."""
    _replace(out / RESULT_NAME, json.dumps(result, indent=1, default=str) + "\n")
    return out / RESULT_NAME


def gap(code: str, reason: str, *, window: str | None = None, scope: str | None = None,
        rank: int | None = None) -> dict:
    return {"code": code, "window": window, "scope": scope, "rank": rank, "reason": reason}


def _empty(out: Path) -> Path:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise RequestError(f"out: {out} exists and is not an empty directory")
    out.mkdir(parents=True, exist_ok=True)
    return out


def unreadable_export_result(request_path: Path, error: OriginalExportUnreadable) -> tuple[dict, Path] | None:
    """Report unreadable exports without reopening the traces."""
    from profilelens import __version__

    request_path = Path(request_path)
    try:
        data = request_path.read_bytes()
        document = json.loads(data)
        out = Path(str(document["out"]))
        listed = [(document["window"]["label"], item) for item in document["window"]["traces"]]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    base = request_path.resolve().parent
    out = out if out.is_absolute() else base / out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        return None
    exports = []
    for label, item in listed:
        path = Path(str(item.get("path")))
        path = path if path.is_absolute() else base / path
        stated = {"window": label, "rank": item.get("rank"), "path": str(item.get("path")),
                  "bytes": path.stat().st_size if path.is_file() else None, "readable": path.is_file(),
                  "problem": None if path.is_file() else "no such file"}
        problem = error.problems.get(item.get("rank"))
        if problem:
            stated.update(readable=False, problem=problem)
        exports.append(stated)
    unreadable = [item for item in exports if item["bytes"] is not None and not item["readable"]]
    absent = [item for item in exports if item["bytes"] is None]
    counters, analyzer = document.get("counters"), document.get("analyzer")
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA, "final": True, "status": "failed",
        "gaps": [gap("original_export_unreadable", (
            f"{len(unreadable)} of the {len(exports)} original export(s) the request names cannot be read: "
            + "; ".join(f"rank {item['rank']}: {Path(item['path']).name} ({item['bytes']} bytes): {item['problem']}"
                        for item in unreadable)
            + (f"; {len(absent)} more are not there (rank " + ", ".join(str(item["rank"]) for item in absent) + ")"
               if absent else "")
            + ": nothing is ranked and no counter run is started; the benchmark's own metrics stand"),
            rank=getattr(error, "rank", None))],
        "report": None, "evidence": None, "request_sha256": hashlib.sha256(data).hexdigest(),
        "run_id": document.get("run_id"), "profilelens_version": __version__,
        "analyzer": dict(analyzer) if isinstance(analyzer, dict) else None,
        "ranking": {"owner": None, "targets": None, "targets_sha256": None},
        "counters": {"mode": (counters or {}).get("mode") if isinstance(counters, dict) else None, "started": False},
        "original_exports": exports, "errors": [f"original export: {error}"]}
    out.mkdir(parents=True, exist_ok=True)
    write_result(out, result)
    return result, out


def _table(request: Request, out: Path, result: dict, targets: Targets | None, log) -> Targets | None:
    """Use the verified external ranking or rank all traces once with Perfetto."""
    from profilelens import __version__

    window, label = request.window, request.roi["label"]
    traces = {trace.rank: trace.path for trace in window.traces}
    traces.update({rank: None for rank in window.missing_ranks})
    log(f"window {window.label}: {len(traces)} rank(s), {label}")
    if targets is not None:
        _replace(out / TARGETS_NAME, targets.data)  # Preserve the verified bytes.
        result["analyzer"] = {"engine": targets.owner, "version": targets.analyzer.get("version"),
                              "native_reader": "not used: the target table owns the original analysis"}
        result["ranking"].update(targets=TARGETS_NAME, targets_sha256=targets.sha256,
                                 source=Path(os.path.relpath(targets.path, out.resolve())).as_posix())
        result["gaps"] += [gap("no_original_trace", f"rank {rank} ran in this window and left no original export",
                               window=window.label, rank=rank) for rank in window.missing_ranks]
        table = targets
    else:
        ranked = rank_kernels(traces)
        analyzer = dict(ranked.analyzer)
        if analyzer.get("binary"):
            log(f"trace processor: {analyzer['binary']} ({analyzer.get('binary_source')}, {analyzer.get('version')})")
        slices: dict[str, int] = {}
        for trace in ranked.traces:
            for category, count in trace.slices.items():
                slices[category] = slices.get(category, 0) + count
        result["analyzer"] = {"engine": "perfetto", "version": analyzer.get("version"),
                              "binary_source": analyzer.get("binary_source"), "slices": dict(sorted(slices.items())),
                              **({"import_errors": analyzer["import_errors"]} if analyzer.get("import_errors") else {})}
        facts = {trace.rank: trace for trace in ranked.traces}
        for entry in result["recorded_windows"][0]["traces"]:
            found = facts.get(entry["rank"])
            entry.update(sha256=found.sha256 if found else None)
        result["gaps"] += [gap(trace.code, trace.reason or "", window=window.label, rank=trace.rank)
                           for trace in ranked.traces if trace.status != "ok"]
        if not ranked.with_data():
            if not ranked.traces:
                result["gaps"].append(gap(
                    "no_original_trace", "the request lists no original export of this recorded window (no trace "
                    "and no missing rank): nothing can be ranked", window=window.label))
            return None
        stated = {"tool": "profilelens", "version": __version__, "trace_processor": analyzer.get("version"),
                  "command": ["profilelens", "kernel-report"]}
        table = write_targets(out, targets_of_ranking(
            ranked, request.roi, request.top_k, stated,
            given={trace.rank: trace.given for trace in window.traces}))
        result["ranking"].update(owner="profilelens", analyzer=stated, targets=TARGETS_NAME,
                                 targets_sha256=table.sha256)
    result["roi"]["ranks"] = dict(table.ranks)
    return table


def _prepared(request: Request) -> tuple[dict, Targets]:
    """Resume only a checkpoint for this exact request."""
    try:
        saved = json.loads((request.out / RESULT_NAME).read_bytes())
    except (OSError, ValueError) as exc:
        raise RequestError(f"cannot read prepared result: {exc}") from exc
    if (not isinstance(saved, dict) or saved.get("schema") != RESULT_SCHEMA
            or saved.get("status") != "prepared" or saved.get("final") is not False
            or saved.get("request_sha256") != request.sha256 or saved.get("run_id") != request.run_id
            or not isinstance(saved.get("capture_plan"), dict)
            or not isinstance(saved.get("ranking"), dict)):
        raise RequestError("finalize requires the unfinished prepared result of this request")
    table = load_targets(request.out / TARGETS_NAME)
    ranking = saved["ranking"]
    if (ranking.get("targets") != TARGETS_NAME or ranking.get("targets_sha256") != table.sha256
            or ranking.get("owner") != table.owner or table.top_k != request.top_k
            or table.owner != (request.analyzer or {}).get("requested", "profilelens")):
        raise RequestError("the prepared target table has changed")
    return saved, table


def run(request: Request, *, log: Callable[[str], None] = _log,
        stage: str | None = None) -> tuple[int, dict]:
    from profilelens import __version__, counter_stage, report_data, report_html

    if stage is not None and (stage not in ("prepare", "finalize") or request.counters.mode != "caller"):
        raise RequestError("--prepare and --finalize require counters.mode=caller")
    out = request.out
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA, "final": False, "status": "running", "pid": os.getpid(), "gaps": [],
        "report": None, "evidence": None, "request_sha256": request.sha256, "run_id": request.run_id,
        "profilelens_version": __version__, "ranking": {"owner": None, "targets": None, "targets_sha256": None},
        "counters": {"mode": request.counters.mode, "offline": request.counters.mode == "reuse", "hardware": None},
        "errors": []}

    def finish(status: str, code: int) -> tuple[int, dict]:
        result.update(final=True, status=status)
        result.pop("pid", None)
        result.pop("capture_plan", None)
        write_result(out, result)
        return code, result

    asked = request.analyzer or {}
    window, label = request.window, request.roi["label"]
    table: Targets | None = None
    if stage == "finalize":
        result, table = _prepared(request)
    else:
        targets = load_targets(request.targets_path) if request.targets_path is not None else None
        if targets is not None and targets.owner != asked.get("requested"):
            raise RequestError(f"targets: the table is of {targets.owner} and the request says the analyzer asked for "
                               f"is {asked.get('requested')}; exactly one analyzer owns the ranking of a run")
        if targets is not None:
            digests: dict[int, str] = {}
            for trace in window.traces:
                try:
                    digests[trace.rank] = sha256_of(Path(trace.path))
                except OSError as error:
                    raise RequestError(f"targets: the export of rank {trace.rank} the table must be checked against "
                                       f"cannot be read ({error})") from error
            verify_targets(targets, roi=request.roi, top_k=request.top_k, exports=digests,
                           missing_ranks=window.missing_ranks)
        _empty(out)
        result.update({
            "analyzer": {"engine": "tracelens" if asked.get("requested") == "tracelens" else "perfetto"},
            "recorded_windows": [{"label": window.label,
                                  "traces": [{"rank": trace.rank, "path": trace.given} for trace in window.traces],
                                  **({"missing_ranks": list(window.missing_ranks)} if window.missing_ranks else {})}],
            "roi": dict(request.roi),
            "ranking": {"owner": targets.owner if targets is not None else asked.get("requested") or "profilelens",
                        "analyzer": dict(targets.analyzer) if targets is not None else None,
                        "targets": None, "targets_sha256": None}})
        write_result(out, result)

    def said(code: str, reason: str) -> None:
        result["gaps"].append(gap(code, reason, window=window.label, scope=label))

    prepared_plan = None
    if stage == "finalize":
        # Use the prepared observations even if replay overwrote the trace files.
        prepared_plan = {}
        try:
            plan = (out / "capture" / "plan.json").read_bytes()
            if hashlib.sha256(plan).hexdigest() == result["capture_plan"].get("sha256"):
                prepared_plan = json.loads(plan)
        except (OSError, ValueError):
            pass  # read_capture reports invalid plans.

    def publish(table: Targets, replay: dict | None) -> None:
        document, report_gaps = report_data.build(
            request, table, replay, prepared=prepared_plan,
        )
        for found in report_gaps:
            said(found["code"], found["reason"])

        # Save the measurements before rendering either view.
        data = report_data.sidecar(document, table, None)
        _replace(out / REPORT_DATA_NAME, json.dumps(data, indent=1) + "\n")
        result["evidence"] = REPORT_DATA_NAME
        try:
            markdown, image, chart_error = report_html.render_markdown(document, title=request.title)
            if image:
                _replace(out / report_html.IMAGE_NAME, image)
            if chart_error:
                said("roofline_chart_unavailable", cause_line(str(chart_error)))
            _replace(out / report_html.MARKDOWN_NAME, markdown)
            result["report"] = report_html.MARKDOWN_NAME
            page = report_html.to_html(markdown, title=request.title, image=image)
            _replace(out / report_html.REPORT_NAME, page)
            result["report"] = report_html.REPORT_NAME
        except Exception as error:
            said("report_render_failed", cause_line(f"{type(error).__name__}: {error}"))
        finally:
            if result["report"]:
                data["report"] = result["report"]
                _replace(out / REPORT_DATA_NAME, json.dumps(data, indent=1) + "\n")

    if asked.get("status") == "failed":
        # Never silently substitute another ranker.
        result["ranking"] = {"owner": None, "requested": asked["requested"], "status": "failed",
                             "reason": asked.get("reason"), "targets": None, "targets_sha256": None}
        said("analyzer_failed", f"the requested analyzer {asked['requested']} delivered no target table "
             f"({asked.get('reason')}): ProfileLens ranks nothing in its place and starts no counter run; the "
             "benchmark's own metrics stand")
        log(f"analyzer {asked['requested']} failed: nothing ranked")
        return finish("failed", EXIT_CODES["failed"])

    def interrupted(number, _frame):
        raise Interrupted(signal.Signals(number).name)

    previous = {}
    for number in (signal.SIGINT, signal.SIGTERM):
        try:
            previous[number] = signal.signal(number, interrupted)
        except ValueError:  # Only the main thread can install signal handlers.
            pass
    try:
        try:
            if table is None:
                table = _table(request, out, result, targets, log)
        except TraceProcessorUnavailable as error:
            result["gaps"].append(gap("trace_processor_unavailable", str(error)))
            result["errors"].append(str(error))
            return finish("failed", EXIT_NO_TRACE_PROCESSOR)
        if table is None:
            if not result["gaps"]:
                result["gaps"].append(gap("no_original_trace", "no rank of the recorded window has an original "
                                          "export that can be ranked", window=window.label))
            return finish("failed", EXIT_CODES["failed"])
        if stage == "prepare":
            result["capture_plan"] = counter_stage.prepare_caller(request, table, log)
            result.pop("pid", None)
            result["status"] = "prepared"
            write_result(out, result)  # Publish the checkpoint after the plan is complete.
            return 0, result

        replay = None
        if request.counters.mode != "none":
            # Keep the checkpoint until finalization succeeds.
            if stage is None:
                write_result(out, {**result, "status": "partial", "gaps": result["gaps"] + [gap(
                    "counters_pending", "kernel ranking is complete and counter analysis is pending")]})
            stated = len(result["gaps"])
            try:
                replay = counter_stage.read_capture(request, table, result, log=log)
            except Exception as error:  # noqa: BLE001 - keep the ranking if capture fails
                cause = cause_line(f"{type(error).__name__}: {error}")
                result["errors"].append(f"counters: {cause}")
                del result["gaps"][stated:]  # Discard diagnostics from the unfinished stage.
                said("counters_unavailable", "the counter stage ended with an error it does not expect ("
                     f"{cause}); the report has the original columns only")
        publish(table, replay)
        return finish("complete" if not result["gaps"] else "partial", EXIT_CODES["partial"])
    except Interrupted as error:
        end_trace_processors()
        result["errors"].append(f"interrupted by {error}")
        said("interrupted", f"Analysis interrupted by {error}")
        if stage != "prepare" and table is not None and not result["evidence"]:
            publish(table, None)
        return finish("interrupted", EXIT_CODES["interrupted"])
    except Exception as error:
        end_trace_processors()
        cause = cause_line(f"{type(error).__name__}: {error}")
        result["errors"].append(cause)
        said("report_failed", cause)
        status = "partial" if result["evidence"] else "failed"
        return finish(status, EXIT_CODES[status])
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def end_trace_processors() -> list[int]:
    """Stop trace processors left running after an interrupted load."""
    ended = []
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            parent = int((entry / "stat").read_text().rsplit(")", 1)[1].split()[1])
            if parent == os.getpid() and (entry / "comm").read_text().startswith("trace_processor"):
                os.kill(int(entry.name), signal.SIGTERM)
                ended.append(int(entry.name))
        except (OSError, ValueError, IndexError):
            continue
    return ended
