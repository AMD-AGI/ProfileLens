# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validate a fixed-window request and resolve paths relative to its JSON file."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

REQUEST_SCHEMA = "profilelens-request/4"
RESULT_SCHEMA = "profilelens-result/3"
_LABEL = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
COUNTER_MODES = ("caller", "reuse", "none")
ROI_SOURCES = ("measured_load_after_warmup", "configured")
ANALYZERS = ("tracelens", "profilelens")
ANALYZER_STATUSES = ("ok", "failed")


class RequestError(ValueError):
    """Invalid request document."""


class OriginalExportUnreadable(RequestError):
    """The original workload produced an unreadable trace export."""

    def __init__(self, message: str, *, path: Path, rank: int | None = None) -> None:
        super().__init__(message)
        self.path, self.rank = path, rank
        self.problems = {}


@dataclass(frozen=True)
class TraceFile:
    rank: int
    given: str  # Path as supplied by the caller
    path: Path


@dataclass(frozen=True)
class RecordedWindow:
    label: str
    traces: tuple[TraceFile, ...]
    missing_ranks: tuple[int, ...] = ()


@dataclass(frozen=True)
class Counters:
    mode: str
    reuse: Path | None = None


@dataclass(frozen=True)
class Request:
    out: Path
    window: RecordedWindow
    counters: Counters
    sha256: str
    run_id: str | None = None
    workload: dict = field(default_factory=dict)
    observations_root: Path | None = None
    top_k: int = 3
    title: str = "ProfileLens Kernel Report"
    roi: dict | None = None
    targets_path: Path | None = None
    analyzer: dict | None = None


def _object(value: Any, what: str, known: Sequence[str], *, required: Sequence[str] = ()) -> dict:
    if not isinstance(value, dict):
        raise RequestError(f"{what} must be a JSON object")
    unknown = sorted(set(value) - set(known))
    if unknown:
        raise RequestError(f"{what}: unknown key(s) {', '.join(unknown)} (known: {', '.join(known)})")
    missing = [name for name in required if value.get(name) is None]
    if missing:
        raise RequestError(f"{what}: {', '.join(missing)} is required")
    return value


def _integer(value: Any, what: str, *, least: int | None = None) -> int:
    if type(value) is not int or (least is not None and value < least):
        raise RequestError(f"{what} must be an integer" + (f" >= {least}" if least is not None else ""))
    return value


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise RequestError(f"{what} must be a non-empty string")
    return value


def _label(value: Any, what: str) -> str:
    if not isinstance(value, str) or not _LABEL.match(value):
        raise RequestError(f"{what} must be a label of 1 to 64 characters A-Z a-z 0-9 _ . - (got {value!r})")
    return value


def _path(base: Path, value: Any, what: str) -> Path:
    path = Path(_text(value, what))
    return path if path.is_absolute() else base / path


def _opaque(value: Any, what: str) -> dict:
    if not isinstance(value, dict):
        raise RequestError(f"{what} must be a JSON object")
    return dict(value)


def check_original_export(path: Path, what: str, *, rank: int | None = None) -> None:
    from profilelens.trace.processor import check_export

    if path.suffix.lower() == ".csv":
        raise RequestError(f"{what}: {path.name} is a CSV. Supply the original Kineto export.")
    if path.is_file():
        try:
            check_export(path)
        except (ValueError, OSError) as error:
            raise OriginalExportUnreadable(f"{what}: {path.name} {error}", path=path, rank=rank) from error


def _window(entry: Any, what: str, base: Path, *, prepared: bool) -> RecordedWindow:
    entry = _object(entry, what, ("label", "traces", "missing_ranks"), required=("label", "traces"))
    label = _label(entry["label"], f"{what}.label")
    if not isinstance(entry["traces"], list):
        raise RequestError(f"{what}.traces must be a list of {{\"rank\", \"path\"}} (empty: no export is left)")
    traces: dict[int, TraceFile] = {}
    owners: dict[Path, int] = {}
    errors = {}
    for number, item in enumerate(entry["traces"]):
        where = f"{what}.traces[{number}]"
        item = _object(item, where, ("rank", "path"), required=("rank", "path"))
        rank = _integer(item["rank"], f"{where}.rank", least=0)
        if rank in traces:
            raise RequestError(f"{what}: rank {rank} has two traces")
        path = _path(base, item["path"], f"{where}.path")
        resolved = path.resolve()
        same = owners.get(resolved)
        if same is not None:
            raise RequestError(f"{what}: ranks {same} and {rank} name one file ({item['path']}); every rank has "
                               "its own export, a rank without one is left out")
        # Finalization can use the prepared ranking after the original exports move.
        if not prepared:
            try:
                check_original_export(path, where, rank=rank)
            except OriginalExportUnreadable as error:
                errors[rank] = error
        owners[resolved] = rank
        traces[rank] = TraceFile(rank=rank, given=item["path"], path=path)
    if errors:
        first = next(iter(errors.values()))
        first.problems = {rank: str(problem) for rank, problem in errors.items()}
        raise first
    missing = entry.get("missing_ranks", [])
    if not isinstance(missing, list):
        raise RequestError(f"{what}.missing_ranks must be a list of the ranks that ran and left no export")
    absent: set[int] = set()
    for number, item in enumerate(missing):
        rank = _integer(item, f"{what}.missing_ranks[{number}]", least=0)
        if rank in traces or rank in absent:
            raise RequestError(f"{what}.missing_ranks: rank {rank} is listed twice or also has a trace")
        absent.add(rank)
    return RecordedWindow(label=label, traces=tuple(traces[rank] for rank in sorted(traces)),
                          missing_ranks=tuple(sorted(absent)))


def checked_roi(roi: dict) -> dict:
    from profilelens.profile.capture import checked_roi as validate

    try:
        return validate(roi)
    except ValueError as exc:
        raise RequestError(str(exc)) from exc


def _roi(document: dict, base_dir: Path) -> tuple[dict, Path | None, dict | None]:
    roi, targets, analyzer = document["roi"], document.get("targets"), document.get("analyzer")
    roi = _object(roi, "roi", ("label", "boundary", "delay_steps", "steps", "source"), required=("boundary",))
    roi = checked_roi(roi)
    roi["source"] = roi.get("source") or ROI_SOURCES[0]
    if roi["source"] not in ROI_SOURCES:
        raise RequestError(f"roi.source must be one of {', '.join(ROI_SOURCES)}")
    if analyzer is not None:
        _object(analyzer, "analyzer", ("requested", "status", "reason"), required=("requested", "status"))
        if analyzer["requested"] not in ANALYZERS:
            raise RequestError("analyzer.requested must be tracelens or profilelens")
        if analyzer["status"] not in ANALYZER_STATUSES:
            raise RequestError("analyzer.status must be ok or failed")
        if analyzer["status"] == "failed":
            if analyzer["requested"] != "tracelens":
                raise RequestError("Only an external analyzer can report failure")
            _text(analyzer.get("reason"), "analyzer.reason")

    external = (analyzer or {}).get("requested") == "tracelens" and analyzer["status"] == "ok"
    path = None
    if targets is not None:
        _object(targets, "targets", ("path",), required=("path",))
        if not external:
            raise RequestError("targets: a target table goes with the analyzer that delivered it")
        path = _path(base_dir, targets["path"], "targets.path")
    elif external:
        raise RequestError("analyzer: tracelens with status ok needs targets")
    return roi, path, analyzer


def parse_request(document: Any, *, base_dir: Path, sha256: str, prepared: bool = False) -> Request:
    _object(document, "the request", ("schema", "out", "run_id", "workload", "window", "counters",
                                      "observations", "report", "roi", "targets", "analyzer"),
            required=("schema", "out", "window", "roi"))
    if document["schema"] != REQUEST_SCHEMA:
        raise RequestError(f"expected request schema {REQUEST_SCHEMA}")
    base_dir = Path(base_dir)
    window = _window(document["window"], "window", base_dir, prepared=prepared)
    roi, targets_path, analyzer = _roi(document, base_dir)
    workload = _opaque(document.get("workload", {}), "workload")
    run_id = document.get("run_id")
    counters = _object(document.get("counters", {}), "counters", ("mode", "reuse"))
    mode = counters.get("mode", "none")
    if mode not in COUNTER_MODES:
        raise RequestError("counters.mode must be caller, reuse or none")
    if mode != "none":
        _text(run_id, "run_id")
        if workload.get("framework") not in ("vllm", "sglang"):
            raise RequestError("workload.framework must be vllm or sglang")
        if workload.get("client", "fixed") not in ("fixed", "client_command", "command"):
            raise RequestError("workload.client must be fixed, client_command or command")
        _integer(workload.get("tp"), "workload.tp", least=1)
    elif run_id is not None:
        _text(run_id, "run_id")
    reuse = _path(base_dir, counters.get("reuse"), "counters.reuse") if mode == "reuse" else None
    if not reuse and "reuse" in counters:
        raise RequestError("only counters.mode reuse accepts counters.reuse")
    observations = document.get("observations")
    if observations is not None:
        _object(observations, "observations", ("root",), required=("root",))
    report = _object(document.get("report", {}), "report", ("top_k", "title"))
    title = _text(report.get("title", "ProfileLens Kernel Report"), "report.title").strip()
    if not title or not title.isprintable() or len(title) > 120:
        raise RequestError("report.title must be a single line of 1 to 120 printable characters")
    return Request(
        out=_path(base_dir, document["out"], "out"), run_id=run_id, sha256=sha256,
        workload=workload, window=window, counters=Counters(mode=mode, reuse=reuse),
        observations_root=_path(base_dir, observations["root"], "observations.root") if observations else None,
        title=title, top_k=_integer(report.get("top_k", 3), "report.top_k", least=1),
        roi=roi, targets_path=targets_path, analyzer=analyzer,
    )


def load_request(path: Path, *, prepared: bool = False) -> Request:
    path = Path(path)
    try:
        data = path.read_bytes()
        document = json.loads(data)
    except OSError as error:
        raise RequestError(f"{path}: the request cannot be read ({error})") from error
    except ValueError as error:
        raise RequestError(f"{path}: the request is not JSON ({error})") from error
    return parse_request(document, base_dir=path.resolve().parent, sha256=hashlib.sha256(data).hexdigest(),
                         prepared=prepared)
