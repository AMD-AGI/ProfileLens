# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Match per-window observations to their original trace exports."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from profilelens.profile._worker_shim._pl_graph import list_digest as _list_digest

SETUP_SCHEMA = "profilelens-trace-setup/1"
SETUP_RESULT_SCHEMA = "profilelens-trace-setup-result/1"
EXPORT_SCHEMA = "profilelens-trace-export/1"
OBSERVER_RECORD = "observer.json"

OBSERVER_ENV = "PROFILELENS_TRACE_OBSERVER"
# Clear inherited counter controls before recording the original trace.
STANDALONE_CONTROLS = (
    "PROFILELENS_PHASE2", "PROFILELENS_EXIT_GRACE_SECONDS", "PROFILELENS_EXIT_WAIT_SECONDS", "PROFILELENS_ARM_FILE",
    "PROFILELENS_GRAPH_PLAN", "PROFILELENS_ROCPROF_FINALIZE",
)
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")


class TraceObserverError(ValueError):
    """The worker hook setup or evidence directory is invalid."""


def shim_dir() -> Path:
    return Path(__file__).resolve().parent / "_worker_shim"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_trace(setup: Any, *, standalone: bool = False) -> dict:
    """Prepare worker hooks while preserving caller-supplied profiler settings."""
    if not isinstance(setup, dict):
        raise TraceObserverError("the setup must be a JSON object")
    if setup.get("schema") != SETUP_SCHEMA:
        raise TraceObserverError(f"the setup must have schema {SETUP_SCHEMA!r} (got {setup.get('schema')!r})")
    unknown = sorted(set(setup) - {"schema", "run_id", "evidence_root", "framework", "ranks",
                                   "profiler_settings", "caller"})
    if unknown:
        raise TraceObserverError(f"unknown setup keys: {', '.join(unknown)}")
    run_id = setup.get("run_id")
    if not isinstance(run_id, str) or not _RUN_ID.match(run_id):
        raise TraceObserverError("run_id must be 1-120 characters of letters, digits, '.', '_' or '-'")
    root_text = setup.get("evidence_root")
    if not isinstance(root_text, str) or not os.path.isabs(root_text):
        raise TraceObserverError("evidence_root must be an absolute path")
    settings = setup.get("profiler_settings", "preserve")
    if settings != "preserve":
        raise TraceObserverError(
            "profiler_settings: only 'preserve' is supported (the caller's profiler runs with the settings "
            "the caller resolved; this interface changes none)")
    ranks = setup.get("ranks", 1)
    if type(ranks) is not int or ranks < 1:
        raise TraceObserverError("ranks must be a positive integer")
    root = Path(root_text)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise TraceObserverError(
            f"evidence_root {root} is not an empty directory: every run needs a root of its own (records of "
            "an earlier run would be read as this run's)")
    shim = shim_dir()
    shim_file = shim / "sitecustomize.py"
    helpers = [shim / name for name in ("_pl_types.py", "_pl_graph.py")]
    for source in (shim_file, *helpers):
        if not source.is_file():
            raise TraceObserverError(f"the worker shim is not installed with this ProfileLens: {source}")
    directories = {name: str(root / name) for name in ("audit", "dtype", "exports")}
    for path in directories.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    from profilelens import __version__

    result = {
        "schema": SETUP_RESULT_SCHEMA,
        "status": "ready",
        "run_id": run_id,
        "evidence_root": str(root),
        "framework": setup.get("framework"),
        "ranks": None if standalone else ranks,
        "environment": {
            "set": {
                OBSERVER_ENV: "standalone" if standalone else "1",
                "PROFILELENS_OBSERVER_RUN_ID": run_id,
                "PROFILELENS_AUDIT_DIR": directories["audit"],
                "PROFILELENS_DTYPE_DIR": directories["dtype"],
                "PROFILELENS_EXPORT_DIR": directories["exports"],
            },
            "prepend_path": {"PYTHONPATH": [str(shim)]},
            "unset": [*STANDALONE_CONTROLS, "PROFILELENS_KINETO"],
        },
        "apply_to": "the workload and its workers" if standalone else "the server or native workload process only",
        "shim": {"dir": str(shim), "file": str(shim_file), "sha256": sha256_of(shim_file),
                 "helpers": {source.name: sha256_of(source) for source in helpers}},
        "directories": directories,
        "instrumentation": {
            "profiler_settings": "record shapes" if standalone else "preserved",
            "automatic_region": False,
            "counter_arming": False,
            "process_exit_changed": False,
            "observed": ["torch profiler start / stop / trace export (recorded, not changed)",
                         "graph captures and replays", "Triton / FlyDSL / operator-kernel launches"],
            "not_observed": ["Native kernels outside registered hooks and captured graphs can lack tensor metadata."],
        },
        "profilelens": {"version": __version__, "python": sys.executable,
                        "package": str(Path(__file__).resolve().parents[1])},
        "prepared_unix": int(time.time()),
    }
    (root / OBSERVER_RECORD).write_text(json.dumps(result, indent=1) + "\n")
    return result


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError, RecursionError, OverflowError):
        return None


_RANK_IN_NAME = (re.compile(r"(?:^|[-_.])rank[-_]?(\d+)(?=[-_.]|$)", re.IGNORECASE),
                 re.compile(r"^r(\d+)(?=[-.])", re.IGNORECASE))


def rank_in_file_name(name: str) -> int | None:
    for pattern in _RANK_IN_NAME:
        found = pattern.search(str(name))
        if found:
            return int(found.group(1))
    return None


def _exports(root: Path, run_id: str | None):
    """Read matching worker records without opening paths stored in those records."""
    observer = _read_json(root / OBSERVER_RECORD)
    if (not isinstance(observer, dict) or observer.get("schema") != SETUP_RESULT_SCHEMA
            or not observer.get("run_id") or run_id not in (None, observer["run_id"])):
        return
    for path in sorted((root / "exports").glob("*.json")):
        record = _read_json(path)
        if (isinstance(record, dict) and record.get("schema") == EXPORT_SCHEMA
                and record.get("run_id") == observer["run_id"] and type(record.get("pid")) is int
                and isinstance(record.get("trace_sha256"), str) and isinstance(record.get("window"), dict)):
            yield record


@dataclass
class GraphEvidence:
    """Captured operands and replay counts, independent of trace time and counters."""

    kernel_events: dict[str, int] = field(default_factory=dict)
    inputs: dict[str, list[dict]] = field(default_factory=dict)
    warning: str = ""
    by_region: dict[str, GraphEvidence] = field(default_factory=dict)

    def check(self, record, nodes: int):
        recorded = self.kernel_events.get(record["trace_sha256"])
        if type(recorded) is int and nodes > recorded:
            warning = (f"Worker {record['pid']} replayed graphs with {nodes:,} kernel nodes, "
                       f"but its entire original trace has {recorded:,} kernel events. "
                       "Ranking covers recorded events only. Priority is unavailable.")
            self.warning = self.warning or warning
            if region := self.by_region.get(record.get("region_name")):
                region.warning = region.warning or warning


def target_dtype_evidence(run_id: str | None, root: Path, selected: list[str], all_symbols: list[str],
                          trace_digests: dict[int, str], *, graphs: GraphEvidence | None = None) -> dict[str, list[str]]:
    """Match exports by digest and reject conflicting worker or rank identities."""
    if not selected or not trace_digests:
        return {}
    digests = Counter(trace_digests.values())
    by_digest = {}
    for record in _exports(root, run_id):
        digest = record["trace_sha256"]
        if digests[digest] == 1:
            by_digest[digest] = None if digest in by_digest else record

    verified = []
    for rank, digest in sorted(trace_digests.items()):
        record = by_digest.get(digest)
        if not record or not digest:
            continue
        named = rank_in_file_name(Path(str(record.get("trace_path") or "")).name)
        hints = record.get("environment_hints") or {}
        if not isinstance(hints, dict) or named not in (None, rank):
            continue
        stated = hints.get("RANK", hints.get("LOCAL_RANK"))
        if stated is not None and str(stated) != str(rank):
            continue
        verified.append(record)

    # Each worker can own only one rank per interval.
    owners = Counter(record["pid"] for record in verified)
    verified = [record for record in verified if owners[record["pid"]] == 1]
    return window_evidence(root, selected, all_symbols, verified,
                           graphs=graphs if len(verified) == len(trace_digests) else None)


def _stored_lists(store: Path, wanted: set[str]) -> dict[str, tuple[list, dict]]:
    """Resolve requested operation lists using the store's shared symbol table."""
    found: dict[str, tuple[list, dict]] = {}
    names: dict = {}
    with open(store, encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if len(found) == len(wanted):
                break
            try:
                entry = json.loads(line) if line.strip() else None
                digest, ops = (entry["digest"], entry["ops"]) if entry is not None else (None, None)
            except (ValueError, KeyError, TypeError):
                continue
            if entry is None:
                continue
            for key, name in (entry.get("kernel_names") or {}).items():
                if names.setdefault(key, name) != name:
                    raise ValueError(f"the store {store.name} names the kernel key {key} by two symbols")
            if digest in wanted and digest not in found and isinstance(ops, list):
                found[digest] = (ops, dict(names))
    return found


def _window_replays(window: Any) -> dict[str, int]:
    """Verify the window count against recorded graph events before attributing shapes."""
    events = window.get("events") if isinstance(window, dict) else None
    replays, logged, dropped = ((window.get("graph_replays"), events.get("graph_replays"), events.get("dropped"))
                                if isinstance(events, dict) else (None, None, None))
    if (not isinstance(replays, dict) or not isinstance(logged, list) or type(dropped) is not int or dropped
            or any(not isinstance(graph, str) or type(count) is not int or count <= 0 for graph, count in replays.items())
            or any(not isinstance(event, list) or len(event) != 2 or not isinstance(event[1], str) for event in logged)):
        raise ValueError("the window is no whole witness of its graph replays")
    tally: dict[str, int] = {}
    for _moment, graph in logged:
        tally[graph] = tally.get(graph, 0) + 1
    if tally != replays:
        raise ValueError("the replay events of the window are not its replay counts")
    return replays


def window_graph_operations(root: Path, record: dict, cache: dict[str, list]) -> Iterable[tuple[dict, int]]:
    """Weight each verified graph operation by its active replay count."""
    named = record["observations"]["graphs"]
    digests = Counter()
    for graph, count in _window_replays(record.get("window")).items():
        digest, stored = named[graph]
        if type(stored) is not int or stored != count:
            raise TraceObserverError("graph replay count disagrees with its window")
        digests[digest] += count
    missing = set(digests) - cache.keys()
    # Forked workers can inherit lists from a parent's store.
    own = root / "dtype" / f"{int(record['pid'])}.oplists.jsonl"
    stores = [own, *(path for path in sorted(own.parent.glob("*.oplists.jsonl")) if path != own)]
    for store in stores:
        if not missing:
            break
        if not store.is_file():
            continue
        for digest, (ops, names) in _stored_lists(store, missing).items():
            verified, whole = _list_digest(ops, names)
            if verified != digest:
                raise TraceObserverError("graph operation list digest mismatch")
            cache[digest] = whole
            missing.remove(digest)
    if missing:
        raise TraceObserverError("missing graph operation list")
    for digest, count in digests.items():
        for operation in cache[digest]:
            yield operation, count


def standalone_observations(root: Path, traces, selected: list[str], symbols: list[str]) -> tuple[dict, GraphEvidence]:
    """Match each scheduled export to the worker that actually recorded it."""
    exports = {}
    for record in _exports(root, None):
        key = record["pid"], str(record.get("region_name") or ""), record["trace_sha256"]
        exports[key] = None if key in exports else record
    matched = []
    graphs = GraphEvidence()
    incomplete = set()
    for trace in traces:
        region = trace.region or ""
        graphs.by_region.setdefault(region, GraphEvidence())
        record = (exports.pop((trace.pid, region, sha256_of(trace.path)), None)
                  if exports and trace.pid is not None else None)
        if record:
            matched.append(record)
            graphs.kernel_events[record["trace_sha256"]] = trace.kernel_events
        else:
            incomplete.add(region)
    hints = window_evidence(root, selected, symbols, matched, graphs=graphs)
    if incomplete:
        graphs.inputs.clear()
        for region in incomplete:
            graphs.by_region[region].inputs.clear()
    return hints, graphs


def _graph_context(operation: dict):
    """Operand type counts do not specify operand order."""
    operator, shapes = operation.get("op"), operation.get("shapes")
    # Preserve scalar tensors alongside operands with dimensions.
    if not (isinstance(operator, str) and operator and isinstance(shapes, list) and any(shapes) and all(
            isinstance(dims, list) and all(type(d) is int for d in dims) for dims in shapes)):
        return None
    types = tuple(sorted((kind, n) for kind, n in (operation.get("dtypes") or {}).items()
                         if type(n) is int and n > 0))
    return operator, tuple(map(tuple, shapes)), types


def _graph_inputs(counts: Counter) -> dict[str, list[dict]]:
    inputs = {}
    for (symbol, context), count in counts.most_common():
        # Omit partial shape inventories to avoid understating the number of contexts.
        if (symbol, None) in counts:
            continue
        operator, shapes, types = context
        inputs.setdefault(symbol, []).append({"operator": operator, "shapes": list(map(list, shapes)),
                                             "dtypes": dict(types), "count": count})
    return inputs


def window_evidence(root: Path, selected: list[str], all_symbols: list[str], records: list[dict],
                    *, graphs: GraphEvidence | None = None) -> dict[str, list[str]]:
    """Index in-window operands and every verified graph context in one pass."""
    from profilelens.profile.dtype_detect import _flydsl_key, _flydsl_stem, normalize_compute_dtype
    from profilelens.profile.kernel_names import replay_key

    if not records:
        return {}
    # Check symbol collisions across the full ranking, including kernels below Top-K.
    keys = {name: replay_key(name) for name in all_symbols}
    aliases = Counter(keys.values())
    wanted = {keys[name]: name for name in selected if keys.get(name) and aliases[keys[name]] == 1}
    if not wanted and graphs is None:
        return {}
    stems = Counter(_flydsl_stem(key) for key in keys.values())
    found: dict[str, list[str]] = {}

    def owner(name):
        if not isinstance(name, str) or not name:
            return None
        if name not in keys:
            keys[name] = replay_key(name)
        return wanted.get(keys[name])

    def add(symbol, counts):
        if not symbol or not isinstance(counts, dict):
            return
        for dtype, count in counts.items():
            if type(count) is int and count > 0 and isinstance(dtype, str):
                hint = normalize_compute_dtype(dtype)
                if hint and hint not in found.setdefault(symbol, []):
                    found[symbol].append(hint)

    cache: dict[str, list] = {}
    contexts = defaultdict(Counter)
    incomplete = set()
    for record in records:
        window = record["window"]
        triton, flydsl = window.get("triton"), window.get("flydsl")
        if isinstance(triton, dict):
            for name, counts in triton.items():
                add(owner(name), counts)
        if isinstance(flydsl, dict):
            for key, symbol in wanted.items():
                launcher = _flydsl_key(key, flydsl)
                if launcher and (launcher == key or stems[_flydsl_stem(key)] == 1):
                    add(symbol, flydsl[launcher])
        region = str(record.get("region_name") or "")
        try:
            nodes = 0
            for operation, replays in window_graph_operations(root, record, cache):
                kernels = operation.get("kernels") or ()
                nodes += len(kernels) * replays
                for node in kernels:
                    symbol = owner(node.get("name"))
                    add(symbol, operation.get("dtypes"))
                    if symbol and graphs is not None:
                        contexts[region][symbol, _graph_context(operation)] += replays
            if graphs is not None:
                graphs.check(record, nodes)
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError, OverflowError, MemoryError):
            # Invalid graph records do not affect independently observed eager launches.
            incomplete.add(region)
    if graphs is not None:
        total = Counter()
        for region, counts in contexts.items():
            if region in incomplete:
                continue
            if region in graphs.by_region:
                graphs.by_region[region].inputs = _graph_inputs(counts)
            total.update(counts)
        if not incomplete:
            graphs.inputs = _graph_inputs(total)
    return {symbol: found[symbol] for symbol in selected if symbol in found}
