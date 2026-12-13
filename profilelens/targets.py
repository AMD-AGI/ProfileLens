# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read and write the pooled kernel ranking shared by replay and reporting."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Mapping, Sequence

from profilelens.request import ANALYZERS, RequestError

TARGETS_SCHEMA = "profilelens-targets/2"
TARGETS_NAME = "targets.json"
# Three decimal places in microseconds allow 0.5 ns of rounding per row.
_ROUNDING_US = 0.0005


@dataclass(frozen=True)
class TargetRow:
    order: int
    kernel: str
    original_gpu_us: float
    dispatches: int
    share_pct: float | None
    ranks: int | None = None


@dataclass(frozen=True)
class Targets:
    """The first K rows of the full ranking select the counter targets."""

    path: Path
    sha256: str
    analyzer: dict
    roi: dict
    inputs: tuple[dict, ...]
    ranks: dict
    top_k: int
    gpu_us: float
    dispatches: int
    kernel_names: int
    all_rows: tuple[TargetRow, ...]
    shape_rows: tuple[dict, ...] = ()
    by_rank: dict = field(default_factory=dict)
    data: bytes = field(default=b"", repr=False)  # Original bytes covered by sha256

    @property
    def rows(self) -> tuple[TargetRow, ...]:
        return self.all_rows[:self.top_k]

    @property
    def owner(self) -> str:
        return str(self.analyzer["tool"])

    def names(self) -> list[str]:
        return [row.kernel for row in self.rows]


def _fail(path: Path, message: str) -> RequestError:
    return RequestError(f"targets {path.name}: {message}")


def _unordered(rows: Sequence[TargetRow]) -> bool:
    keys = ((-row.original_gpu_us, row.kernel) for row in rows)
    return any(left > right for left, right in pairwise(keys))


def _rows(path: Path, value: Any, what: str, total_us: float) -> list[TargetRow]:
    if not isinstance(value, list):
        raise _fail(path, f"{what} must be a list of kernel rows")
    rows: list[TargetRow] = []
    seen: set[str] = set()
    for number, entry in enumerate(value):
        where = f"{what}[{number}]"
        if not isinstance(entry, dict):
            raise _fail(path, f"{where} must be a JSON object")
        kernel, time, count = entry.get("kernel"), entry.get("original_gpu_us"), entry.get("dispatches")
        if not isinstance(kernel, str) or not kernel:
            raise _fail(path, f"{where}.kernel must be the exact device kernel name")
        if isinstance(time, bool) or not isinstance(time, (int, float)) or not math.isfinite(time) or time < 0:
            raise _fail(path, f"{where}.original_gpu_us must be a finite number >= 0 (microseconds)")
        if type(count) is not int or count < 0:
            raise _fail(path, f"{where}.dispatches must be an integer >= 0")
        if "order" in entry and entry["order"] != number + 1:
            raise _fail(path, f"{where}.order is {entry['order']!r}: the rows are listed in their order (1, 2, ...); "
                              "the order of the table is the ranking")
        if kernel in seen:
            raise _fail(path, f"{where}: the kernel {kernel!r} has two rows; a kernel name is summed once over "
                              "every parent, stream and rank before the order is taken")
        seen.add(kernel)
        share = entry.get("share_pct")
        if share is not None and (type(share) not in (int, float) or not 0 <= share <= 100):
            raise _fail(path, f"{where}.share_pct must be a finite percentage from 0 to 100")
        # Compute priority from durations before rounding the share.
        share = 100.0 * time / total_us if total_us else None
        ranks = entry.get("ranks")
        rows.append(TargetRow(order=number + 1, kernel=kernel, original_gpu_us=float(time), dispatches=count,
                              share_pct=float(share) if share is not None else None,
                              ranks=ranks if type(ranks) is int else None))
    return rows


def parse_targets(document: Any, *, path: Path, sha256: str, data: bytes = b"") -> Targets:
    if not isinstance(document, dict) or document.get("schema") != TARGETS_SCHEMA:
        found = document.get("schema") if isinstance(document, dict) else type(document).__name__
        raise _fail(path, f"the schema is {found!r}; this version reads {TARGETS_SCHEMA!r}")
    analyzer = document.get("analyzer")
    if not isinstance(analyzer, dict) or analyzer.get("tool") not in ANALYZERS:
        raise _fail(path, f"analyzer.tool must be one of {', '.join(ANALYZERS)}: exactly one analyzer ranks a run")
    totals = document.get("totals")
    if not isinstance(totals, dict):
        raise _fail(path, "totals ({gpu_us, dispatches, kernel_names}) is required")
    total_us, total_count = totals.get("gpu_us"), totals.get("dispatches")
    if isinstance(total_us, bool) or not isinstance(total_us, (int, float)) or not math.isfinite(total_us) or total_us < 0:
        raise _fail(path, "totals.gpu_us must be a finite number >= 0 (microseconds)")
    if type(total_count) is not int or total_count < 0:
        raise _fail(path, "totals.dispatches must be an integer >= 0")
    top_k = document.get("top_k")
    if type(top_k) is not int or top_k < 1:
        raise _fail(path, "top_k must be an integer >= 1")
    every = _rows(path, document.get("rows"), "rows", float(total_us))
    if _unordered(every):
        raise _fail(path, "the rows are not ordered by summed original GPU time, then kernel name")
    summed_us = sum(row.original_gpu_us for row in every)
    if abs(summed_us - total_us) > _ROUNDING_US * (len(every) + 1):
        raise _fail(path, f"rows sums to {summed_us:.3f} us and totals.gpu_us is {total_us:.3f}")
    dispatches = sum(row.dispatches for row in every)
    if dispatches != total_count:
        raise _fail(path, f"rows sums to {dispatches} dispatches and totals.dispatches is {total_count}")
    names = totals.get("kernel_names")
    if names is not None and (type(names) is not int or names != len(every)):
        raise _fail(path, f"rows has {len(every)} kernels and totals.kernel_names is {names!r}")
    ranks = document.get("ranks") if isinstance(document.get("ranks"), dict) else {}
    shapes = document.get("shape_rows") or []
    if not isinstance(shapes, list) or not all(isinstance(row, dict) and isinstance(row.get("kernel"), str)
                                               for row in shapes):
        raise _fail(path, "shape_rows must be a list of rows that name their kernel")
    return Targets(
        path=Path(path), sha256=sha256, analyzer=dict(analyzer),
        roi=dict(document.get("roi") or {}) if isinstance(document.get("roi"), dict) else {},
        inputs=tuple(dict(item) for item in document.get("inputs") or [] if isinstance(item, dict)),
        ranks={"contributing": list(ranks.get("contributing") or []), "missing": list(ranks.get("missing") or []),
               "expected": ranks.get("expected")},
        top_k=top_k, gpu_us=float(total_us), dispatches=total_count,
        kernel_names=len(every), all_rows=tuple(every),
        shape_rows=tuple(dict(row) for row in shapes),
        by_rank=_by_rank(path, document.get("by_rank"), every), data=data)


def _by_rank(path: Path, entries: Any, every: Sequence[TargetRow]) -> dict[int, tuple[TargetRow, ...]]:
    """Per-rank rows must reconcile with pooled counts and durations."""
    if entries is None or entries == []:
        return {}
    if not isinstance(entries, list):
        raise _fail(path, "by_rank must be a list of rank records")
    ranks: dict[int, tuple[TargetRow, ...]] = {}
    totals: dict[str, tuple[float, int]] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or type(entry.get("rank")) is not int or entry["rank"] in ranks:
            raise _fail(path, f"by_rank[{index}] must state its rank once and its rows")
        rows = _rows(path, entry.get("rows"), f"by_rank[{index}].rows", 0.0)
        ranks[entry["rank"]] = tuple(rows)
        for row in rows:
            time, count = totals.get(row.kernel, (0.0, 0))
            totals[row.kernel] = (time + row.original_gpu_us, count + row.dispatches)
    for row in every:
        time, count = totals.pop(row.kernel, (0.0, 0))
        if count != row.dispatches or abs(time - row.original_gpu_us) > _ROUNDING_US * (len(ranks) + 1):
            raise _fail(path, f"by_rank sums {row.kernel!r} to {time:.3f} us in {count} dispatches and rows "
                              f"states {row.original_gpu_us:.3f} us in {row.dispatches}")
    if totals:
        raise _fail(path, "by_rank names a kernel that rows does not")
    return ranks


ROI_KEYS = ("label", "boundary", "delay_steps", "steps", "source")


def _roi_identity(roi: Mapping | None) -> dict:
    stated = dict(roi or {})
    return {**{key: stated.get(key) for key in ROI_KEYS}, "delay_steps": int(stated.get("delay_steps") or 0)}


def verify_targets(targets: Targets, *, roi: Mapping, top_k: int, exports: Mapping[int, str],
                   missing_ranks: Sequence[int] = ()) -> None:
    """Match the ranking to the original window, ranks and trace digests."""
    wrong = []
    actual_roi, requested_roi = _roi_identity(targets.roi), _roi_identity(roi)
    if actual_roi != requested_roi:
        wrong.append(f"its ROI is {json.dumps(actual_roi, sort_keys=True)} and the request's is "
                     f"{json.dumps(requested_roi, sort_keys=True)}")
    if targets.top_k != int(top_k):
        wrong.append(f"its top_k is {targets.top_k} and the request's is {int(top_k)}")
    contributing, missing = sorted(exports), sorted(missing_ranks)
    present, absent = sorted(targets.ranks["contributing"]), sorted(targets.ranks["missing"])
    if present != contributing or absent != missing:
        wrong.append(f"its ranks are contributing {present}, missing {absent} and the request's are "
                     f"contributing {contributing}, missing {missing}")
    expected = targets.ranks.get("expected")
    if expected is not None and expected != len(contributing) + len(missing):
        wrong.append(f"it expects {expected} rank(s) and the request lists {len(contributing) + len(missing)}")
    stated = {item.get("rank"): item.get("sha256") for item in targets.inputs}
    if sorted(rank for rank in stated if type(rank) is int) != contributing or len(stated) != len(targets.inputs):
        wrong.append(f"its inputs are of rank(s) {sorted(map(str, stated))} and the request's exports of {contributing}")
    for rank in contributing:
        if rank in stated and stated[rank] != exports[rank]:
            wrong.append(f"rank {rank}: it was made from an export with sha256 {str(stated[rank])[:16]} and the "
                         f"request's export has {str(exports[rank])[:16]}")
    if targets.by_rank and sorted(targets.by_rank) != contributing:
        wrong.append(f"its by_rank rows are of rank(s) {sorted(targets.by_rank)}")
    if wrong:
        raise RequestError(f"targets {targets.path.name}: the table does not describe this run: " + "; ".join(wrong))


def load_targets(path: Path) -> Targets:
    path = Path(path)
    try:
        data = path.read_bytes()
        document = json.loads(data)
    except OSError as error:
        raise RequestError(f"targets {path}: the table cannot be read ({error})") from error
    except ValueError as error:
        raise RequestError(f"targets {path}: the table is not JSON ({error})") from error
    return parse_targets(document, path=path, sha256=hashlib.sha256(data).hexdigest(), data=data)


def targets_of_ranking(ranking, roi: Mapping | None, top_k: int, analyzer: Mapping, *,
                       given: Mapping[int, str] | None = None) -> dict:
    from profilelens.trace.ranking import pooled_kernels

    kernels, total, events = pooled_kernels(ranking)
    rows = [{"order": number, "kernel": kernel["name"], "original_gpu_us": kernel["gpu_us"],
             "dispatches": kernel["dispatches"], "share_pct": kernel["share_pct"], "ranks": kernel["ranks"]}
            for number, kernel in enumerate(kernels, 1)]
    ranked = ranking.with_data()
    selected = {row["kernel"] for row in rows[:top_k]}
    inputs = [{"rank": rank.rank, "path": (given or {}).get(rank.rank) or rank.path,
               "sha256": rank.sha256, "kernel_events": rank.kernel_events,
               "gpu_us": rank.scope_gpu_us} for rank in ranked]
    shapes = [{"rank": rank.rank, "kernel": row.kernel, "operator": row.operator,
               "input_dims": [list(dims) for dims in row.input_dims], "input_types": list(row.input_dtypes),
               "original_gpu_us": row.gpu_us, "dispatches": row.dispatches}
              for rank in ranked for row in rank.shapes if row.kernel in selected]
    no_operator = "no selected kernel of the ROI was launched under an operator the export names"
    return {
        "schema": TARGETS_SCHEMA, "analyzer": dict(analyzer), "roi": dict(roi or {}),
        "inputs": inputs,
        "ranks": {"contributing": [rank.rank for rank in ranked],
                  "missing": sorted(rank.rank for rank in ranking.traces if rank.status != "ok"),
                  "expected": len(ranking.traces)},
        "top_k": int(top_k), "totals": {"gpu_us": total, "dispatches": events, "kernel_names": len(rows)},
        "rows": rows, "shape_rows": shapes,
        "by_rank": [{"rank": rank.rank, "rows": [
            {"kernel": kernel.name, "original_gpu_us": kernel.gpu_us, "dispatches": kernel.dispatches}
            for kernel in rank.kernels]} for rank in ranked],
        "unavailable": {"shape_rows": None if shapes else no_operator,
                        "operator": None if shapes else no_operator},
    }


def write_targets(out: Path, document: dict) -> Targets:
    """Publish the ranking atomically."""
    path = Path(out) / TARGETS_NAME
    data = (json.dumps(document, indent=1) + "\n").encode()
    table = parse_targets(document, path=path, sha256=hashlib.sha256(data).hexdigest(), data=data)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return table
