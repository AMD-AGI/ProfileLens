# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Map kernel input types to counter families."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from profilelens.profile._worker_shim._pl_graph import expand_capture_graphs, flydsl_stem as _flydsl_stem
from profilelens.profile._worker_shim._pl_types import (
    FLOAT_FAMILIES,
    SYMBOL_TYPES,
    counter_dtype,
    mfma_counter_for_dtype,
    normalize_compute_dtype,
    normalize_dtype,
)

UNKNOWN_DTYPE = "UNKNOWN"


def format_unresolved_dtype_warning(kernel_names: list[str] | tuple[str, ...]) -> str:
    """Limit the preview while preserving full symbols in the result."""
    preview = []
    for name in kernel_names[:2]:
        label = " ".join(name.split())
        preview.append(label if len(label) <= 64 else label[:61] + "...")
    remaining = len(kernel_names) - len(preview)
    if remaining:
        preview.append(f"{remaining} more")
    return (
        f"Compute dtype unresolved for selected kernel(s): {len(kernel_names)} total "
        f"({'; '.join(preview)}). Kernels remain UNKNOWN; MFMA coverage may be incomplete. "
        "Use data type hints or explicit counters. "
        "Full names: unresolved_kernels in result/report data."
    )


def normalize_counter_dtype_hints(dtypes: list[str] | tuple[str, ...]) -> list[str]:
    """Validate caller hints without assigning them to individual kernels."""
    normalized = list(dict.fromkeys(normalize_dtype(dtype.strip()) for dtype in dtypes))
    invalid = [dtype for dtype in normalized if mfma_counter_for_dtype(dtype) is None]
    if invalid:
        raise ValueError("Unsupported counter dtype hint(s): " + ", ".join(invalid))
    return normalized


def counter_dtype_coverage(
    observed_dtypes: list[str] | tuple[str, ...],
    hints: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Only recognized operand types contribute to counter coverage."""
    normalized = (normalize_dtype(dtype.strip()) for dtype in observed_dtypes if dtype)
    known = [dtype for dtype in normalized if mfma_counter_for_dtype(dtype)]
    requested = normalize_counter_dtype_hints(hints)
    return list(dict.fromkeys([*known, *requested]))


# AITER pairs activation and weight types, but 16-bit widths alone leave BF16 and FP16 ambiguous.
_WIDTHS = {"4": ("FP4",), "8": ("FP8",), "16": ("BF16", "FP16")}
_TOKENS = "|".join(map(re.escape, SYMBOL_TYPES))
_OPERANDS = "|".join((*_WIDTHS, _TOKENS))
_SYMBOL_TOKEN = re.compile(
    r"(?<![a-z0-9])(?:"
    rf"(?P<side>[aw])(?P<first>{_OPERANDS})(?!(?P=side))[aw](?P<second>{_OPERANDS})"
    rf"|(?:hip_|[aw])?(?P<dtype>{_TOKENS})(?:_t)?"
    r")(?![a-z0-9])"
)


def _symbol_types(kernel_name: str) -> tuple[str, ...]:
    """Read whole dtype tokens and paired AITER operands in symbol order."""
    found = {}
    for match in _SYMBOL_TOKEN.finditer(kernel_name.lower()):
        if token := match["dtype"]:
            found[SYMBOL_TYPES[token]] = None
        else:
            a, w = match["first"], match["second"]
            if match["side"] == "w":
                a, w = w, a
            # A16W4 and W4A16 specify weight storage without establishing FP4 arithmetic.
            operands = (a,) if a == "16" and w in ("4", "8") else (match["first"], match["second"])
            for operand in operands:
                for dtype in _WIDTHS.get(operand) or (SYMBOL_TYPES[operand],):
                    found[dtype] = None
    return tuple(found)


def dtype_candidates_from_kernel_name(kernel_name: str) -> tuple[str, ...]:
    """NF4 identifies storage and leaves the arithmetic type unresolved."""
    return tuple(dt for dt in _symbol_types(kernel_name) if dt != "NF4")


def symbol_dtype_hints(kernel_name: str, observed: list[str]) -> list[str]:
    """Packed operands may not appear in the launcher's input types."""
    return [
        dt for dt in dtype_candidates_from_kernel_name(kernel_name)
        if dt not in observed and (not observed or counter_dtype(dt) in ("FP8", "F6F4"))
    ]


def dtype_from_kernel_name(kernel_name: str) -> str | None:
    """Only an unambiguous whole token can supply a kernel's compute type."""
    candidates = dtype_candidates_from_kernel_name(kernel_name)
    return candidates[0] if len(candidates) == 1 else None


def _sidecars(directory: str | Path):
    for path in sorted(Path(directory).glob("*.json")):
        try:
            payload = json.loads(path.read_bytes())
        except (ValueError, OSError):
            continue
        if isinstance(payload, dict):
            yield path, payload


def merge_dtype_sidecar(directory: str | Path) -> dict[str, Any]:
    """Read operand evidence explicitly supplied to profile --dtype-dir."""
    merged: dict[str, dict] = {"triton": {}, "flydsl": {}, "capture_graphs": {}}
    for path, data in _sidecars(directory):
        for source in ("triton", "flydsl"):
            for name, counts in (data.get(source) or {}).items():
                bucket = merged[source].setdefault(name, {})
                for dtype, count in (counts or {}).items():
                    bucket[dtype] = bucket.get(dtype, 0) + int(count)
        # Resolve worker-local graph IDs before merging observations.
        graphs = expand_capture_graphs(data).get("capture_graphs") or {}
        for gid, graph in graphs.items():
            if isinstance(graph, dict) and graph.get("ops"):
                merged["capture_graphs"][f"{path.stem}:{gid}"] = graph
    return merged


def load_flydsl_args(directory: str | Path) -> dict:
    """Collect FlyDSL argument shapes across workers for display."""
    merged = {}
    for _, data in _sidecars(directory):
        for stem, args in (data.get("flydsl_args") or {}).items():
            recorded = merged.setdefault(stem, {})
            for name, meta in (args or {}).items():
                if isinstance(meta, dict):
                    shapes = recorded.setdefault(name, {"shapes": []})["shapes"]
                    for shape in meta.get("shapes") or []:
                        if shape not in shapes:
                            shapes.append(shape)
    return merged


def _exact_names(kernel_name: str) -> tuple[str, ...]:
    """Include the exact symbol and its spelling without a leading void return type."""
    name = (kernel_name or "").strip()
    bare = name[5:] if name.startswith("void ") else name
    return tuple(dict.fromkeys(n for n in (name, bare) if n))


def _flydsl_key(kernel_name: str, recorded: dict[str, Any] | None) -> str | None:
    """Accept an exact launch name or an unambiguous FlyDSL stem."""
    if not recorded:
        return None
    variants = _exact_names(kernel_name)
    for name in variants:
        if name in recorded:
            return name
    stem = _flydsl_stem(variants[-1]) if variants else None
    if not stem:
        return None
    candidates = [key for key in recorded if key and _flydsl_stem(key) == stem]
    return candidates[0] if len(candidates) == 1 else None


def _flydsl_args_lookup(
    kernel_name: str, flydsl_args: dict[str, dict[str, Any]] | None
) -> dict[str, Any] | None:
    key = _flydsl_key(kernel_name, flydsl_args)
    return flydsl_args[key] if key else None


def _fmt_shape(shape: "list[int] | tuple[int, ...]") -> str:
    return "[" + ",".join(str(int(d)) for d in shape) + "]"


def format_flydsl_arg_shapes(arg_map: dict[str, Any] | None) -> str:
    """Format tensor shapes by FlyDSL argument."""
    if not arg_map:
        return ""
    parts: list[str] = []
    for meta in arg_map.values():
        shapes = (meta or {}).get("shapes") or []
        if not shapes:
            continue
        parts.append("|".join(_fmt_shape(s) for s in shapes))
    return "x".join(parts)


def _entry_kernel_names(entry: dict[str, Any] | None) -> list[str]:
    """Return the exact GPU symbols associated with a captured operation."""
    names: list[str] = []
    for node in (entry or {}).get("kernels") or []:
        name = (node or {}).get("name", "") if isinstance(node, dict) else str(node)
        if name:
            names.append(name)
    return names


def _canonical_graph_kernel_name(name: str) -> str:
    name = (name or "").strip()
    return name[5:] if name.startswith("void ") else name


def graph_stem_dtypes(capture_graphs: dict[str, Any] | None) -> dict[str, dict[str, int]]:
    """Index captured kernel symbols and launcher stems by dtype."""
    out: dict[str, dict[str, int]] = {}
    for graph in (capture_graphs or {}).values():
        replays = int((graph or {}).get("replays", 0) or 0)
        if replays <= 0:
            continue
        for entry in graph.get("ops") or []:
            if not entry:
                continue
            stem = entry.get("stem")
            exact = [_canonical_graph_kernel_name(n) for n in _entry_kernel_names(entry)]
            owners = exact or ([stem] if stem else [])
            for owner in dict.fromkeys(owners):
                bucket = out.setdefault(owner, {})
                for dt, cnt in (entry.get("dtypes") or {}).items():
                    bucket[dt] = bucket.get(dt, 0) + int(cnt) * replays
    return out


def flydsl_stem_collisions(
    kernel_names: "list[str] | tuple[str, ...]",
    flydsl_args: dict[str, dict[str, Any]] | None,
) -> list[str]:
    """Warn when one FlyDSL stem matches several kernel symbols."""
    if not flydsl_args:
        return []
    warnings: list[str] = []
    symbols_per_stem: dict[str, list[str]] = {}
    for name in kernel_names:
        key = _flydsl_key(name, flydsl_args)
        if key is None:
            continue
        symbols_per_stem.setdefault(key, []).append(name)
    for stem, syms in symbols_per_stem.items():
        if len(set(syms)) > 1:
            warnings.append(
                f"FlyDSL stem '{stem}' matched {len(set(syms))} trace symbols "
                f"({', '.join(sorted(set(syms)))}); per-arg shapes may be ambiguous."
            )
    return warnings


def summarize_operands(sources: dict[str, dict[str, str]]) -> tuple[dict[str, tuple[str, str]], list[str]]:
    """Collect all candidate types and label only unambiguous kernels."""
    resolved, observed = {}, set()
    for name, types in sources.items():
        observed.update(types)
        if len(types) == 1:
            resolved[name] = next(iter(types.items()))
        else:
            resolved[name] = UNKNOWN_DTYPE, "mixed_operands" if types else "unresolved"
            observed.add(UNKNOWN_DTYPE)
    return resolved, sorted(observed)


def operand_sources(kernel_names, sidecar=None, trace_dtypes=None) -> dict[str, dict[str, str]]:
    """Group operand types by kernel and evidence source."""
    from collections import Counter

    sidecar = sidecar or {}
    triton = sidecar.get("triton", {})
    flydsl = sidecar.get("flydsl", {})
    graphs = graph_stem_dtypes(sidecar.get("capture_graphs"))
    trace_dtypes = trace_dtypes or {}
    stems = Counter(_flydsl_stem(_canonical_graph_kernel_name(n)) for n in set(kernel_names))
    result = {}
    for name in kernel_names:
        variants = _exact_names(name)
        stem = _flydsl_stem(_canonical_graph_kernel_name(name))
        unique_stem = stem if stem and stems[stem] == 1 else None
        key = _flydsl_key(name, flydsl)
        if key not in variants and not unique_stem:
            key = None
        sources = (
            ("triton_hook", next((triton[n] for n in variants if n in triton), {})),
            ("flydsl_hook", flydsl.get(key, {})),
            ("graph_capture", graphs.get(_canonical_graph_kernel_name(name), graphs.get(unique_stem, {}))),
        )
        types = {}
        for source, counts in sources:
            for dt, count in counts.items():
                if count > 0 and (kind := normalize_compute_dtype(dt)):
                    types.setdefault(kind, source)
        candidates = trace_dtypes.get(name) or ()
        if isinstance(candidates, str):
            candidates = (candidates,)
        for raw in candidates:
            if dt := normalize_compute_dtype(raw):
                types.setdefault(dt, "trace_corr")
        for dt in symbol_dtype_hints(name, list(types)):
            types.setdefault(dt, "name_fallback")
        result[name] = types
    return result


MIXED_DTYPE = "MIXED"
# Classify the kernel as mixed when no MFMA family reaches this share.
SINGLE_FAMILY_SHARE = 0.95


def measured_mfma_mix(counters: dict[str, float] | None) -> dict[str, float]:
    """Return each family's fraction of the measured floating-point MFMA work."""
    work = {}
    for name, dtype in FLOAT_FAMILIES.items():
        value = (counters or {}).get(name)
        if value is not None and value > 0:
            work[dtype] = float(value)
    total = sum(work.values())
    return {dtype: value / total for dtype, value in work.items()} if total > 0 else {}


def mfma_families_collected(counters: dict[str, float] | None) -> tuple[str, ...]:
    """Return the MFMA families covered by the counter set, including zero counts."""
    return tuple(dtype for name, dtype in FLOAT_FAMILIES.items() if name in (counters or {}))


def refine_dtype_with_measurement(
    kernel_name: str,
    evidence: tuple[str, str],
    counters: dict[str, float] | None,
) -> tuple[str, str, dict[str, float]]:
    """Return dtype, evidence source and family mix, preserving a matching operand label."""
    dtype, source = evidence
    mix = measured_mfma_mix(counters)
    if not mix:
        if dtype == UNKNOWN_DTYPE and mfma_families_collected(counters):
            return dtype, "unresolved_no_mfma_work", {}
        return dtype, source, {}
    family, share = max(mix.items(), key=lambda item: item[1])
    if share < SINGLE_FAMILY_SHARE:
        return MIXED_DTYPE, "measured_mfma_mix", mix
    if dtype != UNKNOWN_DTYPE and counter_dtype(dtype) == family:
        return dtype, source, mix
    named = [
        candidate for candidate in dtype_candidates_from_kernel_name(kernel_name)
        if counter_dtype(candidate) == family
    ]
    if len(named) == 1:
        return named[0], "measured_mfma+name", mix
    return family, "measured_mfma", mix
