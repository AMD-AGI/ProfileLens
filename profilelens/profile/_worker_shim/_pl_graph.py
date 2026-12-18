# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Graph metadata utils"""

from __future__ import annotations

import hashlib
import json


def flydsl_stem(name: str | None) -> str | None:
    """Strip the FlyDSL launcher prefix and numeric specialization."""
    if not name:
        return None
    base, separator, suffix = name.rpartition("_")
    if separator and suffix.isdigit():
        name = base
    for prefix in ("kn_", "launch_"):
        if name.startswith(prefix):
            return name[len(prefix):] or None
    return name or None


def ops_digest(ops: list) -> str:
    blob = json.dumps(ops, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode("utf-8", errors="replace"), usedforsecurity=False).hexdigest()


def compact_ops(ops: list, kernel_names: dict) -> list:
    """Store each kernel symbol once per worker."""
    compact = []
    for entry in ops:
        kernels = entry.get("kernels") if isinstance(entry, dict) else None
        if kernels and all((node or {}).get("key") for node in kernels):
            for node in kernels:
                kernel_names.setdefault(node["key"], node.get("name") or "")
            entry = {key: value for key, value in entry.items() if key != "kernels"}
            entry["kernel_keys"] = [node["key"] for node in kernels]
        compact.append(entry)
    return compact


def expand_ops(ops: list, kernel_names: dict) -> list:
    """Expand shared operation lists in place."""
    for entry in ops or ():
        if isinstance(entry, dict) and "kernels" not in entry and isinstance(entry.get("kernel_keys"), list):
            entry["kernels"] = [
                {"name": str(kernel_names.get(key) or ""), "key": key} for key in entry.pop("kernel_keys")
            ]
    return ops


def list_digest(ops: list, names: dict) -> tuple[str, list]:
    """Hash the expanded operations without changing the stored records."""
    whole = expand_ops([dict(op) if isinstance(op, dict) else op for op in ops], names)
    return ops_digest(whole), whole


def expand_capture_graphs(payload: dict) -> dict:
    """In-progress captures can still have inline operation lists."""
    lists = payload.get("capture_op_lists")
    graphs = payload.get("capture_graphs")
    names = payload.get("capture_kernel_names")
    names = names if isinstance(names, dict) else {}
    if not isinstance(graphs, dict):
        return payload
    if isinstance(lists, dict):
        for ops in lists.values():
            if isinstance(ops, list):
                expand_ops(ops, names)
    for graph in graphs.values():
        if not isinstance(graph, dict):
            continue
        if "ops" not in graph and isinstance(lists, dict):
            ops = lists.get(graph.get("ops_ref"))
            if isinstance(ops, list):
                graph["ops"] = ops
        elif isinstance(graph.get("ops"), list):
            expand_ops(graph["ops"], names)
    return payload
