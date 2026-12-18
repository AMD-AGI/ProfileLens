# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Normalize device symbols for matching traces to counter records."""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

# Kineto may append the kernel descriptor suffix .kd to the device symbol.
_KD_SUFFIXES = (" [clone .kd]", "[clone .kd]", ".kd")


def strip_descriptor_suffix(name: str) -> str:
    name = (name or "").strip()
    if not name:
        return ""
    for suffix in _KD_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)].rstrip()
    return name


def canonical_kernel_name(name: str) -> str:
    """Strip descriptor decoration without changing exact graph-symbol hashes."""
    name = (name or "").strip()
    if name.startswith("void "):
        name = name[5:]
    return strip_descriptor_suffix(name)


@lru_cache(maxsize=1)
def _demangler_paths() -> tuple[str, ...]:
    """Prefer LLVM for newer C++ manglings that GNU c++filt may leave unchanged."""
    import importlib.util

    found: list[str] = []
    candidates = [shutil.which("llvm-cxxfilt"), "/opt/rocm/llvm/bin/llvm-cxxfilt"]
    try:
        spec = importlib.util.find_spec("_rocm_sdk_core")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin:
        candidates.append(str(Path(spec.origin).parent / "lib" / "llvm" / "bin" / "llvm-cxxfilt"))
    candidates.append(shutil.which("c++filt"))
    for tool in candidates:
        if tool and tool not in found and Path(tool).is_file() and os.access(tool, os.X_OK):
            found.append(tool)
    return tuple(found)


@lru_cache(maxsize=1)
def _demangler_path() -> str | None:
    tools = _demangler_paths()
    return tools[0] if tools else None


def _demangle_symbol(name: str) -> str:
    """Keep the original spelling if demangling fails."""
    return demangle_with_tool(name)[0]


@lru_cache(maxsize=8192)
def demangle_with_tool(name: str) -> tuple[str, str | None]:
    """Return the demangled symbol and tool path, or the unchanged name and None."""
    if not name.startswith("_Z") or any(char in name for char in "\r\n\0"):
        return name, None
    primary = _demangler_path()
    if primary is None:
        return name, None
    for tool in dict.fromkeys([primary, *_demangler_paths()]):
        try:
            result = subprocess.run(
                [tool, "--no-strip-underscore"], input=name + "\n",
                capture_output=True, text=True, timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired, UnicodeError):
            continue
        output = result.stdout.strip()
        if result.returncode or not output or "\n" in output or "\r" in output or output == name:
            continue
        return output, tool
    return name, None


def demanglers_found() -> list[str]:
    """List installed demanglers in lookup order."""
    primary = _demangler_path()
    return [Path(tool).name for tool in dict.fromkeys([primary, *_demangler_paths()])] if primary else []


def boundary_kernel_name(name: str) -> str:
    """A text identity for trace/counter joins, separate from raw symbol hashes."""
    return canonical_kernel_name(_demangle_symbol(canonical_kernel_name(name)))


def replay_key(name: str) -> str:
    """Normalize decoration and whitespace while preserving the full template signature."""
    return " ".join(boundary_kernel_name(name).split())


def kernel_name_variants(name: str) -> tuple[str, ...]:
    """Return exact, descriptor-free and demangled spellings of a kernel name."""
    original = (name or "").strip()
    if not original:
        return ()
    canonical = canonical_kernel_name(original)
    demangled = _demangle_symbol(canonical)
    demangled_canonical = canonical_kernel_name(demangled)
    return tuple(dict.fromkeys(variant for variant in (
        original, strip_descriptor_suffix(original), canonical,
        demangled, demangled_canonical,
        f"void {canonical}", f"void {demangled_canonical}",
    ) if variant))


def add_canonical_aliases(mapping: dict) -> dict:
    """Add unambiguous name aliases to *mapping*, keeping original keys."""
    aliases: dict = {}
    ambiguous: set[str] = set()
    for key, value in list(mapping.items()):
        for alias in kernel_name_variants(key):
            if alias in mapping:
                continue
            if alias in aliases and aliases[alias] != value:
                ambiguous.add(alias)
            else:
                aliases[alias] = value
    mapping.update({key: value for key, value in aliases.items() if key not in ambiguous})
    return mapping


def lookup_kernel(mapping: dict, name: str, default=None):
    """Look up an exact key or consistent spellings in an alias-expanded mapping."""
    if not mapping or not name:
        return default
    hit = mapping.get(name)
    if hit is not None:
        return hit
    hits = [mapping[alias] for alias in kernel_name_variants(name)
            if alias in mapping and mapping[alias] is not None]
    if not hits or any(value != hits[0] for value in hits[1:]):
        return default
    return hits[0]
