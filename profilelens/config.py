# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read the profiler location and roofline cache for the current caller."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


def profilelens_home() -> Path:
    configured = os.environ.get("PROFILELENS_HOME")
    return Path(configured).expanduser() if configured else Path.home() / ".profilelens"


@dataclass(frozen=True)
class ProfilingConfig:
    rocprofv3_path: str = ""
    roofline_cache_dir: str = field(default_factory=lambda: str(profilelens_home() / "roofline_cache"))


@dataclass(frozen=True)
class ProfileLensConfig:
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)


def load_config(path: Path | None = None) -> ProfileLensConfig:
    """Resolve ${VAR} only in the two path settings in [profiling]."""
    target = Path(path) if path is not None else profilelens_home() / "config.toml"
    if not target.exists():
        return ProfileLensConfig()
    with target.open("rb") as stream:
        raw = tomllib.load(stream).get("profiling", {})
    settings = {
        key: re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m[1], ""), raw[key])
        for key in ("rocprofv3_path", "roofline_cache_dir") if key in raw
    }
    return ProfileLensConfig(ProfilingConfig(**settings))
