# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Install AMD profiler wheels in the local ProfileLens cache."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

AMD_INDEX = "https://stable.repo.amd.com/rocm/core/whl-next/"
PROFILER = Path("_rocm_sdk_core/bin/rocprofv3")
COMPUTE = Path("_rocm_profiler/libexec/rocprofiler-compute")


def tools_dir() -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", ""))
    return (cache if cache.is_absolute() else Path.home() / ".cache") / "profilelens/tools"


def install(*, core: bool = True, force: bool = False) -> Path:
    """A roofline-only install needs just rocm-profiler."""
    root = tools_dir()
    entry = root / (PROFILER if core else COMPUTE / "roofline/run_benchmark.py")
    if not force and entry.is_file():
        return root

    import fcntl

    packages = ["rocm-sdk-core", "rocm-profiler"] if core else ["rocm-profiler"]
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if force or not entry.is_file():
            try:
                subprocess.run(
                    [sys.executable, "-m", "pip", "--isolated", "install", "--upgrade", "--no-input",
                     "--only-binary=:all:", "--index-url", AMD_INDEX, "--target", str(root), *packages],
                    check=True, stdout=sys.stderr, timeout=1800,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError("AMD profiler installation failed. Retry with "
                                   "python -m profilelens.profile.install_rocprof_sdk") from exc
    return root


if __name__ == "__main__":
    try:
        print(install(force=True))
    except RuntimeError as error:
        sys.exit(str(error))
