# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run the rocprof-compute benchmark and cache measured roofline references."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

from rich.console import Console


def ensure_roofline_bench(console: Console | None = None, force: bool = False) -> Path:
    """Locate the AMD roofline package root."""
    from profilelens.profile import install_rocprof_sdk

    if not force:
        launcher = shutil.which("rocprof-compute")
        bin_dir = Path(launcher).resolve().parent if launcher else Path(os.getenv("ROCM_PATH", "/opt/rocm")) / "bin"
        for src in (install_rocprof_sdk.tools_dir() / install_rocprof_sdk.COMPUTE,
                    bin_dir.parent / "libexec/rocprofiler-compute", bin_dir,
                    Path(sysconfig.get_path("purelib")) / install_rocprof_sdk.COMPUTE):
            if (src / "roofline/run_benchmark.py").is_file():
                return src
    if console:
        console.print("  Installing AMD rocprof-compute for roofline measurements...")
    return install_rocprof_sdk.install(core=False, force=force) / install_rocprof_sdk.COMPUTE


_ROOFLINE_RESULT_SCHEMA = "rocprof-compute-native-gbps-v3"


def get_roofline_cache_path(cache_dir: str, gpu_model: str) -> Path:
    label = re.sub(r"[^a-z0-9._-]+", "-", gpu_model.lower()).strip(".-") or "gpu"
    digest = hashlib.sha256(gpu_model.encode()).hexdigest()[:12]
    root = Path(cache_dir).resolve()
    path = root / f"{label[:80]}-{digest}" / "roofline.csv"
    if not path.resolve().is_relative_to(root):
        raise ValueError("Roofline cache path escapes its configured root")
    return path


def _result_meta_path(csv_path: Path) -> Path:
    return csv_path.with_suffix(".meta.json")


def _result_cache_valid(csv_path: Path, provenance: dict | None = None) -> bool:
    meta = _result_meta_path(csv_path)
    if not (csv_path.exists() and meta.is_file()):
        return False
    try:
        m = json.loads(meta.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(m, dict) or provenance is None:
        return False
    try:
        from profilelens.profile.roofline import parse_roofline_csv

        if m.get("schema") != _ROOFLINE_RESULT_SCHEMA or m.get("provenance") != provenance:
            return False
        parse_roofline_csv(csv_path, device_index=provenance.get("device_index"))
    except (OSError, ValueError):
        return False
    return True


def run_roofline_benchmark(
    cache_dir: str,
    gpu_model: str,
    console: Console | None = None,
    force: bool = False,
    device_index: int = 0,
) -> Path:
    """Measure one reference for all ranks on a homogeneous system."""
    provenance = {"gpu_model": gpu_model, "host": socket.gethostname(), "device_index": device_index}
    identity_key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
    csv_path = get_roofline_cache_path(cache_dir, gpu_model).parent / identity_key / "roofline.csv"
    if not csv_path.resolve().is_relative_to(Path(cache_dir).resolve()):
        raise ValueError("Roofline cache path escapes its configured root")
    if _result_cache_valid(csv_path, provenance) and not force:
        if console:
            console.print(f"  [dim]Using cached roofline data: {csv_path}[/dim]")
        return csv_path

    bench_src = ensure_roofline_bench(console=console)
    workload_dir = csv_path.parent
    os.makedirs(workload_dir, exist_ok=True)

    from profilelens.profile.roofline import parse_roofline_csv

    if console:
        console.print(f"  Measuring rocprof-compute reference peaks on GPU {device_index}...")
    # Replace the cached CSV only after validating the new measurement.
    with tempfile.TemporaryDirectory(prefix=".measurement-", dir=workload_dir) as tmp:
        measured = Path(tmp) / "roofline.csv"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--src", str(bench_src),
               "--device", str(device_index), "--out", str(measured)]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Roofline benchmark timed out after 1800 s") from exc
        if result.returncode or not measured.is_file():
            raise RuntimeError(f"Roofline benchmark failed (exit {result.returncode}): "
                               f"{(result.stderr or result.stdout or '')[-1200:]}")
        try:
            parse_roofline_csv(measured, device_index=device_index)
        except ValueError as exc:
            raise RuntimeError(f"Roofline benchmark produced invalid data: {exc}") from exc
        measured.replace(csv_path)

    csv_path.with_suffix(".log").write_text((result.stdout or "") + (result.stderr or ""))
    _result_meta_path(csv_path).write_text(
        json.dumps({"schema": _ROOFLINE_RESULT_SCHEMA, "provenance": provenance}, indent=2)
    )
    return csv_path


def _run_benchmark_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--device", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    # Prefer the AMD package over the local roofline.py module.
    own_dir = Path(__file__).resolve().parent
    sys.path[:] = [args.src, *(p for p in sys.path if p and Path(p).resolve() != own_dir)]

    from roofline.run_benchmark import load_bench
    from utils.hip_interface import hipSetDevice

    hipSetDevice(args.device)
    bench = load_bench(args.device, {})
    # Only HBM bandwidth and arithmetic ceilings are needed.
    bench.unsupported_data_types = [*bench.unsupported_data_types, "MALL", "L2", "L1", "L0", "LDS"]
    bench.dump_csv(bench.run_benchmark(args.device), args.out)


if __name__ == "__main__":
    _run_benchmark_main()
