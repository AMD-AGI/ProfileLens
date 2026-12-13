# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Wrapper for rocprofv3 command building and execution."""

from __future__ import annotations

import glob as _glob
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from profilelens.profile import install_rocprof_sdk

if TYPE_CHECKING:
    from rich.console import Console

# Bundled region-relative librocprofiler-sdk-tool.so overlays.
_ROCPROF_PATCH_DIR = Path(__file__).resolve().parents[2] / "rocprof-patch"


def find_rocprofv3(config_path: str | None = None) -> str:
    """Prefer a compatible configured or PATH launcher, otherwise use the private AMD wheel."""
    if config_path is None:
        from profilelens.config import load_config
        config_path = load_config().profiling.rocprofv3_path
    executable = shutil.which(os.path.expanduser(config_path) if config_path else "rocprofv3")
    if executable:
        try:
            output = subprocess.run([executable, "--version"], text=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=30, check=True).stdout
            # Read the SDK version separately from the ROCm and compiler versions.
            match = re.search(r"(?im)^\s*version\s*[:=]\s*v?(\d+)\.(\d+)\.(\d+)", output)
            if match and tuple(map(int, match.groups())) >= (1, 4, 1):
                return os.path.abspath(executable)
        except (OSError, subprocess.SubprocessError):
            pass
    return str(install_rocprof_sdk.install() / install_rocprof_sdk.PROFILER)


def roctx_environment(profiler: str) -> dict[str, str]:
    """Bind the worker's profiling markers without putting another HIP runtime on its library path."""
    lib = Path(profiler).resolve().parent.parent / "lib"
    for filename in ("librocprofiler-sdk-roctx.so.1", "librocprofiler-sdk-roctx.so"):
        if (lib / filename).is_file():
            return {"PROFILELENS_ROCTX_LIB": str(lib / filename)}
    return {}


def run_avail(profiler: str, arguments: list[str], timeout: float = 120) -> subprocess.CompletedProcess:
    """Ask the selected launcher's companion tool about GPUs and counter compatibility."""
    avail = Path(profiler).with_name("rocprofv3-avail")
    env = os.environ.copy()
    # AMD's wheel ships the versioned library without the development symlink.
    library = avail.resolve().parent.parent / "lib/rocprofiler-sdk/librocprofv3-list-avail.so.1"
    if library.is_file():
        env["ROCPROF_LIST_AVAIL_TOOL_LIBRARY"] = str(library)
    try:
        return subprocess.run([str(avail), *arguments], env=env, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"Cannot run {avail}: {error}") from error


@dataclass(frozen=True)
class GpuInfo:
    """Metric units and display label for the caller's homogeneous allocation."""

    arch: str
    model: str
    wave_size: int


def gpu_info(profiler: str, device_index: int = 0) -> GpuInfo:
    """Read one representative GPU from the caller's homogeneous allocation."""
    result = run_avail(profiler, ["-d", str(device_index), "list", "--agent"])
    if result.returncode:
        raise RuntimeError(f"rocprofv3-avail list --agent failed: {result.stderr.strip() or result.stdout.strip()}")
    fields = {key.strip().lower(): value.strip() for line in result.stdout.splitlines()
              for key, sep, value in (line.partition(":"),) if sep}
    name = fields.get("name", "")
    arch = re.search(r"gfx[0-9a-z]+", name + " " + fields.get("gfx_target_version", ""), re.I)
    wave = fields.get("wave_front_size", "")
    if not arch or not wave.isdecimal() or int(wave) <= 0:
        raise RuntimeError("rocprofv3-avail did not report the GPU architecture and wave size")
    model = fields.get("product_name") or fields.get("model_name") or name
    return GpuInfo(arch.group().lower(), model, int(wave))


def find_rocprofv3_avail(rocprofv3_path: str = "") -> str:
    """Locate the ``rocprofv3-avail`` paired with the selected profiler."""
    if rocprofv3_path:
        sibling = Path(rocprofv3_path).resolve().with_name("rocprofv3-avail")
        if sibling.is_file() and os.access(sibling, os.X_OK):
            return str(sibling)

    found = shutil.which("rocprofv3-avail")
    if found:
        return found

    versioned = sorted(_glob.glob("/opt/rocm-*/bin/rocprofv3-avail"), reverse=True)
    for candidate in (Path("/opt/rocm/bin/rocprofv3-avail"), *map(Path, versioned)):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    raise RuntimeError(
        "rocprofv3-avail not found. Install the ROCprofiler-SDK tools from the "
        "same ROCm release as rocprofv3."
    )


def _parse_counter_info(output: str) -> frozenset[str]:
    return frozenset(
        match.group(1)
        for match in re.finditer(
            r"(?m)^\s*Counter_Name\s*:\s*(\S+)\s*$",
            output,
        )
    )


def list_available_counters(
    profiler: str,
    device_index: int = 0,
) -> frozenset[str]:
    result = run_avail(profiler, ["-d", str(device_index), "info", "--pmc"])
    counters = _parse_counter_info(result.stdout) if result.returncode == 0 else frozenset()
    if not counters:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"could not read the runtime PMC inventory: {detail}")
    return counters


def counter_set_supported(
    profiler: str,
    counters: tuple[str, ...],
    device_index: int = 0,
) -> tuple[bool, str]:
    """Check whether the SDK can collect all requested counters in one pass."""
    if not counters:
        return True, ""
    result = run_avail(profiler, ["-d", str(device_index), "pmc-check", *counters])
    output = result.stdout.strip()
    detail = (result.stderr or output).strip()
    success_marker = "Following input counters can be collected together"
    supported = result.returncode == 0 and success_marker in output
    if not supported and not detail:
        detail = "rocprofv3-avail rejected the combined counter set"
    return supported, detail


def _read_rocprofv3_versions(rocprofv3_path: str) -> tuple[int | None, int | None, str]:
    """Parse `rocprofv3 --version` into (sdk_soversion_major, rocm_major, raw_text)."""
    try:
        out = subprocess.run(
            [rocprofv3_path, "--version"],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"could not run `{rocprofv3_path} --version`: {e}"
        ) from e

    sdk_m = re.search(r"(?m)^\s*version:\s*(\d+)\.", out)
    rocm_m = re.search(r"(?m)^\s*rocm_version:\s*(\d+)\.", out)
    sdk_major = int(sdk_m.group(1)) if sdk_m else None
    rocm_major = int(rocm_m.group(1)) if rocm_m else None
    return sdk_major, rocm_major, out


def prepare_patched_rocprofv3(
    rocprofv3_path: str,
    work_dir: str,
    console: Console | None = None,
) -> tuple[str, str]:
    """Use native selected-region counting (SDK >= 1.4.1) or the bundled overlay."""
    # 1.4.1 is the first SDK with the counter-context deferral (rocm-systems #6930).
    sdk_major, rocm_major, raw = _read_rocprofv3_versions(rocprofv3_path)
    version_match = re.search(r"(?m)^\s*version:\s*(\d+)\.(\d+)\.(\d+)", raw)
    sdk_version = tuple(map(int, version_match.groups())) if version_match else ()
    if sdk_major == 1 and sdk_version >= (1, 4, 1):
        if console:
            console.print(
                "  [bold green]Using native rocprofv3 selected-region counting[/bold green] "
                f"(SDK {'.'.join(map(str, sdk_version))})"
            )
        return "", ""
    if sdk_major != 1 or rocm_major is None or rocm_major < 7:
        raise RuntimeError(
            "ProfileLens requires a patchable rocprofv3 (rocprofiler-sdk "
            "soversion 1 and ROCm major >= 7) to collect PMC counters correctly.\n"
            f"  rocprofv3: {rocprofv3_path}\n"
            f"  detected sdk soversion: {sdk_major}, rocm major: {rocm_major}\n"
            "  The region-relative kernel-iteration fix is only available for the "
            "ROCm 7.x rocprof-sdk tool. Incompatible rocprofv3.\n"
            f"  `rocprofv3 --version` reported:\n{raw}"
        )

    patched_tool = (
        _ROCPROF_PATCH_DIR / f"{rocm_major}.x" / "librocprofiler-sdk-tool.so"
    )
    if not patched_tool.is_file():
        raise RuntimeError(
            f"ProfileLens has no patched tool lib for ROCm {rocm_major}.x: "
            f"{patched_tool} is missing.\n"
            "  Build one from the matching rocprofiler-sdk source with the "
            "region-relative patch (see rocprof-patch/<major>.x/README.md)."
        )

    install_root = Path(rocprofv3_path).resolve().parent.parent  # .../bin/rocprofv3 -> install root
    sys_lib = install_root / "lib"
    sys_tool_dir = sys_lib / "rocprofiler-sdk"
    if not sys_tool_dir.is_dir():
        raise RuntimeError(
            f"could not locate the ROCm lib dir for {rocprofv3_path} "
            f"(expected {sys_tool_dir} to exist)."
        )

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    for stale in work.glob(".rocprof_prefix*"):
        shutil.rmtree(stale, ignore_errors=True)
    prefix = work / f".rocprof_prefix_{time.strftime('%Y%m%d%H%M%S')}"
    plib = prefix / "lib"
    ptool_dir = plib / "rocprofiler-sdk"
    ptool_dir.mkdir(parents=True, exist_ok=True)

    def _relink(target, link: Path) -> None:

        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir():
            shutil.rmtree(link, ignore_errors=True)
        link.symlink_to(target)

    for f in sys_lib.glob("librocprofiler-sdk*.so*"):
        _relink(f.resolve(), plib / f.name)
    for f in sys_tool_dir.glob("*"):
        _relink(f.resolve(), ptool_dir / f.name)

    for f in list(ptool_dir.glob("librocprofiler-sdk-tool.so*")):
        f.unlink()
    real_tool = ptool_dir / "librocprofiler-sdk-tool.so.1.1.0"
    shutil.copy2(patched_tool, real_tool)
    _relink("librocprofiler-sdk-tool.so.1.1.0", ptool_dir / "librocprofiler-sdk-tool.so.1")
    _relink("librocprofiler-sdk-tool.so.1", ptool_dir / "librocprofiler-sdk-tool.so")

    metrics_path = ""
    sys_share = install_root / "share" / "rocprofiler-sdk"
    if sys_share.is_dir():
        _relink(sys_share.resolve(), prefix / "share")
        metrics_path = str(sys_share.resolve())
        (prefix / "share").unlink()
        (prefix / "share").mkdir(exist_ok=True)
        _relink(sys_share.resolve(), prefix / "share" / "rocprofiler-sdk")

    if console:
        console.print(
            f"  [bold green]Using region-relative patched rocprofv3[/bold green] "
            f"(ROCm {rocm_major}.x, sdk soversion {sdk_major})"
        )
        console.print(f"  [dim]--rocm-root {prefix}[/dim]")

    return str(prefix), metrics_path


def build_command(
    rocprofv3_path: str,
    output_dir: str,
    counters: tuple[str, ...],
    kernel_regex: str,
    user_command: list[str],
    output_format: str = "csv",
    iteration_ids: list[int] | None = None,
    disable_signal_handlers: bool = True,
    process_sync: bool = False,
    kernel_trace: bool = True,
    selected_regions: bool = True,
    marker_trace: bool = True,
    rocm_root: str = "",
) -> list[str]:
    """Build the full rocprofv3 command line."""
    cmd = [rocprofv3_path]
    if rocm_root:
        cmd.extend(["--rocm-root", rocm_root])
    cmd.extend(["--output-directory", output_dir])
    if kernel_trace:
        cmd.append("--kernel-trace")
    if marker_trace:
        cmd.append("--marker-trace")
    cmd.extend(["--output-format", output_format])

    if disable_signal_handlers:
        cmd.extend(["--disable-signal-handlers", "true"])

    # Peer sync can deadlock a parent waiting on its child.
    cmd.extend(["--process-sync", "true" if process_sync else "false"])

    if selected_regions:
        cmd.extend(["--selected-regions", "true"])

    if counters:
        cmd.append("--pmc")
        cmd.extend(counters)

    if kernel_regex:
        cmd.extend(["--kernel-include-regex", kernel_regex])

    if iteration_ids:

        ids = sorted(set(iteration_ids))
        ranges: list[tuple[int, int]] = []
        for i in ids:
            if ranges and i == ranges[-1][1] + 1:
                ranges[-1] = (ranges[-1][0], i)
            else:
                ranges.append((i, i))
        cmd.append("--kernel-iteration-range")
        cmd.extend(f"[{lo}-{hi}]" for lo, hi in ranges)

    cmd.append("--")
    cmd.extend(user_command)
    return cmd


def build_kernel_regex(kernel_names: list[str]) -> str:
    """Build a regex that matches any of the given kernel names exactly."""
    if not kernel_names:
        return ""
    import re as _re

    from profilelens.profile.kernel_names import kernel_name_variants

    alternatives: list[str] = []
    seen: set[str] = set()
    for name in kernel_names:
        for variant in kernel_name_variants(name):
            if variant and variant not in seen:
                seen.add(variant)
                alternatives.append(_re.escape(variant))
    if not alternatives:
        return ""
    return "^(" + "|".join(alternatives) + ")$"


def _looks_like_script_entry(user_command: list[str]) -> bool:
    """True when the workload is launched through a shell script."""
    if not user_command:
        return False
    if os.path.basename(user_command[0]) in {"bash", "sh"} and len(user_command) >= 2:
        return True
    return user_command[0].endswith((".sh", ".bash"))


def run_profile(
    rocprofv3_path: str,
    output_dir: str,
    counters: tuple[str, ...],
    kernel_regex: str,
    user_command: list[str],
    console: Console | None = None,
    iteration_ids: list[int] | None = None,
    workload_timeout: float = 0.0,
    workload_idle_timeout: float = 1800.0,
) -> tuple[bool, str]:
    """Execute rocprofv3 and return (success, stderr_output)."""
    from profilelens.profile.server_mode import build_wrapper_script, detect_server

    os.makedirs(output_dir, exist_ok=True)

    rocm_root, metrics_path = prepare_patched_rocprofv3(
        rocprofv3_path, output_dir, console=console
    )

    server_info = detect_server(user_command)
    final_command = user_command
    server_mode = server_info is not None

    if server_mode:
        rocp_prefix = build_command(
            rocprofv3_path, output_dir, counters, kernel_regex,
            user_command=[],
            iteration_ids=iteration_ids,
            disable_signal_handlers=True,
            kernel_trace=False,
            rocm_root=rocm_root,
        )
        if rocp_prefix and rocp_prefix[-1] == "--":
            rocp_prefix.pop()

        wrapper_path = Path(output_dir) / "profilelens_server_wrapper.sh"
        final_command = build_wrapper_script(
            server_info, rocp_prefix, wrapper_path, user_command,
        )
        cmd = final_command
        if console:
            console.print(
                f"  [bold green]Server-mode detected[/bold green] "
                f"({server_info.cmd_name}): rocprofv3 will wrap [italic]"
                f"{server_info.cmd_name} serve[/italic] directly, not bash."
            )
            console.print(f"  [dim]Wrapper written to: {wrapper_path}[/dim]")
    else:
        cmd = build_command(
            rocprofv3_path, output_dir, counters, kernel_regex, user_command,
            iteration_ids=iteration_ids,
            rocm_root=rocm_root,
        )
        if console and _looks_like_script_entry(user_command):
            console.print(
                "  [yellow]No server launch recognized in this script; rocprofv3 "
                "will instrument the entire process tree.[/yellow]\n"
                "  [dim]Helpers also inherit instrumentation. Peer synchronization "
                "is disabled; the workload must stop and join its workers so their "
                "per-process profiling output is flushed before returning.[/dim]"
            )

    cmd_log_path = os.path.join(output_dir, "rocprofv3_cmd.log")
    with open(cmd_log_path, "w") as f:
        f.write(" ".join(repr(a) if " " in a else a for a in cmd) + "\n")

    if console:
        console.print(f"  [dim]Running: {' '.join(cmd[:6])} ... {' '.join(cmd[-3:])}[/dim]")
        console.print(f"  [dim]Full command saved to: {cmd_log_path}[/dim]")

    stdout_path = os.path.join(output_dir, "rocprofv3_stdout.log")
    stderr_path = os.path.join(output_dir, "rocprofv3_stderr.log")

    shim_dir = str(Path(__file__).resolve().parent / "_worker_shim")
    child_env = os.environ.copy()
    existing_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = (
        shim_dir + os.pathsep + existing_pp if existing_pp else shim_dir
    )
    child_env["PROFILELENS_ROCPROF_FINALIZE"] = "fork"
    audit_dir = os.path.join(output_dir, ".profilelens_audit")
    os.makedirs(audit_dir, exist_ok=True)
    child_env["PROFILELENS_AUDIT_DIR"] = audit_dir
    child_env["PROFILELENS_PHASE2"] = "1"
    child_env["PROFILELENS_NATIVE_SELECTED_REGIONS"] = "0" if rocm_root else "1"
    if "PROFILELENS_GRAPH_PLAN" not in child_env:
        base = Path(output_dir)
        for candidate in (base / ".profilelens_dtype_phase1",
                          base.parent / ".profilelens_dtype_phase1"):
            if candidate.is_dir() and any(candidate.glob("*.json")):
                child_env["PROFILELENS_GRAPH_PLAN"] = str(candidate)
                break
    if metrics_path:
        child_env["ROCPROFILER_METRICS_PATH"] = metrics_path
    lib_dir = Path(rocm_root) / "lib"
    if rocm_root and lib_dir.is_dir():
        existing_ld = child_env.get("LD_LIBRARY_PATH", "")
        child_env["LD_LIBRARY_PATH"] = (
            str(lib_dir) + os.pathsep + existing_ld if existing_ld else str(lib_dir)
        )

    from profilelens.profile._proc_utils import (
        WorkloadTimeout,
        reap_process_group,
        wait_with_watchdog,
    )

    try:
        with open(stdout_path, "w") as so, open(stderr_path, "w") as se:
            proc = subprocess.Popen(
                cmd, stdout=so, stderr=se, text=True, env=child_env,
                start_new_session=True,
            )
            try:
                returncode = wait_with_watchdog(
                    proc,
                    wall_timeout=workload_timeout,
                    idle_timeout=workload_idle_timeout,
                    progress_paths=(stdout_path, stderr_path),
                )
            finally:
                reap_process_group(proc.pid, console=console, label="Phase 2", log_dir=output_dir)
    except WorkloadTimeout as exc:
        reap_process_group(proc.pid, console=console, label="Phase 2 (timeout)", log_dir=output_dir)
        return False, f"rocprofv3 workload {exc.reason}"
    except FileNotFoundError:
        return False, f"rocprofv3 not found at {rocprofv3_path}"

    class _R:
        pass
    result = _R()
    result.returncode = returncode

    try:
        with open(stderr_path) as f:
            stderr_text = f.read()
    except OSError:
        stderr_text = ""

    if result.returncode != 0:
        try:
            with open(stdout_path) as f:
                stdout_text = f.read()
        except OSError:
            stdout_text = ""
        msg = stderr_text or stdout_text or f"Exit code {result.returncode}"
        return False, msg

    return True, stderr_text
