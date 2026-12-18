# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Locate the profiler and run its counter tools without changing the workload runtime."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from profilelens.profile import install_rocprof_sdk

if TYPE_CHECKING:
    from rich.console import Console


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
) -> list[str]:
    cmd = [rocprofv3_path, "--output-directory", output_dir]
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
    """Match complete device symbols in the rocprofv3 kernel filter."""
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
    if not user_command:
        return False
    if os.path.basename(user_command[0]) in {"bash", "sh"} and len(user_command) >= 2:
        return True
    return user_command[0].endswith((".sh", ".bash"))


_SCRATCH_NAME = re.compile(r"^(\d+)-(\d+)-")
SCRATCH_RECORD = "profiler_scratch.json"


class ProfilerScratch:
    """Track rocprofv3 scratch files in a shared working directory."""

    def __init__(self, source: Path, target: Path, audit_dirs: "tuple[Path, ...]") -> None:
        self.source, self.target, self.audit_dirs = source, target, audit_dirs
        self.pids: "set[int]" = set()
        self._before = self._listing()

    def _listing(self) -> dict:
        found = {}
        with contextlib.suppress(OSError):
            for entry in os.scandir(self.source):
                with contextlib.suppress(OSError):
                    stat = entry.stat(follow_symlinks=False)
                    found[entry.name] = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
        return found

    def launched(self, pid: int) -> None:
        """Register the launcher PID for scratch-file ownership checks."""
        self.pids.add(int(pid))

    def _recorded_pids(self) -> "set[int]":
        # Worker audit filenames encode the PIDs belonging to this run.
        pids = set(self.pids)
        for directory in self.audit_dirs:
            with contextlib.suppress(OSError):
                pids.update(int(Path(name).stem) for name in os.listdir(directory)
                            if name.endswith(".json") and Path(name).stem.isdecimal())
        return pids

    def collect(self) -> dict:
        """Move only changed regular files whose PID or parent PID belongs to this run."""
        record = {"directory": str(self.source), "moved_to": str(self.target), "moved": [], "left_in_place": []}
        if not self.source.is_dir() or self.source.resolve() == self.target.resolve():
            return record
        pids = self._recorded_pids()
        for name, identity in sorted(self._listing().items()):
            if self._before.get(name) == identity:
                continue
            path = self.source / name
            match = _SCRATCH_NAME.match(name)
            owned = (match is not None and path.is_file() and not path.is_symlink()
                     and bool({int(match.group(1)), int(match.group(2))} & pids))
            if owned:
                try:
                    self.target.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(path), str(self.target / name))
                    record["moved"].append(name)
                    continue
                except OSError:
                    pass
            record["left_in_place"].append(str(path))
        if record["moved"] or record["left_in_place"]:
            record["processes"] = sorted(pids)
            with contextlib.suppress(OSError):
                (self.target.parent / SCRATCH_RECORD).write_text(json.dumps(record, indent=1) + "\n")
        return record


@contextlib.contextmanager
def profiler_scratch_in(run_dir: "str | Path", cwd: "str | Path | None" = None, *,
                        audit_dirs: "tuple[str | Path, ...]" = ()):
    """Collect this run's .rocprofv3 files on exit and record any files left in place."""
    scratch = ProfilerScratch(Path(cwd or os.getcwd()) / ".rocprofv3", Path(run_dir) / ".rocprofv3",
                              tuple(Path(directory) for directory in audit_dirs))
    try:
        yield scratch
    finally:
        scratch.collect()


def run_profile(
    profiler: str,
    output_dir: str,
    counters: tuple[str, ...],
    kernel_regex: str,
    user_command: list[str],
    console: Console | None = None,
    iteration_ids: list[int] | None = None,
    workload_timeout: float = 0.0,
    workload_idle_timeout: float = 1800.0,
    *,
    kineto_collection: bool = True,
    graph_plan_dir: str | None = None,
) -> tuple[bool, str]:
    """Run the workload under rocprofv3 with counting restricted to selected regions."""
    from profilelens.profile.capture import phase2_worker_environment
    from profilelens.profile.server_mode import build_wrapper_script, detect_server

    os.makedirs(output_dir, exist_ok=True)
    if console:
        console.print(f"  Using rocprofv3 selected regions: {profiler}", markup=False)

    server_info = detect_server(user_command)
    server_mode = server_info is not None

    if server_mode:
        rocp_prefix = build_command(
            profiler, output_dir, counters, kernel_regex,
            user_command=[],
            iteration_ids=iteration_ids,
            disable_signal_handlers=True,
            # Native dispatches provide the join keys when Kineto is disabled.
            kernel_trace=not kineto_collection,
        )
        if rocp_prefix and rocp_prefix[-1] == "--":
            rocp_prefix.pop()

        wrapper_path = Path(output_dir) / "profilelens_server_wrapper.sh"
        cmd = build_wrapper_script(
            server_info, rocp_prefix, wrapper_path, user_command,
        )
        if console:
            console.print(
                f"  [bold green]Server-mode detected[/bold green] "
                f"({server_info}): rocprofv3 will wrap the server directly."
            )
            console.print(f"  [dim]Wrapper written to: {wrapper_path}[/dim]")
    else:
        cmd = build_command(
            profiler, output_dir, counters, kernel_regex, user_command,
            iteration_ids=iteration_ids,
        )
        if console and _looks_like_script_entry(user_command):
            console.print(
                "  [yellow]No server launch recognized in this script; rocprofv3 "
                "will instrument the entire process tree.[/yellow]\n"
                "  [dim]Helpers also inherit instrumentation. Peer synchronization "
                "is disabled; the workload must stop and join its workers so their "
                "per-process profiling output is flushed before returning.[/dim]"
            )

    stdout_path = os.path.join(output_dir, "rocprofv3_stdout.log")
    stderr_path = os.path.join(output_dir, "rocprofv3_stderr.log")

    audit_dir = os.path.join(output_dir, ".profilelens_audit")
    os.makedirs(audit_dir, exist_ok=True)
    child_env = os.environ.copy()
    child_env.update(roctx_environment(profiler))
    child_env.update(phase2_worker_environment(
        audit_dir, pythonpath=child_env.get("PYTHONPATH", ""),
        kineto_collection=kineto_collection,
    ))
    if not kineto_collection:
        # Standalone profiler triggers must remain independent of server readiness.
        child_env.pop("PROFILELENS_ARM_FILE", None)
    # Graph identities are local to the current trace pass.
    child_env.pop("PROFILELENS_GRAPH_PLAN", None)
    if graph_plan_dir:
        child_env["PROFILELENS_GRAPH_PLAN"] = str(Path(graph_plan_dir).resolve())

    from profilelens.profile._proc_utils import (
        WorkloadTimeout,
        reap_process_group,
        wait_with_watchdog,
    )

    try:
        with profiler_scratch_in(output_dir, audit_dirs=(audit_dir,)) as scratch, \
                open(stdout_path, "w") as so, open(stderr_path, "w") as se:
            proc = subprocess.Popen(
                cmd, stdout=so, stderr=se, text=True, env=child_env,
                start_new_session=True,
            )
            try:
                scratch.launched(proc.pid)
                returncode = wait_with_watchdog(
                    proc,
                    wall_timeout=workload_timeout,
                    idle_timeout=workload_idle_timeout,
                    progress_paths=(stdout_path, stderr_path),
                )
            finally:
                reap_process_group(proc.pid, console=console, label="Phase 2", log_dir=output_dir)
    except WorkloadTimeout as exc:
        return False, f"rocprofv3 workload {exc.reason}"
    except FileNotFoundError:
        return False, f"rocprofv3 not found at {profiler}"

    try:
        with open(stderr_path) as f:
            stderr_text = f.read()
    except OSError:
        stderr_text = ""

    if returncode != 0:
        try:
            with open(stdout_path) as f:
                stdout_text = f.read()
        except OSError:
            stdout_text = ""
        msg = stderr_text or stdout_text or f"Exit code {returncode}"
        return False, msg

    return True, stderr_text
