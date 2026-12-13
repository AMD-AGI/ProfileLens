# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Instrument the caller's GPU process while preserving its profiling boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path



@dataclass(frozen=True)
class Launch:
    path: Path
    framework: str
    argv: tuple[str, ...]
    cwd: str
    workload_kind: str
    workload_run_id: str
    sha256: str
    caller_request_sha256: str

    @property
    def command(self) -> bool:
        """Native commands own their profiling triggers."""
        return self.workload_kind == "command"

    def flag_value(self, flag: str) -> str | None:
        """Use the last occurrence across both supported flag forms."""
        for index in reversed(range(len(self.argv))):
            name, separator, value = self.argv[index].partition("=")
            if name == flag:
                if separator:
                    return value
                return self.argv[index + 1] if index + 1 < len(self.argv) else None
        return None

    @property
    def port(self) -> int:
        return int(self.flag_value("--port") or 8000)


class ServerAdapter:
    """Configure profiler flags and worker shutdown for the GPU server."""

    shutdown_grace_seconds = 200.0
    # SGLang workers need a flush request before shutdown.
    command_exit: tuple[str, float]

    def __init__(self, launch: Launch) -> None:
        self.launch = launch

    def configure_server(self, env: dict[str, str], trace_dir: Path) -> None:
        """Isolate profiler output for the server replay."""

    def command_hooks(self) -> dict[str, tuple[str, str]]:
        """Defaults for an in-process engine, applied only where the caller supplied no value."""
        return {}

    def roi_server_command(self, *, port: int, trace_dir: Path, roi: dict) -> list[str]:
        raise NotImplementedError

    def stop_server(self, server, *, capture_dir: Path, deadline: float, log) -> dict | None:
        """Return None to let the caller terminate the leader and wait for its workers."""
        return None


def adapter_for(launch: Launch) -> ServerAdapter:
    if launch.framework == "vllm":
        return VllmAdapter(launch)
    if launch.framework == "sglang":
        from profilelens.serving.sglang import SglangAdapter

        return SglangAdapter(launch)
    raise ValueError(f"unsupported server framework {launch.framework!r}, expected vllm or sglang")


def replace_flags(argv: list[str], *, drop: dict[str, int], add: list[str]) -> list[str]:
    """Replace selected flags, accounting for how many arguments each consumes."""
    out, index = [], 0
    while index < len(argv):
        arg = argv[index]
        name = arg.split("=", 1)[0]
        if name in drop:
            index += 1 + (0 if "=" in arg else drop[name])
            continue
        out.append(arg)
        index += 1
    return out + add


class VllmAdapter(ServerAdapter):
    """vLLM server flags bound the window opened by the profiler endpoints."""

    command_exit = ("wait", 120.0)

    def roi_server_command(self, *, port: int, trace_dir: Path, roi: dict) -> list[str]:
        bounds = ("--profiler-config.delay_iterations", "--profiler-config.max_iterations")
        if tuple(int(self.launch.flag_value(flag) or 0) for flag in bounds) != (
                roi["delay_steps"], roi["steps"] or 0):
            raise ValueError("the server's profiling window differs from the requested window")
        # Preserve the original iteration limits while disabling trace collection.
        drop = {"--host": 1, "--port": 1, "--shutdown-timeout": 1}
        drop.update({f"--profiler-config.{name}": 1 for name in (
            "profiler", "torch_profiler_dir", "capture_torch_profiler", "capture_torch_profiler_dir",
            "torch_profiler_with_memory", "torch_profiler_with_flops", "torch_profiler_with_stack",
            "torch_profiler_dump_cuda_time_total", "ignore_frontend")})
        add = ["--host", "127.0.0.1", "--port", str(port), "--shutdown-timeout", "150",
               "--profiler-config.profiler", "torch", "--profiler-config.torch_profiler_dir", str(trace_dir),
               "--profiler-config.torch_profiler_dump_cuda_time_total", "False",
               "--profiler-config.ignore_frontend", "True"]
        return replace_flags(list(self.launch.argv), drop=drop, add=add)

    def command_hooks(self) -> dict[str, tuple[str, str]]:
        return {"VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS": (
            "120", "asks the engine core to wait 120 s instead of 5 s for its workers before it ends them; the "
                   "program's own process manager is not bound by it (how each worker left: lives[].shutdown)")}

    def configure_server(self, env: dict[str, str], trace_dir: Path) -> None:
        env.update(VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS="120", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
