# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""SGLang scheduler shutdown and counter-only profiling settings."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

from profilelens.profile._proc_utils import process_identity, process_name
from profilelens.profile.capture_analysis import roi_audits
from profilelens.serving.adapters import ServerAdapter, replace_flags

# rocprofv3 writes one file of each kind when a worker exits.
_COUNTER_FILE_KINDS = ("kernel_trace", "marker_api_trace", "counter_collection", "agent_info")


def _running(pid: int) -> bool:
    return process_identity(pid) is not None


def descendants(pid: int) -> list[int]:
    """Enumerate live descendants from /proc in breadth-first order."""
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").glob("[0-9]*"):
        row = process_identity(int(entry.name))
        if row:
            children.setdefault(row["ppid"], []).append(row["pid"])
    found, queue = [], [pid]
    while queue:
        for child in children.get(queue.pop(0), []):
            found.append(child)
            queue.append(child)
    return found


def scheduler_pids(launcher: int, capture_dir: Path) -> list[int]:
    """Find live GPU workers belonging to the server this capture started."""
    children = set(descendants(launcher))
    owners = set()
    for audit in roi_audits(capture_dir):
        pid = audit["pid"]
        if pid not in children or not audit.get("roi_regions"):
            continue
        process = process_identity(pid)
        if process and process["start_ticks"] == audit.get("start_ticks"):
            owners.add(pid)
    # A worker without an audit may still need to flush its counter files.
    owners.update(pid for pid in children if process_name(pid).startswith("sglang::schedul") and _running(pid))
    return sorted(owners)


def counter_file_sizes(capture_dir: Path, pid: int) -> dict[str, int]:
    """Return worker file sizes, using -1 for missing files."""
    sizes = {}
    for kind in _COUNTER_FILE_KINDS:
        hits = list(Path(capture_dir).rglob(f"{pid}_{kind}.csv"))
        sizes[kind] = hits[0].stat().st_size if hits else -1
    return sizes


def stop_sequence(launcher: int, workers: list[int], capture_dir: Path, *, quiet_seconds: float = 5.0,
                  flush_timeout: float = 180.0, shutdown_deadline: float) -> dict:
    """Suspend the launcher while workers exit and flush their counters, then terminate the group."""
    record: dict = {"signal": "SIGSTOP to the launcher, SIGTERM to the workers, SIGKILL to the group",
                    "launcher": launcher, "workers": list(workers), "errors": []}
    started = time.monotonic()
    try:
        group = os.getpgid(launcher)
    except ProcessLookupError:
        group = None
        record["errors"].append(f"launcher {launcher} is already gone")
    if group is not None and launcher not in workers:
        try:
            os.kill(launcher, signal.SIGSTOP)
        except ProcessLookupError as error:
            record["errors"].append(f"SIGSTOP launcher: {error}")
    for pid in workers:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError as error:
            record["errors"].append(f"SIGTERM worker {pid}: {error}")
    signalled = time.monotonic()
    children = {pid: row["start_ticks"] for worker in workers for pid in descendants(worker)
                if (row := process_identity(pid))}
    record["worker_children"] = len(children)
    for pid in children:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    kill_children_at = signalled + 10.0
    deadline = min(shutdown_deadline, signalled + flush_timeout)
    last, stable_since = None, signalled
    while True:
        now = time.monotonic()
        if children and now >= kill_children_at:
            for pid, ticks in children.items():
                if (row := process_identity(pid)) and row["start_ticks"] == ticks:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            children.clear()
        sizes = {pid: counter_file_sizes(capture_dir, pid) for pid in workers}
        complete = bool(workers) and all(min(size.values()) > 0 for size in sizes.values())
        if sizes != last:
            last, stable_since = sizes, now
        exited = not any(_running(pid) for pid in workers)
        if complete and (exited or now - stable_since >= quiet_seconds):
            record["flushed"] = True
            record["flush_judged_by"] = "workers exited" if exited else f"files quiet for {quiet_seconds:g} s"
            break
        if exited and not complete and now - stable_since >= 1.0:
            record["flushed"] = False
            record["errors"].append(f"the workers exited without writing all four counter files: {sizes}")
            break
        if now >= deadline:
            record["flushed"] = False
            record["errors"].append(f"counter files incomplete after {now - signalled:.1f} s: {sizes}")
            break
        time.sleep(0.1)
    record["counter_file_bytes"] = {str(pid): size for pid, size in (last or {}).items()}
    record["flush_wait_seconds"] = round(time.monotonic() - signalled, 3)
    if group is not None:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
        gone_by = min(shutdown_deadline, time.monotonic() + 90)
        members = [launcher, *workers]
        while time.monotonic() < gone_by and any(_running(pid) for pid in members):
            time.sleep(0.2)
        survivors = [pid for pid in members if _running(pid)]
        if survivors:
            record["errors"].append(f"still running after SIGKILL: {survivors}")
    record["seconds"] = round(time.monotonic() - started, 1)
    return record


class SglangAdapter(ServerAdapter):
    """Ask in-process workers to flush before SGLang can kill them."""

    command_exit = ("request", 120.0)
    flush_timeout_seconds = 180.0

    def configure_server(self, env: dict[str, str], trace_dir: Path) -> None:
        env.pop("SGLANG_GRAPH_BATCH_CAPTURE", None)
        env.update(SGLANG_TORCH_PROFILER_DIR=str(trace_dir), TRACELENS_SHAPE_DISCOVERY="0")
        if env.get("PYTHONPATH"):
            env["PYTHONPATH"] = os.pathsep.join(
                path for path in env["PYTHONPATH"].split(os.pathsep) if "/kernel_shape_tool" not in path
            )

    def roi_server_command(self, *, port: int, trace_dir: Path, roi: dict) -> list[str]:
        # The caller supplies the original iteration bounds through /start_profile.
        drop = {"--host": 1, "--port": 1, "--enable-profile-cuda-graph": 0,
                "--enable-shape-discovery-for-cuda-graph-profile": 0}
        return replace_flags(list(self.launch.argv), drop=drop, add=["--host", "127.0.0.1", "--port", str(port)])

    def stop_server(self, server, *, capture_dir: Path, deadline: float, log) -> dict | None:
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))  # Allow the scheduler to go idle.
        workers = scheduler_pids(server.pid, capture_dir)
        if not workers:
            return None
        log(f"stopping the SGLang server: launcher {server.pid} held, worker(s) {workers} ended first")
        record = stop_sequence(server.pid, workers, capture_dir, flush_timeout=self.flush_timeout_seconds,
                               shutdown_deadline=deadline)
        try:
            server.wait(timeout=min(60.0, max(0.0, deadline - time.monotonic())))
        except Exception:  # noqa: BLE001
            pass
        record.update(returncode=server.returncode, forced=not record.get("flushed", False))
        return record
