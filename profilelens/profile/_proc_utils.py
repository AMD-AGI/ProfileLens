# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Process-group helpers shared by both ProfileLens phases."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any


class WorkloadTimeout(subprocess.TimeoutExpired):
    """The workload exceeded a wall-clock or idle limit."""

    def __init__(self, cmd: Any, timeout: float, reason: str) -> None:
        super().__init__(cmd, timeout)
        self.reason = reason


def _group_cpu_seconds(pgid: int) -> float:
    ticks = 0
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            # The process name in /proc/<pid>/stat may contain spaces and parentheses.
            stat = Path("/proc", entry, "stat").read_bytes().rsplit(b") ", 1)[1].split()
            if int(stat[2]) != pgid:
                continue
            ticks += int(stat[11]) + int(stat[12])  # utime + stime
        except (OSError, IndexError, ValueError):
            continue
    return ticks / os.sysconf("SC_CLK_TCK")


def _newest_mtime(paths) -> float:
    newest = 0.0
    for path in paths:
        try:
            newest = max(newest, os.stat(path).st_mtime)
        except OSError:
            continue
    return newest


def wait_with_watchdog(
    proc: Any,
    *,
    wall_timeout: float = 0.0,
    idle_timeout: float = 0.0,
    progress_paths: Any = (),
    poll_s: float = 5.0,
) -> int:
    """Wait for ``proc``, raising WorkloadTimeout on wall-clock or idle limits."""
    if wall_timeout <= 0 and idle_timeout <= 0:
        return proc.wait()

    started = time.monotonic()
    last_progress = started
    last_cpu = _group_cpu_seconds(proc.pid)
    last_mtime = _newest_mtime(progress_paths)

    while True:
        try:
            return proc.wait(timeout=poll_s)
        except subprocess.TimeoutExpired:
            pass

        now = time.monotonic()
        if wall_timeout > 0 and now - started >= wall_timeout:
            raise WorkloadTimeout(
                getattr(proc, "args", None), wall_timeout,
                f"ran for {now - started:.0f}s, exceeding the "
                f"{wall_timeout:.0f}s total limit (--workload-timeout)",
            )

        cpu, mtime = _group_cpu_seconds(proc.pid), _newest_mtime(progress_paths)
        if cpu > last_cpu + 0.01 or mtime > last_mtime:
            last_cpu, last_mtime, last_progress = cpu, mtime, now
        elif idle_timeout > 0 and now - last_progress >= idle_timeout:
            raise WorkloadTimeout(
                getattr(proc, "args", None), idle_timeout,
                f"made no progress for {now - last_progress:.0f}s -- no CPU time "
                f"and no new output from the process group. Exceeds the "
                f"{idle_timeout:.0f}s limit (--workload-idle-timeout)",
            )


def _group_has_live_members(pgid: int) -> bool:
    return any(group_members(pgid))


def reap_process_group(
    leader_pid: int,
    console: Any = None,
    label: str = "",
    *,
    sigint_grace_s: float = 60.0,
    log_dir: str | os.PathLike[str] | None = None,
    proc: Any = None,
) -> None:
    """Drain the session and reap its leader without waiting on zombies."""
    pgid = leader_pid
    if pgid <= 1 or pgid == os.getpgrp():
        raise ValueError("refusing to signal an unowned process group")
    try:
        if os.getpgid(leader_pid) != pgid:
            raise ValueError("workload leader does not own its process group")
    except ProcessLookupError:
        pass  # Descendants may outlive the session leader.

    def reap_leader(*, wait=False):
        if proc is not None:
            if wait:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            else:
                proc.poll()
        else:
            try:
                os.waitpid(leader_pid, os.WNOHANG)
            except ChildProcessError:
                pass

    reap_leader()
    if not _group_has_live_members(pgid):
        reap_leader(wait=True)
        return
    try:
        os.killpg(pgid, signal.SIGINT)
    except ProcessLookupError:
        reap_leader()
        return

    deadline = time.monotonic() + sigint_grace_s
    while time.monotonic() < deadline:
        reap_leader()
        if not _group_has_live_members(pgid):
            reap_leader(wait=True)
            return
        time.sleep(min(0.1, max(0, deadline - time.monotonic())))

    if console:
        hint = _peer_wait_hint(log_dir)
        if hint:
            console.print(hint)
        console.print(
            f"  [yellow][{label}] workload process group (pgid={pgid}) did not "
            f"exit within {sigint_grace_s:.0f}s after SIGINT; falling back to "
            f"SIGKILL — rocprofv3 finalization for any still-running subprocess "
            f"will be incomplete[/yellow]"
        )
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if proc is not None:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    else:
        reap_leader()


_PEER_WAIT_RE = re.compile(r"will wait for all (\d+) peer processes")


def _peer_wait_hint(log_dir: str | os.PathLike[str] | None) -> str:
    if not log_dir:
        return ""
    peers = 0
    for name in ("rocprofv3_stdout.log", "rocprofv3_stderr.log"):
        path = Path(log_dir) / name
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for m in _PEER_WAIT_RE.finditer(text):
            peers = max(peers, int(m.group(1)))
    if not peers:
        return ""
    return (
        f"  [yellow]rocprofv3 is waiting for {peers} peer process(es) under the same "
        f"parent to exit — the group cannot drain until they do.[/yellow]\n"
        f"  [dim]This happens when the whole process tree is instrumented and the "
        f"workload keeps a non-GPU helper alive. Profiling the server process "
        f"directly (server mode) avoids it.[/dim]"
    )


def cause_line(text: str, limit: int = 600) -> str:
    """Keep diagnostics on one line in the capture summary."""
    said = " ".join(str(text).split())
    return said if len(said) <= limit else said[:limit].rstrip() + " ... (cut)"


_KILL_WAIT_SECONDS = 10.0


def _boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() or None
    except OSError:
        return None


def _row(pid: int) -> "dict | str | None":
    """Return a live process, None for an exited process, or a diagnostic for a failed lookup."""
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    except (IndexError, OSError) as error:
        return f"/proc/{pid}/stat: {type(error).__name__}"
    try:
        if fields[0] in ("Z", "X"):
            return None
        return {"pid": int(pid), "ppid": int(fields[1]), "pgid": int(fields[2]), "sid": int(fields[3]), "start_ticks": int(fields[19])}
    except (ValueError, IndexError):
        return f"/proc/{pid}/stat: not in the form of a process row"


def _under(pid: int, pgid: int, sid: int) -> tuple[list[int], list[str]]:
    """Find all live processes matching the leader, its group or its session."""
    found, unreadable = [], []
    for entry in Path("/proc").glob("[0-9]*"):
        row = _row(int(entry.name))
        if isinstance(row, str):
            unreadable.append(row)
        elif row is not None and row["pid"] != os.getpid() and (
                row["pid"] == pid or row["pgid"] == pgid or row["sid"] == sid):
            found.append(row["pid"])
    return sorted(found), unreadable


def process_identity(pid: int) -> dict | None:
    row = _row(pid)
    return row if isinstance(row, dict) else None


def process_name(pid: int) -> str:
    try:
        return (Path("/proc") / str(pid) / "comm").read_text(errors="replace").strip()
    except OSError:
        return ""


def _named(pids) -> list[dict]:
    return [{"pid": pid, "name": process_name(pid)} for pid in sorted(set(pids))]


def group_members(group: int):
    """Iterate over live members only. Zombies can no longer write counters."""
    for entry in Path("/proc").glob("[0-9]*"):
        row = process_identity(int(entry.name))
        if row and row["pgid"] == group:
            yield row["pid"]


def write_server_identity(life: Path, pid: int) -> None:
    """Publish the leader identity so a later stop can guard against PID reuse."""
    (life / "server.pid").write_text(f"{pid}\n")
    row, boot = process_identity(pid), _boot_id()
    if row and boot:
        temporary = life / f".server.identity.{os.getpid()}.tmp"
        temporary.write_text(json.dumps({**row, "boot_id": boot}) + "\n")
        os.replace(temporary, life / "server.identity.json")


def _leader_handles(leader, found, led, leader_is_ours):
    """Check each PID after acquiring its handle and while the leader still owns the session."""
    handles = {}
    own = {os.getpid(), os.getpgrp(), os.getsid(0), leader}
    for pid in found:
        if pid in own:
            continue
        try:
            handle = os.pidfd_open(pid)
        except OSError:
            continue
        row = process_identity(pid)
        if row and any(row[key] == leader for key in led) and leader_is_ours():
            handles[pid] = handle
        else:
            os.close(handle)
    return handles


def session_handles(leader: int) -> dict[int, int]:
    """Keep handles to workers while their leader is known to be alive."""
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        return {}
    owner = process_identity(leader)
    if not owner or owner["sid"] != leader:
        return {}
    members, _ = _under(leader, leader, leader)
    return _leader_handles(leader, members, ("sid",), lambda: process_identity(leader) == owner)


def _terminate_handles(handles: dict[int, int], grace: float, *, fail_fast=False, deadline=None):
    """Escalate only for survivors identified by their original process handles."""
    import select

    waiting, pending, sent, refused = select.poll(), {}, {}, {}
    for number, seconds in ((signal.SIGTERM, grace), (signal.SIGKILL, _KILL_WAIT_SECONDS)):
        for pid, handle in handles.items():
            if number == signal.SIGKILL and handle not in pending:
                continue
            try:
                signal.pidfd_send_signal(handle, number)
            except ProcessLookupError:
                if pending.pop(handle, None) is not None:
                    waiting.unregister(handle)
                continue
            except OSError as error:
                refused[pid] = type(error).__name__
                if fail_fast:
                    return sent, set(pending.values()), refused
                continue
            sent.setdefault(pid, []).append(number.name)
            if handle not in pending:
                waiting.register(handle, select.POLLIN)
                pending[handle] = pid
        until = time.monotonic() + seconds
        if deadline is not None:
            until = min(until, deadline)
        while pending and time.monotonic() < until:
            for handle, _ in waiting.poll(max(0.0, until - time.monotonic()) * 1000.0):
                waiting.unregister(handle)
                pending.pop(handle, None)
    return sent, set(pending.values()), refused


def end_survivors(leader: int, handles: dict[int, int], grace: float, *, deadline=None) -> dict:
    """After an unexpected leader exit, terminate only workers verified while it was alive."""
    sent, pending, refused = _terminate_handles(handles, grace, deadline=deadline)
    ended = [{"pid": pid, "forced": "SIGKILL" in signals} for pid, signals in sent.items() if pid not in pending]
    found, unreadable = _under(leader, leader, leader)
    unresolved = [{**entry, "of_this_life": True if entry["pid"] in handles else "not proved",
                   "signals_sent": sent.get(entry["pid"], [])}
                  for entry in _named([*pending, *refused, *found])]
    result = {}
    if ended:
        result["survivors_ended"] = ended
    if unresolved:
        result.update(survivors_unresolved=unresolved,
                      survivors_note="A worker could not be signalled, was signalled through its handle and not "
                                     "seen to leave, or could not be verified. No unverified process was signalled.")
    if unreadable:
        result["unreadable"] = unreadable[:3]
    return result


def stop(out: Path, *, grace_seconds: float = 30.0) -> list[dict]:
    """Stop the recorded process group after verifying ownership against PID reuse."""
    boot, own = _boot_id(), {os.getpid(), os.getpgrp(), os.getsid(0)}
    entries = []
    for pid_file in sorted(Path(out).glob("capture/life*/server.pid")):
        entry: dict[str, Any] = {"pid_file": pid_file.relative_to(out).as_posix(), "pid": None,
                                 "result": "nothing_running", "signalled": [], "forced": [], "remaining": [], "why": ""}
        entries.append(entry)
        try:
            pid = int(pid_file.read_text().strip())
        except (OSError, ValueError):
            entry["why"] = "the pid file states no process"
            continue
        if pid <= 1:
            entry["why"] = "the pid file states no process of a life"
            continue
        entry["pid"] = pid
        try:
            recorded = json.loads((pid_file.parent / "server.identity.json").read_text())
        except (OSError, ValueError):
            recorded = None
        valid = (isinstance(recorded, dict) and recorded.get("pid") == pid and isinstance(recorded.get("boot_id"), str)
                 and bool(recorded.get("boot_id"))
                 and all(type(recorded.get(key)) is int for key in ("start_ticks", "pgid", "sid")))
        pgid, sid = (recorded["pgid"], recorded["sid"]) if valid else (pid, pid)
        handles: dict[int, int] = {}
        pending: set[int] = set()

        def left(result: str, why: str) -> None:
            found, unreadable = _under(pid, pgid, sid)
            entry.update(result=result, remaining=_named([*found, *pending]), why=why + (
                f" (process rows that cannot be read: {'; '.join(unreadable[:3])})" if unreadable else ""))

        def leader_is_ours() -> bool:
            row = _row(pid)
            return isinstance(row, dict) and row["start_ticks"] == recorded["start_ticks"]

        try:
            if {pid, pgid, sid} & own:
                # Exclude the cleanup process and its own group and session.
                left("unresolved", "the recorded number is this command's own process, group or session: "
                                   "nothing is signalled")
                continue
            found, unreadable = _under(pid, pgid, sid)
            if not found:
                if unreadable:
                    left("not_verified", "whether anything of this life runs could not be verified")
                continue
            if not valid:
                left("unresolved", "this capture recorded no usable identity of the process it started "
                                   "(server.identity.json): a number alone names no process, so nothing is signalled")
                continue
            if boot is None:
                left("not_verified", "the boot id of this system cannot be read, so the identity of the recorded "
                                     "process cannot be verified: nothing is signalled")
                continue
            if recorded["boot_id"] != boot:
                left("unresolved", "the record is of another boot of this host, or of another host: nothing is "
                                   "signalled")
                continue
            opener = getattr(os, "pidfd_open", None)
            if opener is None or not hasattr(signal, "pidfd_send_signal"):
                left("unresolved", "this system gives no handle of a process: nothing is signalled")
                continue
            try:
                handle = opener(pid)
            except OSError:
                handle = None
            if handle is not None and not leader_is_ours():
                os.close(handle)
                handle = None
            if handle is None:
                row = _row(pid)
                if isinstance(row, str):
                    left("not_verified", f"the process that has the recorded number cannot be read ({row}): "
                                         "nothing is signalled")
                else:
                    left("unresolved", "the process this life started has gone" + (
                        ", and its number is another process's now" if row is not None else "")
                        + ": what is left under its group or session number cannot be proved to be of this "
                          "life and is not signalled")
                continue
            handles[pid] = handle
            # Group ownership is valid only while the verified leader is alive.
            led = [key for key in ("sid", "pgid") if recorded[key] == pid]
            handles.update(_leader_handles(pid, found, led, leader_is_ours))
            sent, pending, refused = _terminate_handles(handles, grace_seconds, fail_fast=True)
            entry.update(signalled=list(sent), forced=[p for p, signals in sent.items() if "SIGKILL" in signals])
            if refused:
                target, cause = next(iter(refused.items()))
                left("unresolved", f"a signal to a verified process was refused (process {target}: {cause}): "
                                   "nothing more was signalled")
                continue
            if pending:
                left("unresolved", "a process that was proved to be of this life was not seen to leave")
                continue
            found, unreadable = _under(pid, pgid, sid)
            if found or unreadable:
                left("unresolved", "the processes that were proved to be of this life have left; what remains under "
                                   "its numbers was not proved to be of it and was not signalled")
            elif entry["signalled"]:
                entry["result"] = "stopped"
            else:
                entry["why"] = "the processes of this life had already left when they were to be signalled"
        except OSError as error:
            left("not_verified", f"{type(error).__name__} while this life was looked at: nothing more was signalled")
        finally:
            for handle in handles.values():
                try:
                    os.close(handle)
                except OSError:
                    pass
    return entries
