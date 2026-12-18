# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Apply the counter plan before launching the GPU command."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import sys
from pathlib import Path


def _supervise_parent() -> None:
    """Clean up the capture if the launcher exits unexpectedly."""
    import ctypes

    parent = os.getppid()
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)

    def interrupt(number, _frame):
        for signum in signals:
            signal.signal(signum, signal.SIG_IGN)
        raise SystemExit(128 + number)

    for signum in signals:
        signal.signal(signum, interrupt)
    # The launcher and supervisor run in separate process groups.
    if sys.platform == "linux":
        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0):  # PR_SET_PDEATHSIG
            raise OSError(ctypes.get_errno(), "cannot watch the workload launcher")
        if os.getppid() != parent:
            interrupt(signal.SIGTERM, None)


def instrument(path: Path, argv: list[str], *, digest: str) -> dict:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("the counter plan changed after preparation")
    plan = json.loads(data)
    out = Path(plan["out"]).resolve()
    if path.resolve().parent != out or plan["kind"] not in ("served", "command") or not argv:
        raise ValueError("invalid caller capture plan or empty GPU command")
    if not re.fullmatch("[0-9a-f]{64}", plan["request_sha256"]):
        raise ValueError("missing request identity for the counter plan")
    timeout = float(plan["timeout"])
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("the workload timeout must be a positive number")
    if plan.get("home"):
        os.environ["PROFILELENS_HOME"] = plan["home"]

    from profilelens.profile.capture import checked_roi
    from profilelens.serving.adapters import Launch
    from profilelens.serving.capture import capture_roi

    launch = Launch(
        path=path, sha256=digest, caller_request_sha256=plan["request_sha256"],
        framework=plan["framework"], argv=tuple(argv), cwd=os.getcwd(),
        workload_kind=plan["kind"], workload_run_id=plan["run_id"],
    )
    return capture_roi(
        launch=launch, out=out, roi=checked_roi(plan["roi"]), targets=plan["targets"], dtype_hints=plan["dtype_hints"],
        tmpdir=Path(os.environ["TMPDIR"]) if os.environ.get("TMPDIR") else None,
        expected_ranks=plan["expected_ranks"], run_roofline=plan.get("run_roofline", True),
        timeout=timeout,
    )


if __name__ == "__main__":
    # Source checkouts run this file directly.
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    _supervise_parent()
    try:
        result = instrument(Path(sys.argv[2]), sys.argv[3:], digest=sys.argv[1])
    except Exception as error:
        sys.exit(f"Counter instrumentation failed: {error}")
    sys.exit(1 if result["lives"][0].get("error") else 0)
