# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Bottleneck classification, headroom analysis, and optimization priority."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HeadroomInfo:
    pct_of_peak: float
    headroom: float
    e2e_pct: float
    priority_score: float


def compute_headroom(
    mfma_util: float,
    bw_util: float,
    bottleneck: str,
    e2e_pct: float,
) -> HeadroomInfo:
    """Weight modeled headroom by the original GPU time share."""
    # Values above the reference invalidate headroom. Exactly 100% means zero headroom.
    if (bottleneck in ("UNKNOWN", "COLLECTIVE") or min(mfma_util, bw_util) < 0
            or max(mfma_util, bw_util) > 100):
        return HeadroomInfo(
            pct_of_peak=-1.0,
            headroom=-1.0,
            e2e_pct=e2e_pct,
            priority_score=-1.0,
        )

    if bottleneck == "COMPUTE":
        pct_peak = mfma_util
    elif bottleneck == "MEMORY":
        pct_peak = bw_util
    else:
        pct_peak = max(mfma_util, bw_util)

    headroom = 1.0 - (pct_peak / 100.0)
    e2e_weight = e2e_pct / 100.0 if e2e_pct > 0 else 0.0
    priority = headroom * e2e_weight

    return HeadroomInfo(
        pct_of_peak=pct_peak,
        headroom=headroom,
        e2e_pct=e2e_pct,
        priority_score=priority,
    )


def classify_bottleneck(mfma_util: float, bw_util: float) -> str:
    """Use ProfileLens's 30% utilization and 1.5x dominance heuristics for labels."""
    if mfma_util < 0 or bw_util < 0:
        return "UNKNOWN"
    if bw_util > 1.5 * mfma_util and bw_util > 30:
        return "MEMORY"
    if mfma_util > 1.5 * bw_util and mfma_util > 30:
        return "COMPUTE"
    if mfma_util < 30 and bw_util < 30:
        return "LATENCY"
    return "BALANCED"
