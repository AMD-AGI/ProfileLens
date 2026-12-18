# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Plot the measured kernels against empirical roofline ceilings."""

from __future__ import annotations

import io
import math

from profilelens.dtypes import RooflinePeaks

KEYS = (("#0e6971", "o"), ("#994416", "s"), ("#555580", "D"), ("#7a5c00", "^"), ("#8a2f5b", "v"), ("#2f6f3e", "P"),
        ("#3d5a99", "X"), ("#6b4a2b", "*"))


def reference_peaks(peaks: RooflinePeaks | None, by_type: dict[str, RooflinePeaks]):
    hbm = peaks.peak_bw_tbps.get("hbm") if peaks else None
    ceilings = [{"dtype": dtype, "mfma_tflops": peak.peak_compute_tflops["mfma"]}
                for dtype, peak in (by_type or {}).items()
                if dtype != "UNKNOWN" and peak.peak_compute_tflops.get("mfma", 0) > 0]
    if not ceilings and peaks and peaks.peak_compute_tflops.get("mfma", 0) > 0:
        ceilings.append({"dtype": peaks.detected_dtype, "mfma_tflops": peaks.peak_compute_tflops["mfma"]})
    return hbm, ceilings


def _ticks(low: float, high: float) -> list[float]:
    return [mantissa * 10.0 ** power for power in range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1)
            for mantissa in (1, 2, 5) if low <= mantissa * 10.0 ** power <= high]


def roofline_png(points: list[dict], hbm_tbps: float, ceilings: list[dict], compute_type: str | None) -> bytes:
    """Plot the HBM slope and measured matrix ceilings using the original kernel numbers."""
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    ridges = [ceiling["mfma_tflops"] / hbm_tbps for ceiling in ceilings]
    across = [point["flop_per_byte"] for point in points] + ridges
    left, right = min(across) / 3.4, max(across) * 2.4
    top = max([ceiling["mfma_tflops"] for ceiling in ceilings] + [point["mfma_tflops"] for point in points]) * 1.47
    bottom = min([point["mfma_tflops"] for point in points] + [left * hbm_tbps * 2.15]) / 2.15
    with matplotlib.rc_context({
            "font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
            "axes.labelcolor": "#263544", "axes.edgecolor": "#74808d", "xtick.color": "#43525d",
            "ytick.color": "#43525d"}):
        figure = Figure(figsize=(7.25, 3.46), layout="constrained")
        axes = figure.subplots()
        axes.set_xscale("log")
        axes.set_yscale("log")
        axes.set_xlim(left, right)
        axes.set_ylim(bottom, top)
        axes.grid(True, which="major", linestyle=":", linewidth=0.65, color="#bcc7ce")
        axes.set_axisbelow(True)
        slope_to = max(ridges) if ridges else right
        axes.plot([left, slope_to], [left * hbm_tbps, slope_to * hbm_tbps], linewidth=2.1, color="#62798b")
        at = left * (slope_to / left) ** 0.62
        axes.text(at, at * hbm_tbps * 1.12, "HBM reference", fontsize=9, ha="right", color="#62798b")
        for ceiling, ridge in zip(ceilings, ridges):
            axes.plot([ridge, right], [ceiling["mfma_tflops"]] * 2, linewidth=2.1, color="#263c52")
            axes.text(right / 1.14, ceiling["mfma_tflops"] * 1.07, f"{ceiling['dtype']} reference", fontsize=9,
                      ha="right", color="#263c52")
        labels = []
        for point in points:
            colour, marker = KEYS[(point["order"] - 1) % len(KEYS)]
            axes.scatter([point["flop_per_byte"]], [point["mfma_tflops"]], s=54, marker=marker, color=colour,
                         edgecolors="white", linewidths=0.9, zorder=3)
            xy = point["flop_per_byte"], point["mfma_tflops"]
            x, y = axes.transData.transform(xy)
            # Offset overlapping labels without renumbering kernels.
            for dx, dy in ((8, 0), (-8, 0), (8, 12), (-8, 12), (8, -12), (-8, -12), (8, 24)):
                cx, cy = x + (dx + math.copysign(8, dx)) * figure.dpi / 72, y + dy * figure.dpi / 72
                if not any(abs(cx - px) < 26 and abs(cy - py) < 15 for px, py in labels):
                    break
            labels.append((cx, cy))
            axes.annotate(f"#{point['order']}", xy, xytext=(dx, dy), textcoords="offset points",
                          ha="left" if dx > 0 else "right", va="center", color=colour, fontweight="bold")
        label = FuncFormatter(lambda value, _position: f"{value:,.0f}" if value >= 1 else f"{value:g}")
        for axis, low, high in ((axes.xaxis, left, right), (axes.yaxis, bottom, top)):
            axis.set_major_locator(FixedLocator(_ticks(low, high)))
            axis.set_major_formatter(label)
            axis.set_minor_formatter(NullFormatter())
        axes.set_xlabel("Arithmetic intensity (MFMA FLOP / HBM byte)")
        axes.set_ylabel(f"{compute_type + ' ' if compute_type else ''}MFMA throughput (TFLOP/s)")
        image = io.BytesIO()
        figure.savefig(image, format="png", dpi=160, facecolor="white")
    return image.getvalue()
