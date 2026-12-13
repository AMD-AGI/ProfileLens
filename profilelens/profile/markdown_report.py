# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Markdown report generation"""

from __future__ import annotations

import html
import json
import math
import re
from dataclasses import dataclass

from profilelens.profile import roofline_plot
from profilelens.profile.counter_sets import captured_diagnostics

DEFAULT_TITLE = "ProfileLens Kernel Report"
IMAGE_NAME = "roofline.png"
NA = "N/A"


@dataclass
class KernelRow:
    """One ranked symbol and its measured variants."""

    symbol: str
    shape: str
    share: float | None
    calls: int | None
    values: dict
    counters: tuple[str, ...]
    operators: tuple[str, ...]
    # Trace fields in order are shape, types, GPU share, mean us, total ms and dispatch count.
    trace: list[tuple]
    captured: list[dict] | None = None
    coverage: str = ""
    shared_timing: bool = False


def _text(value: object) -> str:
    line = " ".join(str(value).splitlines())
    return re.sub(r"([\\*_~\[\]|`])", r"\\\1", html.escape(line, quote=False))


def _code(value: object, *, table: bool = True) -> str:
    """Keep embedded backticks and table separators literal."""
    text = " ".join(str(value).splitlines())
    if not text:
        return NA
    fence = "`" * (1 + max((len(t) for t in re.findall("`+", text)), default=0))
    pad = " " if text.startswith(("`", " ")) or text.endswith(("`", " ")) else ""
    return fence + pad + (text.replace("|", r"\|") if table else text) + pad + fence


def _valid(value):
    return value is not None and value >= 0 and math.isfinite(value)


def _number(value, digits=1):
    if not _valid(value):
        return "—"
    if 0 < value < 0.5 * 10 ** -digits:
        return f"<{0.5 * 10 ** -digits:.{digits + 1}f}"
    return f"{value:,.{digits}f}"


def percent(value, digits=1, *, suffix=True):
    """Keep a small positive percentage distinct from zero."""
    if not _valid(value):
        return "—"
    number = "0" if value == 0 else "<0.05" if value < 0.05 else _number(value, digits)
    return number + ("%" if suffix else "")


def _scaled(value, units, base):
    for scale, unit in units:
        if value >= scale:
            return f"{value / scale:,.3f} {unit}"
    return f"{value:,.0f} {base}" if value == 0 or value >= 1 else f"{value:.3g} {base}"


def _work(value):
    return _scaled(value, ((1e12, "TFLOP"), (1e9, "GFLOP"), (1e6, "MFLOP"), (1e3, "KFLOP")), "FLOP")


def _traffic(value):
    return _scaled(value, ((1e9, "GB"), (1e6, "MB"), (1e3, "KB")), "bytes")


def graph_rows(captured):
    """Graph dtype counts do not identify individual operand positions."""
    for item in captured or ():
        dims = " × ".join(json.dumps(dim, separators=(",", ":")) for dim in item["shapes"])
        kinds = ", ".join(f"{dt} × {n}" for dt, n in sorted(item["dtypes"].items()))
        yield item["operator"], dims, kinds, item["count"]


def counter_fields(value: dict, counters) -> list[tuple[str, str]]:
    """Omit unavailable signals and retain measured zeros."""
    if not value:
        return []
    fields = []
    captured = captured_diagnostics(counters)
    work, traffic = value["work_flop_per_call"], value["traffic_bytes_per_call"]
    families = value["work_flop_per_call_by_family"]
    breakdown = value["traffic_bytes_per_call_by_kind"]
    if value.get("unmeasured_dtypes"):
        fields.append(("Unmeasured matrix types", ", ".join(value["unmeasured_dtypes"])))
    if _valid(work):
        fields.append(("Measured matrix work", _work(work) + "/call"))
    if families:
        fields.append(("Matrix work by family", " · ".join(f"{k} {_work(v)}" for k, v in families.items())))
        if work:
            fields.append(("Measured matrix mix", " · ".join(
                f"{k} {percent(100 * v / work, 4)}" for k, v in families.items())))
    if _valid(traffic):
        estimate = " (estimated)" if "estimated" in (value.get("hbm_bytes_source") or "") else ""
        fields.append(("DRAM request traffic", _traffic(traffic) + "/call" + estimate))
    if breakdown:
        fields.append(("DRAM request breakdown", " · ".join(f"{k} {_traffic(v)}" for k, v in breakdown.items())))
    intensity, throughput = value["flop_per_byte"], value["mfma_tflops"]
    original = value.get("rate_timing_source") == "original_trace"
    if _valid(intensity):
        fields.append(("Arithmetic intensity", f"{_number(intensity, 2)} FLOP/byte (HBM)"))
    if _valid(throughput):
        fields.append(("MFMA throughput (trace time)" if original else "Measured MFMA throughput",
                       f"{_number(throughput, 2)} TFLOP/s"))
    compute, memory = value["compute_util_pct"], value["bw_util_pct"]
    rate = value["dram_tbps"]
    if _valid(rate):
        bandwidth = f"{_number(rate, 2)} TB/s"
        if _valid(memory) and value.get("hbm_roof_tbps"):
            bandwidth += f" ({percent(memory)} of {value['hbm_roof_tbps']:.2f} TB/s)"
        fields.append(("DRAM rate (trace time)" if original else "DRAM request rate", bandwidth))
    if _valid(memory):
        fields.append(("Memory roof utilization", percent(memory)))
    if _valid(compute):
        text = percent(compute)
        if roof := value.get("mfma_roof_tflops"):
            text += f" of {roof:,.2f} TFLOP/s ({value['compute_dtype']})"
        fields.append(("Compute roof utilization", text))
    for label, key in (("Wave-slot occupancy", "occupancy_pct"), ("VALU busy", "valu_busy_pct"),
                       ("Active VALU lanes", "valu_lanes_pct"), ("Issue wait", "issue_wait_pct"),
                       ("LDS wait", "lds_wait_pct"), ("VMEM wait", "vmem_wait_pct"),
                       ("L1 hit rate", "l1_hit_rate_pct"), ("L2 hit rate", "l2_hit_rate_pct"),
                       ("Optimization headroom", "headroom_pct")):
        metric = value.get(key)
        if _valid(metric):
            source = value.get(key.removesuffix("_pct") + "_source") or ""
            fields.append((label, percent(metric) + (" (estimated)" if source.endswith("estimated") else "")))
        elif key.removesuffix("_pct") in captured:
            fields.append((label, "N/A (ratio)"))
    return fields


def _category(row):
    name = row.values.get("category")
    if not name:
        return "—"
    if name == "UNKNOWN":
        return "Unclassified"
    return name.title()


def _table(lines, headers, records, *, left=1):
    """Drop metric columns with no usable values."""
    columns = [i for i in range(len(headers)) if i < left or any(row[i] != "—" for row in records)]
    if not records or len(columns) == 1:
        return
    for row in (headers, ["---" if i < left else "---:" for i in range(len(headers))], *records):
        lines.append("| " + " | ".join(row[i] for i in columns) + " |")
    lines.append("")


def _shape_summary(row):
    if not row.captured:
        return row.shape or "—"
    if row.shape or len(row.captured) != 1:
        graph = f"{len(row.captured)} graph " + ("shape" if len(row.captured) == 1 else "shapes")
    else:
        graph = "Graph · " + next(graph_rows(row.captured))[1]
    return " · ".join(filter(None, (row.shape, graph)))


def _chart(rows, hbm, ceilings):
    points = []
    kinds = set()
    for order, row in enumerate(rows, 1):
        v = row.values
        if v.get("roofline_point"):
            points.append({"order": order, "flop_per_byte": v["flop_per_byte"], "mfma_tflops": v["mfma_tflops"]})
            kinds.add(v["compute_dtype"])
    if not points or not hbm:
        return None, None
    label = ceilings[0]["dtype"] if len(ceilings) == 1 and kinds == {ceilings[0]["dtype"]} else None
    try:
        return roofline_plot.roofline_png(points, hbm, ceilings, label), None
    except Exception as error:
        # The table remains usable without the optional plot.
        return None, f"{type(error).__name__}: {error}"


def render_markdown(
    rows: list[KernelRow], *, title: str, settings: list[tuple[str, object]], peaks: str,
    hbm: float | None, ceilings: list[dict], summary: str = "", status: str = "", chart: bool = True,
) -> tuple[str, bytes | None, str | None]:
    """Keep kernel numbers stable when the chart omits rows."""
    lines = [f"# {_text(title)}", "", "| Setting | Value |", "|---|---|"]
    for label, value in settings:
        if value is None or (isinstance(value, (str, list, tuple)) and not value):
            continue
        text = " ".join(map(_code, value)) if isinstance(value, (list, tuple)) else _text(value)
        lines.append(f"| {_text(label)} | {text} |")
    lines.extend(["", f"## Top {len(rows)} kernels", ""])
    if summary:
        lines.extend([f"**Trace summary** · {_text(summary)}", ""])
    if status:
        lines.extend([_text(status), ""])

    ranked, rates = [], []
    for number, row in enumerate(rows, 1):
        v = row.values
        priority = "N/A (shared)" if row.shared_timing else percent(v.get("priority_pct"), 2, suffix=False)
        ranked.append([str(number), _code(row.symbol), _code(_shape_summary(row)),
                       percent(row.share, 2, suffix=False), _number(row.calls, 0), _category(row),
                       percent(v.get("compute_util_pct"), suffix=False), percent(v.get("bw_util_pct"), suffix=False),
                       percent(v.get("headroom_pct"), suffix=False), priority])
        key = f"[#{number}](#kernel-{number})"
        if row.coverage:
            key += " · " + _text(row.coverage)
        rates.append([key, _number(v.get("flop_per_byte"), 2), _number(v.get("mfma_tflops"), 2),
                      _number(v.get("dram_tbps"), 3)])
    _table(lines, ["#", "Kernel", "Shape / variant", "GPU time %", "Calls", "Category",
                   "Compute util. %", "BW util. %", "Headroom %", "Priority %"], ranked, left=3)

    image, error = _chart(rows, hbm, ceilings) if chart else (None, None)
    if any(item != "—" for row in rates for item in row[1:]):
        lines.extend(["## Empirical per-kernel roofline" if peaks else "## Kernel rates", ""])
        if peaks:
            lines.extend([f"**Measured reference peaks** · {_text(peaks)}", ""])
        if image:
            lines.extend([f"![Empirical per-kernel roofline]({IMAGE_NAME})", ""])
        _table(lines, ["Kernel key", "FLOP/byte", "MFMA TFLOP/s", "DRAM TB/s"], rates)

    lines.extend(["## Per-kernel detail", ""])
    for number, row in enumerate(rows, 1):
        lines.extend([f"### Kernel {number}", ""])
        if row.trace or row.operators:
            lines.extend(["#### Trace analysis", ""])
        if row.operators:
            lines.extend(["**CPU op** · " + ", ".join(_code(op, table=False) for op in row.operators), ""])
        if row.trace:
            remainder = "All calls" if len(row.trace) == 1 else "Other calls"
            timed = [[_code(shape) if shape else remainder, _text(kinds) if kinds else "—",
                      percent(share, 2, suffix=False), _number(avg, 3), _number(total, 3), _number(count, 0)]
                     for shape, kinds, share, avg, total, count in row.trace]
            _table(lines, ["Shape / variant", "Input data types", "GPU time %", "Avg µs", "Total ms", "Dispatches"],
                   timed, left=2)
        if row.captured:
            lines.extend(["#### Captured graph inputs", ""])
            captured = [[_code(op), _code(dims), _text(kinds) or "—", _number(count, 0)]
                        for op, dims, kinds, count in graph_rows(row.captured)]
            _table(lines, ["Operator", "Input dimensions", "Dtype counts", "Node executions"], captured, left=3)
        fields = counter_fields(row.values, row.counters)
        if fields or row.coverage:
            lines.extend(["#### Perf counter analysis", ""])
            if row.coverage:
                lines.append(f"- **Coverage:** {_text(row.coverage)}")
            for name, value in fields:
                lines.append(f"- **{name}:** {_text(value)}")
            lines.append("")
    return "\n".join(lines), image, error
