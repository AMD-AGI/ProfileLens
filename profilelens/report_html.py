# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Render fixed-window kernel reports as Markdown and standalone HTML."""

from __future__ import annotations

import base64
import json
import re
from collections import defaultdict
from html import escape
from itertools import groupby

from profilelens.profile import markdown_report as report

REPORT_NAME = "report.html"
MARKDOWN_NAME = "REPORT.md"
IMAGE_NAME = report.IMAGE_NAME


def _shape(operands, *, compact=False):
    """Only the summary collapses consecutive identical operands."""
    parts = [json.dumps(dims, separators=(",", ":")) for dims in operands or ()]
    if not compact or len(parts) <= 2:
        return " × ".join(parts)
    groups = ((dim, len(list(run))) for dim, run in groupby(parts))
    return ", ".join(f"{dim} ×{count}" if count > 1 else dim for dim, count in groups)


def _row(kernel, total_us, rank_scope, absent):
    original = kernel["original"]
    calls = original["dispatches"]

    def timing(row):
        duration, count = row["gpu_us"], row["dispatches"]
        share = 100 * duration / total_us if total_us else None
        return share, duration / count if count else None, duration / 1000, count

    variants, times = [], defaultdict(float)
    typed = 0
    for variant, types in zip(kernel["variants"], kernel["types_shown"]):
        shapes = variant["shape"]
        if shapes:
            summary = _shape(shapes, compact=True)
            times[summary] += variant["gpu_us"]
            typed += variant["dispatches"]
        kinds = ", ".join("—" if kind == report.NA else kind for kind in types) if types else ""
        variants.append((_shape(shapes), kinds, *timing(variant)))
    if len(variants) > 1:
        variants.append(("All shapes", "", *timing(original)))
    shapes = sorted(times, key=lambda name: (-times[name], name))
    label = " · ".join(shapes[:3])
    if len(shapes) > 3:
        label += f" · +{len(shapes) - 3} more"
    if shapes and typed < calls:
        label += f" · {typed:,}/{calls:,} calls"
    captured = kernel.get("captured_inputs")
    replay = kernel["replay"] or {}
    measured = replay.get("measured") or {}
    scope = []
    if measured:
        counted, seen = measured["dispatches"], measured["dispatches_in_roi"]
        if counted < seen:
            scope.append(f"{counted:,} of {seen:,} counted")
        elif counted != calls:
            scope.append(f"{counted:,} counter dispatches")
        if rank_scope:
            scope.append(rank_scope)
    elif kernel["no_dispatch"] and absent:
        scope.append(absent)
    return report.KernelRow(
        kernel["kernel"], label, timing(original)[0], calls, replay.get("derived") or {},
        tuple(measured.get("counters", ())), tuple(kernel["operators"]), variants,
        captured=captured,
        coverage=", ".join(scope),
    )


def _peaks(peaks, scope):
    hbm = peaks["hbm_tbps"]
    ceilings = [item for item in peaks["mfma"] if item["mfma_tflops"]]
    labels = [scope] if scope else []
    for item in ceilings:
        labels.append(f"{item['dtype']} MFMA {item['mfma_tflops']:,.2f} TFLOP/s")
    if hbm:
        labels.append(f"HBM {hbm:.5f} TB/s")
        labels.extend(f"{item['dtype']} ridge {item['mfma_tflops'] / hbm:,.2f} FLOP/byte" for item in ceilings)
    return " · ".join(labels), ceilings


def render_markdown(document: dict, *, title: str = report.DEFAULT_TITLE) -> tuple[str, bytes | None, str | None]:
    header, replay, trace = document["header"], document["replay"], document["trace"]
    framework, model, gpu = header["framework"], header["model"], header["gpu"] or {}
    counters = header["counters"]
    settings = [
        ("Framework", " ".join(str(n) for n in (framework["name"], framework["version"]) if n is not None)),
        ("Model", " · ".join(n for n in (model["name"], model["precision"]) if n)),
        ("GPU", " · ".join(str(gpu[key]) for key in ("model", "arch") if gpu.get(key))),
        ("TP", header["tp"]), ("Workload", header["workload"]), ("Top-K", header["top_k"]),
    ]
    if counters:
        settings.append((f"Captured counters ({len(counters)})", counters))
    reporting, expected = len(replay["reporting_ranks"]), replay["expected_ranks"] or 0
    scope = f"{reporting} of {expected} ranks" if reporting < expected else ""
    kernels = document["kernels"]
    has_replay = any(kernel["replay"] for kernel in kernels)
    absent = "N/A (dispatch)" if has_replay else ""
    status = "" if has_replay else "Trace only"
    if trace.get("warning"):
        status = "Incomplete trace"
    rows = [_row(kernel, trace["gpu_us"], scope, absent) for kernel in kernels]
    summary = (f"{trace['dispatches']:,} GPU dispatches · {trace['kernel_names']:,} device symbols · "
               f"{trace['gpu_us'] / 1000:,.3f} ms summed GPU time")
    if trace["top_share_pct"] is not None:
        summary += f" · top {len(rows)} {trace['top_share_pct']:.2f}%"
    peaks, ceilings = _peaks(document["peaks"], scope)
    return report.render_markdown(
        rows, title=title, settings=settings, summary=summary, status=status, peaks=peaks,
        hbm=document["peaks"]["hbm_tbps"], ceilings=ceilings,
    )


_STYLE = """
*{box-sizing:border-box}body{margin:0;color:#162a3b;font:14px/1.5 system-ui,sans-serif}
main{max-width:1340px;margin:auto;padding:24px 4vw 48px;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
h1,h2,h3,h4{line-height:1.2;margin:1.4em 0 .6em;break-after:avoid}h1{margin-top:0;font-size:26px}
h2{font-size:20px}h3{font-size:18px;border-top:2px solid #16746d;padding-top:14px}h4{font-size:15px}
a,h3{color:#066961}a{font-weight:700;text-underline-offset:3px}p,ul{margin:6px 0 12px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;vertical-align:top;padding:6px 9px}
th{color:white;background:#1c3a51;overflow-wrap:normal}tr:nth-child(even){background:#f0f6f7}td{border-bottom:1px solid #d7e2e7}
code{font:12px/1.5 ui-monospace,monospace;white-space:pre-wrap}h1+table td:first-child{width:17%;font-weight:600}
h1+table code{background:#e3eef0;padding:1px 4px}
.ranked td{overflow-wrap:normal}.ranked th{min-width:70px}
.ranked td{white-space:nowrap}.ranked code{display:block;overflow-wrap:anywhere;white-space:pre-wrap}
.ranked td:nth-child(2) code{max-height:10.5em;overflow-y:auto;scrollbar-width:thin}
.ranked th:first-child{min-width:32px;width:4%}.ranked th:nth-child(2){width:30%;min-width:218px}.ranked th:nth-child(3){width:18%;min-width:155px}
img{display:block;width:100%;height:auto}ul{padding-left:1.3em}h4+ul{list-style:none;padding-left:0}
h4+ul li{break-inside:avoid;padding:2px 0}
@media(min-width:900px){h4+ul{columns:2;column-gap:32px}
main{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);column-gap:20px}
main>*{grid-column:1/-1}p:has(>img){grid-column:1}p:has(>img)+table{grid-column:2;align-self:center}}
@media(max-width:1199px){table.ranked{display:block;overflow-x:auto}}
@media(max-width:760px){table{display:block;overflow-x:auto}th{min-width:80px}}
@media print{main{padding:0;display:block}table,table.ranked{display:table;font-size:10px}.ranked td:nth-child(2) code{max-height:none;overflow:visible}code{font-size:9px}img{max-width:680px}}
"""


def to_html(markdown: str, *, title: str = report.DEFAULT_TITLE, image: bytes | None = None) -> str:
    """Allow only internal links and the embedded roofline image."""
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": False}).enable("table").disable("autolink")
    tokens = md.parse(markdown)
    for i, token in enumerate(tokens):
        if token.type == "heading_open" and token.tag == "h3":
            match = re.fullmatch(r"Kernel (\d+)", tokens[i + 1].content)
            if match:
                token.attrSet("id", "kernel-" + match[1])
        if token.type == "table_open" and tokens[i + 4].content == "#":
            token.attrSet("class", "ranked")
        for child in token.children or ():
            if child.type == "image":
                if image and child.attrGet("src") == IMAGE_NAME:
                    child.attrSet("src", "data:image/png;base64," + base64.b64encode(image).decode("ascii"))
                else:
                    child.type = "text"
            elif child.type == "link_open" and not re.fullmatch(r"#kernel-\d+", child.attrGet("href") or ""):
                child.attrs.pop("href", None)
    body = md.renderer.render(tokens, md.options, {})
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>{escape(title)}</title>'
            f'<style>{_STYLE}</style></head><body><main>{body}</main></body></html>')
