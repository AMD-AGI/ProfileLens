# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Convert empirical GPU measurements into roofline reference peaks."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from profilelens.dtypes import RooflinePeaks
from profilelens.profile._worker_shim._pl_types import (
    FLOAT_FAMILIES,
    benchmark_columns,
    benchmark_dtype,
    normalize_dtype,
)


@dataclass
class RooflineCeilings:
    hbm_bw: float = 0.0
    l2_bw: float = 0.0
    l1_bw: float = 0.0
    lds_bw: float = 0.0
    valu_peak: float = 0.0
    mfma_peak: float = 0.0
    mfma_source: str | None = None


def _read_roofline_csv(
    csv_path: str | Path, *, device_index: int | None,
) -> dict[str, float]:
    """Share one CSV read across all requested types."""
    path = Path(csv_path)
    try:
        with open(path, newline="") as stream:
            reader = (row for row in csv.reader(stream, strict=True) if row)
            header, values = next(reader, []), next(reader, [])
            if not header or not values or next(reader, None) is not None:
                raise ValueError(f"Invalid roofline CSV {path}: expected one header and one device row")
    except (csv.Error, OSError) as exc:
        raise ValueError(f"Invalid roofline CSV {path}: {exc}") from exc

    names = [name.strip() for name in header[1:]]
    if header[0].strip().lower() not in {"device", "gpu"} or not values[0].strip().isdecimal():
        raise ValueError(f"Invalid roofline CSV {path}: expected a device index in the first column")
    if device_index is not None and int(values[0]) != device_index:
        raise ValueError(f"Invalid roofline CSV {path}: expected measurements of device {device_index}")
    if not names or len(header) != len(values) or len(set(names)) != len(names):
        raise ValueError(f"Invalid roofline CSV {path}: incomplete or duplicate columns")

    data = {}
    for name, text in zip(names, values[1:]):
        # Use the benchmark mean for each ceiling.
        if name.endswith(("Low", "High")):
            continue
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"Invalid roofline CSV {path}: {name}={text!r}") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid roofline CSV {path}: {name} must be finite and nonnegative")
        data[name] = value
    return data


def parse_roofline_csv(
    csv_path: str | Path,
    dtype: str = "BF16",
    *,
    device_index: int | None = None,
) -> RooflineCeilings:
    """Read one device reference in GB/s and GFLOP/s."""
    data = _read_roofline_csv(csv_path, device_index=device_index)
    return _ceilings_of(data, dtype)


def _ceilings_of(data: dict[str, float], dtype: str) -> RooflineCeilings:
    dt = normalize_dtype(dtype)
    valu_key, mfma_key = benchmark_columns(dt)
    # ROCm 10.2 benchmark_gfx9_base.py maps MFMA-MXF8 to full-rate FP8_E4M3 on gfx950.
    if mfma_key == "MFMAF8Flops" and data.get("MFMAMXF8Flops", 0) > 0:
        mfma_key = "MFMAMXF8Flops"
    if dt == "F6F4":
        # The shared F6F4 counter cannot distinguish FP4 from FP6.
        mfma_key = max((mfma_key, "MFMAF4Flops", "MFMAF6Flops"), key=lambda key: data.get(key, 0.0))
    integer = dt.startswith(("INT", "UINT")) or dt == "BOOL"
    mfma = 0.0 if integer else data.get(mfma_key, 0.0)
    return RooflineCeilings(
        hbm_bw=data.get("HBMBw", 0.0),
        l2_bw=data.get("L2Bw", 0.0),
        l1_bw=data.get("L1Bw", 0.0),
        lds_bw=data.get("LDSBw", 0.0),
        valu_peak=0.0 if integer else data.get(valu_key, 0.0),
        mfma_peak=mfma,
        mfma_source=mfma_key if mfma else None,
    )


def _convert_peak(value: float) -> float:
    """ROCprofiler Compute reports GB/s and GFLOP/s."""
    return value / 1000.0


def load_roofline_peaks(
    payload: object,
    *,
    gpu_model: str,
    expected_dtype: str | None = None,
    source: str = "saved roofline reference",
) -> RooflinePeaks:
    """Validate a saved reference without reopening its benchmark files."""
    if not isinstance(payload, dict):
        raise ValueError(f"{source}: invalid roofline reference: expected an object")
    try:
        peak = RooflinePeaks(**payload)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: invalid roofline reference: {exc}") from exc
    if peak.gpu_model != gpu_model:
        raise ValueError(
            f"{source}: roofline gpu_model {peak.gpu_model!r} differs from "
            f"the prepared GPU model {gpu_model!r}"
        )
    if expected_dtype is not None:
        if not isinstance(expected_dtype, str) or not expected_dtype.strip():
            raise ValueError(f"{source}: roofline dtype declaration must be a nonempty string")
        if normalize_dtype(peak.detected_dtype) != normalize_dtype(expected_dtype):
            raise ValueError(
                f"{source}: roofline detected_dtype {peak.detected_dtype!r} "
                f"differs from its declared dtype {expected_dtype!r}"
            )
    return peak


def build_roofline_peaks(
    ceilings: RooflineCeilings,
    gpu_model: str,
    dtype: str,
) -> RooflinePeaks:
    peak_bw = {
        "hbm": _convert_peak(ceilings.hbm_bw),
        "l2": _convert_peak(ceilings.l2_bw),
        "l1": _convert_peak(ceilings.l1_bw),
        "lds": _convert_peak(ceilings.lds_bw),
    }
    peak_compute = {
        "valu": _convert_peak(ceilings.valu_peak),
        "mfma": _convert_peak(ceilings.mfma_peak),
    }
    mfma_tflops = peak_compute["mfma"]
    hbm_tbps = peak_bw["hbm"]
    ridge = mfma_tflops / hbm_tbps if hbm_tbps > 0 else 0.0
    if not math.isfinite(ridge):
        raise ValueError("Roofline ridge point must be finite")

    return RooflinePeaks(
        gpu_model=gpu_model,
        detected_dtype=dtype,
        peak_bw_tbps=peak_bw,
        peak_compute_tflops=peak_compute,
        ridge_point=round(ridge, 2),
        mfma_source=ceilings.mfma_source,
    )


def build_roofline_peaks_multi(
    csv_path: str | Path,
    gpu_model: str,
    dtypes: "list[str] | tuple[str, ...] | set[str]",
    *,
    device_index: int | None = None,
) -> dict[str, RooflinePeaks]:
    data = _read_roofline_csv(csv_path, device_index=device_index)
    return {
        dt: build_roofline_peaks(_ceilings_of(data, dt), gpu_model, dt)
        for dt in dict.fromkeys(dtypes)
    }


def roof_dtypes_for_counters(counters: "list[str] | tuple[str, ...]") -> list[str]:
    """Include both operand references for the shared FP4/FP6 event."""
    families = [dtype for name, dtype in FLOAT_FAMILIES.items() if name in counters]
    if "F6F4" in families:
        families.extend(("FP4", "FP6"))
    return families


def kernel_roofline_peaks(
    dtype: str,
    family_mix: "dict[str, float] | None",
    peaks_by_dtype: "dict[str, RooflinePeaks]",
    reference: "RooflinePeaks | None",
) -> "RooflinePeaks | None":
    """Mixed precision uses the weighted harmonic mean of the measured family peaks."""
    from dataclasses import replace

    from profilelens.profile.dtype_detect import MIXED_DTYPE, UNKNOWN_DTYPE

    def without_compute():
        if reference is None:
            return None
        return replace(reference, detected_dtype=dtype, peak_compute_tflops={}, ridge_point=0.0, mfma_source=None)

    if dtype == MIXED_DTYPE:
        weights = {family: share for family, share in (family_mix or {}).items() if share > 0}
        rates = {
            family: peaks_by_dtype[family].peak_compute_tflops.get("mfma", 0.0)
            for family in weights if family in peaks_by_dtype
        }
        base = reference or next(iter(peaks_by_dtype.values()), None)
        if not weights or base is None or any(rates.get(family, 0.0) <= 0 for family in weights):
            return without_compute()
        mfma = 1.0 / sum(share / rates[family] for family, share in weights.items())
        hbm = base.peak_bw_tbps.get("hbm", 0.0)
        return replace(
            base, detected_dtype=dtype, mfma_source=None,
            peak_compute_tflops={"valu": 0.0, "mfma": mfma},
            ridge_point=round(mfma / hbm, 2) if hbm > 0 else 0.0,
        )
    peaks = peaks_by_dtype.get(dtype) or peaks_by_dtype.get(normalize_dtype(benchmark_dtype(dtype)))
    if dtype != UNKNOWN_DTYPE and peaks is not None:
        return replace(peaks, detected_dtype=dtype)
    return without_compute()
