# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Common data type utils"""

from __future__ import annotations

from typing import NamedTuple


class _Type(NamedTuple):
    name: str
    aliases: tuple[str, ...] = ()
    suffix: str = ""  # SDK matrix counter suffix
    family: str = ""  # Shared arithmetic family
    reference: str = ""  # rocprof-compute operand name
    concrete: str = ""
    floating: bool = False
    tokens: tuple[str, ...] = ()  # Symbol-only aliases


# A storage type alone does not establish the arithmetic family.
_TYPES = (
    _Type("BF16", ("bfloat16",), "BF16", floating=True, tokens=("bbs",)),
    _Type("FP16", ("float16", "half", "f16"), "F16", floating=True, tokens=("hhs",)),
    _Type("FP8", ("float8", "f8"), "F8", floating=True, tokens=("e4m3", "e5m2")),
    *(_Type("FP8", ("float8_" + fmt,), concrete="fp8_" + fmt, floating=True, tokens=(fmt,))
      for fmt in ("e4m3fn", "e4m3fnuz", "e5m2", "e5m2fnuz")),
    _Type("F6F4", suffix="F6F4"),
    _Type("FP32", ("float32", "float", "f32"), "F32", floating=True, tokens=("sss",)),
    _Type("FP64", ("float64", "double", "f64"), "F64", floating=True),
    # AITER gemm_op_a4w4.py uses packed FP4 inputs and can produce BF16 output.
    _Type("FP4", ("f4",), family="F6F4", reference="F4", floating=True, tokens=("f4gemm",)),
    _Type("MXFP4", family="F6F4", reference="F4", floating=True),
    _Type("NVFP4", family="F6F4", reference="F4", floating=True),
    _Type("FP6", ("f6",), family="F6F4", reference="F6", floating=True),
    _Type("MXFP6", family="F6F4", reference="F6", floating=True),
    _Type("MXFP8", family="FP8", reference="FP8", floating=True),
    _Type("NF4", family="FP8"),  # Explicit hint only
    _Type("INT4", family="INT8", reference="INT8", concrete="i4"),
    _Type("INT8", ("signed char", "char"), "I8", concrete="i8"),
    _Type("INT16", ("short",), concrete="i16"),
    _Type("INT32", ("int",), concrete="i32"),
    _Type("INT64", ("long int", "long"), concrete="i64"),
    _Type("UINT8", ("unsigned char", "byte"), concrete="u8"),
    _Type("BOOL"),
)

_ALIASES: dict[str, _Type] = {}
for _spec in _TYPES:
    for _alias in (_spec.name.lower(), _spec.concrete, *_spec.aliases):
        if _alias:
            _ALIASES.setdefault(_alias, _spec)  # Prefer the generic FP8 alias.
_MFMA_PREFIX = "SQ_INSTS_VALU_MFMA_MOPS_"
_COUNTERS = {spec.name: _MFMA_PREFIX + spec.suffix for spec in _TYPES if spec.suffix}
FLOAT_FAMILIES = {_COUNTERS[t.name]: t.name for t in _TYPES if t.suffix and not t.suffix.startswith("I")}

SYMBOL_TYPES = {
    token: spec.name for spec in _TYPES if spec.suffix or spec.family or spec.floating
    for token in (spec.name.lower(), spec.concrete, *spec.aliases, *spec.tokens)
    if token and token not in ("float", "double", "char", "signed char")
}


def _lookup(text: str) -> _Type | None:
    key = text.lower()
    for prefix in ("torch.", "c10::"):
        if key.startswith(prefix):
            return _ALIASES.get(key[len(prefix):])
    return _ALIASES.get(key)


def trace_dtype(value: object) -> str:
    """Preserve unrecognized dtype spellings."""
    text = value.strip() if isinstance(value, str) else ""
    spec = _lookup(text)
    return (spec.concrete or spec.name.lower()) if spec else text


def display_dtype(value: object) -> str:
    concrete = trace_dtype(value)
    spec = _lookup(concrete)
    if not spec:
        return concrete or "N/A"
    if concrete.startswith("fp8_"):
        return "FP8 " + concrete[4:]
    return spec.name


def is_tensor_dtype(value: object) -> bool:
    return isinstance(value, str) and _lookup(value.strip()) is not None


def normalize_dtype(pytorch_dtype: str) -> str:
    text = pytorch_dtype.strip()
    spec = _lookup(text)
    return spec.name if spec else text.upper()


def normalize_compute_dtype(dtype: str | None) -> str | None:
    spec = _lookup(dtype.strip()) if isinstance(dtype, str) else None
    return spec.name if spec and spec.floating else None


def counter_dtype(dtype: str) -> str:
    spec = _lookup(dtype.strip())
    return (spec.family or spec.name) if spec else dtype.upper()


def mfma_counter_for_dtype(dtype: str) -> str | None:
    return _COUNTERS.get(counter_dtype(dtype))


def mfma_suffix(name: str) -> str:
    return name.removeprefix(_MFMA_PREFIX) if name.startswith(_MFMA_PREFIX) else ""


def benchmark_dtype(dtype: str) -> str:
    spec = _lookup(dtype.strip())
    return (spec.reference or spec.name) if spec else dtype


def benchmark_columns(dtype: str) -> tuple[str, str]:
    name = benchmark_dtype(dtype)
    counter = _COUNTERS.get(name)
    code = mfma_suffix(counter) if counter else name
    unit = "Ops" if name.startswith("I") else "Flops"
    return (code if unit == "Ops" else name) + unit, "MFMA" + code + unit
