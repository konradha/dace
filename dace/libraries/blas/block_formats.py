# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Storage formats and tasklet lookup tables for block-scaled matrix products."""

import math
from functools import cache
from typing import NamedTuple

import ml_dtypes
import numpy as np


class BlockFormat(NamedTuple):
    """Element width, elements per scale, ``ml_dtypes`` names and elements per byte."""

    bits: int
    block_size: int
    element: str
    scale: str
    packing: int


# Resolve dtype names only when expanding a node that needs the corresponding table.
FORMATS: dict[str, BlockFormat] = {
    "mxfp8_e4m3": BlockFormat(8, 32, "float8_e4m3fn", "float8_e8m0fnu", 1),
    "mxfp8_e5m2": BlockFormat(8, 32, "float8_e5m2", "float8_e8m0fnu", 1),
    "mxfp6_e2m3": BlockFormat(6, 32, "float6_e2m3fn", "float8_e8m0fnu", 1),
    "mxfp6_e3m2": BlockFormat(6, 32, "float6_e3m2fn", "float8_e8m0fnu", 1),
    "mxfp4": BlockFormat(4, 32, "float4_e2m1fn", "float8_e8m0fnu", 2),
    "nvfp4": BlockFormat(4, 16, "float4_e2m1fn", "float8_e4m3fn", 2),
}


@cache
def _decode(dtype: str, bits: int, ignore_sign: bool = False) -> np.ndarray:
    """Decode the complete code space, shared by presets with the same encoding.

    :param dtype: Name of the one-byte type in ``ml_dtypes``.
    :param bits: Number of bits in a code.
    :param ignore_sign: Ignore the sign bit for unsigned E4M3 scales.
    :return: Read-only FP32 values indexed by raw code.
    """
    codes = np.arange(1 << bits, dtype=np.uint8)
    if ignore_sign:
        codes &= 0x7F
    # The enumeration includes signaling NaNs in E5M2.
    with np.errstate(invalid="ignore"):
        values = codes.view(getattr(ml_dtypes, dtype)).astype(np.float32)
    values.flags.writeable = False
    return values


def decode_table(preset: str) -> np.ndarray:
    """Return the FP32 values of all unpacked element codes.

    :param preset: Key in :data:`FORMATS`.
    """
    fmt = FORMATS[preset]
    return _decode(fmt.element, fmt.bits)


def scale_table(preset: str) -> np.ndarray:
    """Return the FP32 values of all 256 scale bytes, including both signs of UE4M3.

    :param preset: Key in :data:`FORMATS`.
    """
    scale = FORMATS[preset].scale
    return _decode(scale, 8, ignore_sign=scale == "float8_e4m3fn")


@cache
def widening_table(preset: str) -> np.ndarray:
    """Return the exact E4M3 byte for each unpacked FP4 or FP6 element code.

    :param preset: Key in :data:`FORMATS` with sub-byte elements.
    :raises ValueError: If the element format does not admit exact widening.
    """
    if FORMATS[preset].bits == 8:
        raise ValueError(f"Widening requires FP4 or FP6 elements, got {preset}")
    values = decode_table(preset)
    codes = values.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    # Compare representations, not just values: negative zero must survive widening.
    widened = decode_table("mxfp8_e4m3")[codes]
    if not np.array_equal(widened.view(np.uint32), values.view(np.uint32)):
        raise ValueError(f"Cannot widen {preset} to E4M3 exactly")
    codes.flags.writeable = False
    return codes


def code_expr(preset: str, byte: str, index: str, low_first: bool) -> str:
    """Return a C++ expression for an unsigned element code within a storage byte.

    :param preset: Key in :data:`FORMATS`.
    :param byte: Expression yielding the raw byte containing the element.
    :param index: Logical element index along K, before packing.
    :param low_first: Whether even FP4 indices occupy the low nibble.
    """
    bits = FORMATS[preset].bits
    if bits == 4:
        parity = f"(({index}) & 1)"
        shift = f"4 * {parity}" if low_first else f"4 * (1 - {parity})"
        return f"((({byte}) >> ({shift})) & 0x0f)"
    if bits == 6:
        return f"(({byte}) & 0x3f)"
    return f"static_cast<unsigned char>({byte})"


def _float_literal(value: float) -> str:
    """Return a C++ constant expression preserving FP32 values and signed zero.

    :param value: Decoded element or scale.
    """
    if math.isnan(value):
        return "NAN"
    if math.isinf(value):
        return "-INFINITY" if value < 0 else "INFINITY"
    # Nine significant decimal digits round-trip every finite binary32 value.
    return f"{value:.8e}f"


def cpp_table(name: str, table: np.ndarray) -> str:
    """Emit a local C++ lookup table for a host or device tasklet.

    :param name: C++ array identifier.
    :param table: FP32 decode values or unsigned byte widening codes.
    :return: A ``constexpr`` array declaration, including the semicolon.
    """
    if table.dtype == np.uint8:
        ctype = "unsigned char"
        literals = map(str, table)
    elif table.dtype == np.float32:
        ctype = "float"
        literals = map(_float_literal, table)
    else:
        raise TypeError(f"Expected a float32 or uint8 lookup table, got {table.dtype}")
    return f"constexpr {ctype} {name}[] = {{{', '.join(literals)}}};"
