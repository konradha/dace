# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Independent NumPy oracles for block-scaled matrix multiplication."""

from collections.abc import Iterator

import ml_dtypes
import numpy as np

_ELEMENTS = {
    "mxfp8_e4m3": ml_dtypes.float8_e4m3fn,
    "mxfp8_e5m2": ml_dtypes.float8_e5m2,
    "mxfp6_e2m3": ml_dtypes.float6_e2m3fn,
    "mxfp6_e3m2": ml_dtypes.float6_e3m2fn,
    "mxfp4": ml_dtypes.float4_e2m1fn,
    "nvfp4": ml_dtypes.float4_e2m1fn,
}
PRESETS: tuple[str, ...] = tuple(_ELEMENTS)


def _rows(count: int, width: int) -> Iterator[slice]:
    """Yield whole-row slices with about a million elements per working array."""
    step = max(1, (1 << 20) // width)
    for first in range(0, count, step):
        yield slice(first, min(first + step, count))


def quantize(x: np.ndarray, preset: str, low_first: bool = True) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """Quantize a finite FP32 matrix using saturating round-to-nearest, ties-to-even.

    :param x: Rows of complete blocks along K, for either A or B.
    :param preset: One of :data:`PRESETS`.
    :param low_first: Store the even FP4 element in the low nibble.
    :return: Element bytes, scale bytes and the FP32 tensor multiplier. Multiply
        the two operands' tensor multipliers to obtain the node's alpha.
    """
    element = _ELEMENTS[preset]
    limit = float(ml_dtypes.finfo(element).max)
    nv = preset == "nvfp4"
    block = 16 if nv else 32
    packed = element is ml_dtypes.float4_e2m1fn
    rows, k = x.shape
    if k == 0 or k % block:
        raise ValueError(f"{preset} requires complete blocks of {block} elements")
    codes = np.empty((rows, k // 2 if packed else k), dtype=np.uint8)
    scales = np.empty((rows, k // block), dtype=np.uint8)
    factor = np.float32(1)
    if nv:
        # Map the tensor maximum to the largest E2M1 value times the largest UE4M3 scale.
        scale_limit = float(ml_dtypes.finfo(ml_dtypes.float8_e4m3fn).max)
        peak = max(float(x.max(initial=0)), -float(x.min(initial=0)))
        if peak:
            factor = np.float32(max(peak / (limit * scale_limit), float(np.finfo(np.float32).smallest_subnormal)))
    else:
        limit_exponent = np.frexp(limit)[1]

    for part in _rows(rows, k):
        values = np.asarray(x[part], dtype=np.float32).reshape(-1, k // block, block)
        maxima = np.abs(values).max(axis=-1)
        if not np.isfinite(maxima).all():
            raise ValueError("quantization requires finite FP32 values")
        if nv:
            # Quantize the local scale first, then use its *stored* value to normalize.
            local = np.minimum(maxima / (limit * factor), scale_limit).astype(ml_dtypes.float8_e4m3fn)
            scales[part] = local.view(np.uint8)
            divisors = local.astype(np.float32)[..., None] * factor
            scaled = np.zeros_like(values)
            np.divide(values, divisors, out=scaled, where=divisors != 0)
        else:
            # OCP MX v1.0 §6.3: subtract the two floor(log2) values. frexp's
            # offsets cancel, including for maxima just below a power of two.
            exponents = np.frexp(maxima)[1] - limit_exponent
            exponents[maxima == 0] = 0  # Unit scale for all-zero MX blocks.
            np.clip(exponents, -127, 127, out=exponents)
            scales[part] = exponents + 127
            scaled = np.ldexp(values, -exponents[..., None])

        # In particular, do not cast an out-of-range magnitude to FP8 NaN or infinity.
        np.clip(scaled, -limit, limit, out=scaled)
        raw = scaled.reshape(-1, k).astype(element).view(np.uint8)
        if packed:
            low, high = raw[:, ::2], raw[:, 1::2]
            if not low_first:
                low, high = high, low
            np.left_shift(high, 4, out=codes[part])
            codes[part] |= low
        else:
            codes[part] = raw
    return codes, scales, factor


def decode(codes: np.ndarray, scales: np.ndarray, preset: str, low_first: bool = True) -> np.ndarray:
    """Decode the stored elements and block scales, excluding tensor alpha.

    :param codes: Packed FP4, low-six-bit FP6, or typed or raw FP8 elements.
    :param scales: Plain row-major scale bytes or typed E4M3 scales.
    :param preset: One of :data:`PRESETS`.
    :param low_first: Interpret the low nibble as the even FP4 element.
    :return: An FP64 matrix of shape ``(rows, K)``.
    """
    element = _ELEMENTS[preset]
    block = 16 if preset == "nvfp4" else 32
    packed = element is ml_dtypes.float4_e2m1fn
    rows, width = codes.shape
    k = width * 2 if packed else width
    if k == 0 or k % block or scales.shape != (rows, k // block):
        raise ValueError(f"incompatible element and scale shapes for {preset}: {codes.shape}, {scales.shape}")
    result = np.empty((rows, k), dtype=np.float64)
    for part in _rows(rows, k):
        raw = codes[part].view(np.uint8)
        out = result[part]
        if packed:
            low, high = (0, 1) if low_first else (1, 0)
            out[:, low::2] = (raw & 0x0F).view(element)
            out[:, high::2] = (raw >> 4).view(element)
        elif preset.startswith("mxfp6"):
            out[:] = (raw & 0x3F).view(element)
        else:
            out[:] = raw.view(element)

        shared = scales[part].view(np.uint8)
        if preset == "nvfp4":
            # UE4M3 ignores the sign bit, even for typed E4M3 input.
            factors = (shared & 0x7F).view(ml_dtypes.float8_e4m3fn).astype(np.float64)
        else:
            factors = np.exp2(shared.astype(np.float64) - 127)
            factors[shared == 255] = np.nan
        blocks = out.reshape(-1, k // block, block)
        blocks *= factors[..., None]
    return result


def _within_bound(result: np.ndarray, expected: np.ndarray, bound: np.ndarray) -> np.ndarray:
    """Allow one final rounding of a value in the FP32 error interval."""
    if result.dtype == np.float32:
        valid = np.abs(result - expected) <= bound
        # Permit exact FP32 rounding to subnormals, zero or infinity.
        rounded = expected.astype(np.float32, copy=False)
        special = ~np.isfinite(rounded) | (np.abs(rounded) < np.finfo(np.float32).tiny)
        valid |= special & (result == rounded)
    else:
        lower = (expected - bound).astype(result.dtype)
        upper = (expected + bound).astype(result.dtype)
        valid = (lower <= result) & (result <= upper)
    return valid | (np.isnan(expected) & np.isnan(result))


def check_result(
    got: np.ndarray,
    a: np.ndarray,
    sa: np.ndarray,
    b: np.ndarray,
    sb: np.ndarray,
    preset: str,
    alpha: float = 1,
    low_first: bool = True,
    *,
    pure: np.ndarray | None = None,
) -> None:
    """Check every output against the FP64 product of the quantized operands.

    :param got: FP32, FP16 or bfloat16 result of shape ``(M, N)``.
    :param a: Stored A elements, one row per output row.
    :param sa: Plain A scales.
    :param b: Stored B elements, one row per output column.
    :param sb: Plain B scales.
    :param preset: One of :data:`PRESETS`.
    :param alpha: Product multiplier, rounded to FP32 as in the node.
    :param low_first: Interpret the low nibble as the even FP4 element.
    :param pure: Optional FP32 CPU result to check against both FP64 and the vendor result.
    :raises AssertionError: If any entry exceeds its own accumulation and rounding allowance.
    """
    m, n = a.shape[0], b.shape[0]
    assert got.shape == (m, n)
    assert got.dtype in (np.float32, np.float16, ml_dtypes.bfloat16)
    if pure is not None:
        assert pure.shape == got.shape and pure.dtype == np.float32
    multiplier = float(np.float32(alpha))
    k = sa.shape[1] * (16 if preset == "nvfp4" else 32)
    # Bound accumulation error by K times FP32 epsilon times the sum of absolute products.
    error_scale = abs(multiplier) * k * float(np.finfo(np.float32).eps)

    # Tile both row dimensions so neither full decoded operands nor full
    # reference products are required for benchmark-sized inputs.
    panel_width = max(k // 8, 1024)
    for i in _rows(m, panel_width):
        left = decode(a[i], sa[i], preset, low_first)
        abs_left = np.abs(left)
        for j in _rows(n, panel_width):
            right = decode(b[j], sb[j], preset, low_first)
            actual = got[i, j]
            with np.errstate(invalid="ignore", over="ignore"):
                expected = left @ right.T
                expected *= multiplier
                np.abs(right, out=right)
                bound = abs_left @ right.T
                bound *= error_scale
                bound[~np.isfinite(expected)] = 0
                valid = _within_bound(actual, expected, bound)
                if pure is not None:
                    # Each accumulation gets its own allowance; only the vendor rounds again.
                    reference = pure[i, j]
                    valid &= _within_bound(reference, expected, bound)
                    valid &= (reference - 2 * bound).astype(actual.dtype) <= actual
                    valid &= actual <= (reference + 2 * bound).astype(actual.dtype)
            if not valid.all():
                r, c = np.unravel_index(valid.argmin(), valid.shape)
                comparison = f"pure {reference[r, c]}, " if pure is not None else ""
                raise AssertionError(
                    f"{preset} at ({i.start + r}, {j.start + c}): got {actual[r, c]}, {comparison}"
                    f"expected {expected[r, c]} with FP32 allowance {bound[r, c]} before {got.dtype} rounding"
                )
