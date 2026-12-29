# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Time the native Lt operation on prepared device buffers, without a generated program."""

from __future__ import annotations

import ctypes
import functools
from typing import TYPE_CHECKING

import common

from dace.libraries import blas
from dace.libraries.blas import block_formats, block_scaled_layout

if TYPE_CHECKING:
    import cupy as cp


@functools.cache
def _direct_library(device: str) -> ctypes.CDLL:
    """Compile the standalone host entry points once per toolkit, outside the timed region."""
    lib = common._compile_direct(device, lt=True)
    ptr = ctypes.c_void_p
    lib.direct_create.argtypes = [
        ctypes.POINTER(ptr),
        ctypes.c_char_p,
        ctypes.c_int64,  # M
        ctypes.c_int64,  # N
        ctypes.c_int64,  # K
        ptr,  # A
        ptr,  # A scales
        ptr,  # B
        ptr,  # B scales
        ptr,  # C
        ctypes.c_float,
        ctypes.c_size_t,
        ptr,
    ]
    lib.direct_matmul.argtypes = [ptr]
    lib.direct_destroy.argtypes = [ptr]
    for function in (lib.direct_create, lib.direct_matmul, lib.direct_destroy):
        function.restype = ctypes.c_char_p
    return lib


def measure_direct(
    preset: str,
    a: cp.ndarray,
    sa: cp.ndarray,
    b: cp.ndarray,
    sb: cp.ndarray,
    c: cp.ndarray,
    alpha: float,
    device: str,
    repetitions: int,
    stream: cp.cuda.Stream,
) -> list[float]:
    """Run the effective native preset on the same buffers and stream as the Lt expansion.

    :param preset: Actual Lt input format, e.g. ``mxfp8_e4m3`` after widening.
    :param a: Resident packed bytes, [M, K / packing].
    :param sa: Resident A scales, tiled and padded on CUDA, plain on HIP.
    :param b: Resident packed bytes, [N, K / packing].
    :param sb: Resident B scales in the same backend layout as ``sa``.
    :param c: Resident FP32 destination, [M, N].
    :return: Synchronized samples, with separate stream event timings.
    """
    cp = common._cupy(device)
    runtime = cp.cuda.runtime
    index = runtime.getDevice()
    if device == "hip":
        arch = common._gpu_arch(device, runtime.getDeviceProperties(index))
        if arch != "gfx950" or preset == "nvfp4":
            raise ValueError(f"hipBLASLt cannot run {preset} on {arch}; select dequant explicitly")

    fmt = block_formats.FORMATS[preset]
    m, width = a.shape
    n = b.shape[0]
    k = width * fmt.packing
    if fmt.bits == 6 or k % fmt.block_size or b.shape != (n, width) or c.shape != (m, n):
        raise ValueError(f"Expected native {preset} operands [M,K], [N,K] and output [M,N] in stored units")
    if any(x.device.id != index or not x.flags.c_contiguous for x in (a, sa, b, sb, c)):
        raise ValueError("Direct Lt requires contiguous buffers on the current GPU")
    if c.dtype != cp.float32 or any(x.itemsize != 1 for x in (a, sa, b, sb)):
        raise TypeError("Direct Lt requires byte inputs and scales and FP32 output")
    blocks = k // fmt.block_size
    for rows, scales in ((m, sa), (n, sb)):
        if device == "cuda":
            height, pitch = block_scaled_layout.tiled_shape(rows, blocks)
            expected = int(height * pitch)
        else:
            expected = rows * blocks
        if scales.size != expected:
            raise ValueError(f"Expected {expected} native {device} scale bytes, got {scales.size}")

    lib = _direct_library(device)
    handle = ctypes.c_void_p()

    def check(error: bytes | None) -> None:
        """Raise the native diagnostic before any subsequent call can overwrite it."""
        if error is not None:
            raise RuntimeError(error.decode("utf-8", errors="replace"))

    def call() -> None:
        """Issue one native product; resource reuse and heuristic selection live in the Lt wrapper."""
        check(lib.direct_matmul(handle))

    check(
        lib.direct_create(
            ctypes.byref(handle),
            preset.encode("ascii"),
            m,
            n,
            k,
            a.data.ptr,
            sa.data.ptr,
            b.data.ptr,
            sb.data.ptr,
            c.data.ptr,
            alpha,
            blas.BlockScaledMatMul.workspace_bytes.default,
            stream.ptr,
        )
    )
    try:
        return common.measure(call, device, repetitions, stream=stream)
    finally:
        check(lib.direct_destroy(handle))
