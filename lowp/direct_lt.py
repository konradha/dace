# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Time the native Lt operation on prepared device buffers, without a generated program."""

from __future__ import annotations

import ctypes
import functools
import os
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import common

from dace.libraries.blas import BlockScaledMatMul, block_formats

if TYPE_CHECKING:
    import cupy as cp


@functools.cache
def _direct_library(device: str) -> ctypes.CDLL:
    """Compile the standalone host entry points once per toolkit, outside the timed region."""
    if device == "hip":
        command = ["hipcc", "-fPIC", "-DLOWP_HIP"]
        libraries = ["-lhipblaslt", "-lhipblas"]
    else:
        command = ["nvcc", "-Xcompiler", "-fPIC", "--cudart", "shared"]
        libraries = ["-lcublasLt", "-lcublas"]
    include = Path(block_formats.__file__).with_name("include")
    source = Path(__file__).with_name("direct_lt.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "direct_lt.so"
        subprocess.run(
            [*command, "-std=c++17", "-O3", "-shared", "-I", include, source, *libraries, "-o", target], check=True
        )
        lib = ctypes.CDLL(str(target))
    ptr = ctypes.c_void_p
    lib.direct_create.argtypes = [
        ctypes.POINTER(ptr),
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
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
        arch = os.fsdecode(runtime.getDeviceProperties(index)["gcnArchName"]).split(":", 1)[0]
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
    for rows, scales in ((m, sa), (n, sb)):
        blocks = k // fmt.block_size
        if device == "cuda":
            rows = (rows + 127) // 128 * 128
            blocks = (blocks + 3) // 4 * 4
        if scales.size != rows * blocks:
            raise ValueError(f"Expected {rows * blocks} native {device} scale bytes, got {scales.size}")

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
            BlockScaledMatMul.workspace_bytes.default,
            stream.ptr,
        )
    )
    try:
        return common.measure(call, device, repetitions, stream=stream)
    finally:
        check(lib.direct_destroy(handle))
