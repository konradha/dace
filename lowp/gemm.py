# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Benchmark square FP32 and BF16 Gemm with FP32 accumulation and output.

Timings compare pre-marshaled DaCe calls with direct calls to the same vendor GemmEx,
not different matrix multiplication kernels. Both reuse device buffers and handles.
The conversion phase measures rounding both inputs on the host, without transfers.
"""

from __future__ import annotations

import argparse
import ctypes
import functools
import statistics
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import common
import ml_dtypes
import numpy as np

import dace
from dace.codegen.common import get_gpu_backend
from dace.libraries.blas import Gemm

if TYPE_CHECKING:
    import cupy as cp

    Array = np.ndarray | cp.ndarray


_IMPLEMENTATIONS = {"cpu": "pure", "cuda": "cuBLAS", "hip": "hipBLAS"}
_SIZES = (4096, 8192, 16384)


def _dace_call(
    a: Array, b: Array, c: Array, device: str, trans_b: bool, stream: cp.cuda.Stream | None
) -> Callable[[], None]:
    """Compile a resident Gemm and bind the buffers and event stream before timing.

    :return: A checked call with precomputed arguments. The caller retains the arrays.
    """
    storage = dace.StorageType.Default if device == "cpu" else dace.StorageType.GPU_Global
    dtype = dace.float32 if a.dtype == np.float32 else dace.bfloat16
    sdfg = dace.SDFG(f"lowp_gemm_{device}_{dtype.to_string()}_{a.shape[0]}_{'nt' if trans_b else 'nn'}")
    state = sdfg.add_state()
    node = Gemm("gemm", transB=trans_b)
    node.implementation = _IMPLEMENTATIONS[device]
    # Force GemmEx for FP32 as well as BF16, using the same algorithm as direct_blas.cpp.
    node.accumulator_type = dace.float32
    for name in ("a", "b"):
        _, desc = sdfg.add_array(name, a.shape, dtype, storage)
        state.add_edge(state.add_read(name), None, node, f"_{name}", dace.Memlet.from_array(name, desc))
    _, desc = sdfg.add_array("c", c.shape, dace.float32, storage)
    state.add_edge(node, "_c", state.add_write("c"), None, dace.Memlet.from_array("c", desc))
    sdfg.expand_library_nodes()
    if device != "cpu":
        expected = f"{node.implementation.lower()}GemmEx("
        if not any(
            isinstance(tasklet, dace.nodes.Tasklet) and expected in tasklet.code.as_string
            for tasklet, _ in sdfg.all_nodes_recursive()
        ):
            raise RuntimeError(f"Expected {expected} in {sdfg.name}; check the configured BLAS override")

    # common.measure synchronizes each sample. Don't add a second, DaCe-only host wait before the stop event.
    with dace.config.set_temporary("compiler", "cuda", "synchronize_on_exit", value=False):
        compiled = sdfg.compile()
    if stream is not None:
        handle = compiled.initialize(a=a, b=b, c=c)
        set_stream = compiled.get_exported_function("__dace_gpu_set_all_streams")
        if set_stream is None:
            raise RuntimeError(f"Cannot bind {sdfg.name} to the BLAS timing stream")
        set_stream(handle, ctypes.c_void_p(stream.ptr))
    # The array descriptors carry BF16; CuPy's uint16 buffers supply the raw device pointers on both backends.
    # The public entry point checks contiguous square storage, including views into larger host arrays.
    with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
        args = compiled.construct_arguments(a=a, b=b, c=c)
    return functools.partial(compiled.fast_call, *args, do_gpu_check=True)


@functools.cache
def _direct_library(device: str) -> ctypes.CDLL:
    """Build the standalone host wrapper once with the selected toolkit's headers and ABI."""
    if device == "hip":
        command = ["hipcc", "-fPIC", "-DLOWP_HIP"]
        library = "-lhipblas"
    else:
        command = ["nvcc", "-Xcompiler", "-fPIC"]
        library = "-lcublas"
    source = Path(__file__).with_name("direct_blas.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "direct_blas.so"
        subprocess.run([*command, "-std=c++17", "-O3", "-shared", source, library, "-o", target], check=True)
        lib = ctypes.CDLL(str(target))
    ptr = ctypes.c_void_p
    lib.direct_create.argtypes = [ctypes.POINTER(ptr)]
    lib.direct_setup.argtypes = [ptr, ptr]
    lib.direct_gemm.argtypes = [ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int, ptr, ptr, ptr, ptr]
    lib.direct_destroy.argtypes = [ptr]
    return lib


def _direct_samples(
    a: cp.ndarray, b: cp.ndarray, c: cp.ndarray, device: str, trans_b: bool, stream: cp.cuda.Stream, repetitions: int
) -> list[float]:
    """Measure direct device-pointer-mode GemmEx, excluding handle creation and destruction."""
    import cupy as cp

    lib = _direct_library(device)
    handle = ctypes.c_void_p()
    scales = cp.asarray([1.0, 0.0], dtype=cp.float32)
    n = a.shape[0]
    args = (handle, n, a.dtype == np.uint16, trans_b, scales.data.ptr, a.data.ptr, b.data.ptr, c.data.ptr)

    def check(operation: str, status: int) -> None:
        """Report the failing operation and vendor status without throwing through ctypes."""
        if status:
            raise RuntimeError(f"{device} {operation} failed for {a.dtype} N={n}: BLAS status {status}")

    def call() -> None:
        """Launch one direct GEMM on the shared stream."""
        check("GemmEx", lib.direct_gemm(*args))

    check("create", lib.direct_create(ctypes.byref(handle)))
    try:
        check("setup", lib.direct_setup(handle, stream.ptr))
        return common.measure(call, device, repetitions, stream=stream)
    finally:
        check("destroy", lib.direct_destroy(handle))


def _reference(a: Array, b: Array, trans_b: bool, xp: ModuleType) -> tuple[tuple[Array, float], Array]:
    """Return the FP64 product and its norm, and the componentwise K * 2^-23 accumulation allowance.

    BF16 inputs are decoded by ml_dtypes on the host, independently of the raw device storage.
    """
    left = xp.asarray(a.astype(np.float64))
    right = xp.asarray(b.astype(np.float64))
    if trans_b:
        right = right.T
    product = left @ right
    xp.abs(left, out=left)
    xp.abs(right, out=right)
    bound = left @ right
    bound *= left.shape[1] * 2**-23
    return (product, float(xp.linalg.norm(product.ravel()))), bound


def _errors(
    got: Array, reference: tuple[Array, float], xp: ModuleType, bound: Array | None = None
) -> tuple[float, float]:
    """Return relative Frobenius and maximum absolute errors; enforce the bound only on decoded inputs."""
    product, norm = reference
    error = xp.subtract(product, got)
    xp.abs(error, out=error)
    maximum = float(error.max())
    if not np.isfinite(maximum):
        raise ArithmeticError("Non-finite GEMM error")
    if bound is not None and bool(xp.any(error > bound)):
        ratio = xp.divide(error, xp.where((error == 0) & (bound == 0), 1.0, bound))
        raise ArithmeticError(f"GEMM exceeds the decoded FP32 allowance by a factor of {float(ratio.max())}")
    relative = float(xp.linalg.norm(error.ravel())) / norm if norm else (np.inf if maximum else 0.0)
    return relative, maximum


def benchmark_baselines(
    a: np.ndarray,
    b: np.ndarray,
    device: str,
    output: Path,
    repetitions: int,
    *,
    trans_b: bool = False,
    suite: str = "gemm",
) -> None:
    """Measure FP32 and BF16 baselines on the same original operands, including both direct GPU calls.

    :param a: Dense square row-major FP32 host matrix.
    :param b: Second matrix in the same format as ``a``.
    :param device: ``cpu`` for pure smoke runs, ``cuda`` or ``hip`` for vendor runs.
    :param output: Directory for raw and summarized measurements.
    :param repetitions: Number of synchronized post-warmup samples per case.
    :param trans_b: Use ``True`` for the block suite's [N, K] second operand (compute A @ B.T).
    :param suite: Pass ``'block'`` to record baselines alongside the block-scaled cases.
    """
    if a.ndim != 2 or a.shape[0] != a.shape[1] or b.shape != a.shape:
        raise ValueError("GEMM baselines require two square matrices of the same size")
    if any(x.dtype != np.float32 or not x.flags.c_contiguous for x in (a, b)):
        raise ValueError("GEMM baselines require C-contiguous FP32 inputs")
    xp = np
    stream = None
    if device != "cpu":
        import cupy as cp

        dace.Config.set("compiler", "cuda", "backend", value=device)
        if get_gpu_backend() != device or cp.cuda.runtime.is_hip != (device == "hip"):
            raise RuntimeError(f"DaCe and CuPy must both target {device}")
        xp = cp
        stream = cp.cuda.get_current_stream()

    n = a.shape[0]
    c = xp.empty(a.shape, dtype=np.float32)
    for variant in ("fp32", "bf16"):
        case = dict(kernel="gemm", variant=variant, size=n, device=device, trans_b=trans_b)
        if variant == "fp32":
            x, y = xp.asarray(a), xp.asarray(b)
            original, bound = _reference(x, y, trans_b, xp)
            decoded = original
        else:
            ah = np.empty(a.shape, dtype=ml_dtypes.bfloat16)
            bh = np.empty(b.shape, dtype=ml_dtypes.bfloat16)

            def convert() -> None:
                """Round both operands into reusable buffers, with no transfer or allocation."""
                np.copyto(ah, a, casting="unsafe")
                np.copyto(bh, b, casting="unsafe")

            samples = common.measure(convert, "cpu", repetitions)
            common.record(output, suite, samples, **case, phase="conversion", route="numpy")
            if device == "cpu":
                x, y = ah, bh
            else:
                x, y = xp.asarray(ah.view(np.uint16)), xp.asarray(bh.view(np.uint16))
            decoded, bound = _reference(ah, bh, trans_b, xp)

        call = _dace_call(x, y, c, device, trans_b, stream)
        for phase in ("kernel", "direct") if stream is not None else ("kernel",):
            c.fill(np.nan)
            if phase == "kernel":
                samples = common.measure(call, device, repetitions, stream=stream)
            else:
                samples = _direct_samples(x, y, c, device, trans_b, stream, repetitions)
            decoded_error = _errors(c, decoded, xp, bound)
            error = decoded_error if decoded is original else _errors(c, original, xp)
            common.record(
                output,
                suite,
                samples,
                **case,
                phase=phase,
                route=_IMPLEMENTATIONS[device],
                relative_l2=error[0],
                max_error=error[1],
                decoded_relative_l2=decoded_error[0],
                decoded_max_error=decoded_error[1],
                tflops=2 * n**3 / (statistics.median(samples) * 1e9),
                element_bytes=x.nbytes + y.nbytes,
                output_bytes=c.nbytes,
                synchronize_on_exit=False if phase == "kernel" and stream is not None else None,
            )
        del call, x, y, decoded, bound


def main() -> None:
    """Run the prescribed GPU sizes or a small, explicitly requested smoke workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=_IMPLEMENTATIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.device == "cpu" and not args.smoke:
        parser.error("CPU Gemm is a smoke check only; pass --smoke")
    smoke_size = 32 if args.device == "cpu" else 256
    sizes = args.sizes or ((smoke_size,) if args.smoke else _SIZES)
    repetitions = args.repetitions if args.repetitions is not None else (3 if args.smoke else 30)
    if any(n < 2 for n in sizes) or repetitions < 1:
        parser.error("sizes must be at least 2 and repetitions must be positive")
    if not args.smoke and (repetitions < 30 or not set(sizes).issubset(_SIZES)):
        parser.error(f"use sizes from {_SIZES} and at least 30 repetitions, or pass --smoke")
    for n in sizes:
        rng = np.random.default_rng(n)
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        benchmark_baselines(a, b, args.device, args.output, repetitions)


if __name__ == "__main__":
    main()
