# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Benchmark block-scaled A @ B.T with FP32 output on resident buffers.

``element_bytes`` and ``scale_bytes`` describe both original encoded inputs. For a
product, ``physical_bytes`` describes the operands actually read by the multiply,
including padding or expansion. For an isolated conversion it describes the two
result buffers. ``traffic_bytes`` models one read and write per pass, not cache
traffic. Quantization, transfers, compilation and FP64 checks are outside timing.
"""

from __future__ import annotations

import argparse
import functools
import os
import re
import statistics
import sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import block_phases
import common
import direct_lt
import gemm
import numpy as np

import dace
from dace.libraries.blas import block_formats, block_scaled_layout

# Reuse the integration checkout's NumPy oracle and graph factory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests/library/blas"))
import block_scaled_reference as reference

if TYPE_CHECKING:
    import cupy as cp

    Array = np.ndarray | cp.ndarray
    Operands = tuple[Array, Array, Array, Array]


_E4 = "mxfp8_e4m3"


def _reference(left: Array, right: Array, xp: ModuleType, alpha: float = 1.0) -> tuple[Array, float]:
    """Accumulate in FP64 on the target and use the exact FP32 tensor multiplier."""
    product = left @ right.T
    if alpha != 1:
        product *= alpha
    return product, float(xp.linalg.norm(product.ravel()))


def _unsupported(output: Path, size: int, error: RuntimeError) -> None:
    """Record only CUDA E5/E5 no-solution diagnostics, never synthetic timing samples."""
    diagnostic = str(error)
    no_solution = re.search(
        r"cublasLtMatmul(?:AlgoGetHeuristic(?: candidate)?)?: status=CUBLAS_STATUS_NOT_SUPPORTED;"
        r"|cublasLtMatmulAlgoGetHeuristic: status=NO_ALGORITHM;",
        diagnostic,
    )
    if not no_solution or "dequant" not in diagnostic:
        raise error
    print(f"Unsupported native CUDA E5/E5 at size {size}: {diagnostic}", file=sys.stderr)
    row = dict(device="cuda", preset="mxfp8_e5m2", size=size, route="cuBLASLt", diagnostic=diagnostic)
    common._append_csv(output / "block_unsupported.csv", list(row), [row])


def _preset(
    args: argparse.Namespace,
    xp: ModuleType,
    preset: str,
    left: np.ndarray,
    right: np.ndarray,
    original: tuple[Array, float],
    c: Array,
    other: Array,
) -> None:
    """Run every applicable route on one quantization using shared FP32 output buffers."""
    device, repetitions, output = args.device, args.repetitions, args.output
    stream = None if device == "cpu" else xp.cuda.get_current_stream()
    n = left.shape[0]
    measure_graph = functools.partial(
        block_phases.measure_graph, device, size=n, repetitions=repetitions, stream=stream
    )
    print(f"BlockScaledMatMul: {device} {preset} {n}x{n}x{n}", flush=True)
    ha, hsa, fa = reference.quantize(left, preset)
    hb, hsb, fb = reference.quantize(right, preset)
    alpha = float(np.float32(fa * fb))
    inputs = tuple(xp.asarray(x) for x in (ha, hsa, hb, hsb))
    a, sa, b, sb = inputs
    elements, scales = a.nbytes + b.nbytes, sa.nbytes + sb.nbytes
    encoded_bytes = elements + scales
    decoded_bytes = c.nbytes + other.nbytes
    case = dict(
        kernel="block",
        size=n,
        device=device,
        machine=args.machine,
        preset=preset,
        element_bytes=elements,
        scale_bytes=scales,
        alpha=alpha,
        synchronize_on_exit=False if stream is not None else None,
        rocroller=os.environ.get("HIPBLASLT_USE_ROCROLLER", "unset") if device == "hip" else None,
    )

    def conversion(phase: str, samples: list[float], read: int, written: int) -> None:
        """Report a pair of conversion maps, excluding all product work."""
        traffic = read + written
        common.record(
            output,
            "block",
            samples,
            **case,
            variant="maps",
            route=phase,
            phase=phase,
            physical_bytes=written,
            traffic_bytes=traffic,
            gb_s=traffic / (statistics.median(samples) * 1e6),
        )

    # Decode one host operand at a time; all large products and error reductions stay on the GPU.
    x = xp.asarray(reference.decode(ha, hsa, preset))
    y = xp.asarray(reference.decode(hb, hsb, preset))
    del ha, hsa, hb, hsb
    c.fill(np.nan)
    other.fill(np.nan)
    samples = measure_graph(
        preset,
        "dequant",
        "dequantization",
        _a=a,
        _a_scale=sa,
        _b=b,
        _b_scale=sb,
        _a_decoded=c,
        _b_decoded=other,
    )
    if not xp.array_equal(x, c) or not xp.array_equal(y, other):
        raise ArithmeticError(f"{preset}: isolated dequantization disagrees with FP64 decoding")
    conversion("dequantization", samples, encoded_bytes, decoded_bytes)
    decoded = _reference(x, y, xp, alpha)
    quantization_l2, quantization_max = gemm._errors(decoded[0], original, xp)
    xp.abs(x, out=x)
    xp.abs(y, out=y)
    bound = x @ y.T
    bound *= abs(alpha) * n * 2**-23
    del x, y

    def product(
        implementation: str,
        route: str,
        effective: str,
        operands: Operands,
        phase: str = "end_to_end",
        read: int = 0,
        written: int = 0,
        bitwise: Array | None = None,
    ) -> None:
        """Measure the requested route, then enforce the decoded per-entry bound before recording."""
        a, sa, b, sb = operands
        c.fill(np.nan)
        if phase == "direct":
            times = direct_lt.measure_direct(effective, a, sa, b, sb, c, alpha, device, repetitions, stream)
        else:
            scalar = {"tensor_alpha": np.float32(alpha)} if preset == "nvfp4" else {}
            graph_preset = preset if phase == "end_to_end" else effective
            times = measure_graph(graph_preset, implementation, phase, a=a, sa=sa, b=b, sb=sb, c=c, **scalar)
        try:
            decoded_l2, decoded_max = gemm._errors(c, decoded, xp, bound)
            relative_l2, max_error = gemm._errors(c, original, xp)
        except ArithmeticError as error:
            raise ArithmeticError(f"{device} {preset} {route} {phase} size={n}: {error}") from error
        if bitwise is not None:
            np.testing.assert_array_equal(c.view(np.uint32), bitwise.view(np.uint32))
        physical = sum(array.nbytes for array in operands) - read + written
        # Wired tensor alpha is a separate in-place FP32 epilogue for dequant only.
        epilogue = 2 * c.nbytes if implementation == "dequant" and preset == "nvfp4" else 0
        common.record(
            output,
            "block",
            times,
            **case,
            variant=implementation,
            phase=phase,
            route=route,
            effective_preset=effective,
            physical_bytes=physical,
            output_bytes=c.nbytes,
            traffic_bytes=read + written + physical + c.nbytes + epilogue,
            tflops=2 * n**3 / (statistics.median(times) * 1e9),
            relative_l2=relative_l2,
            max_error=max_error,
            decoded_relative_l2=decoded_l2,
            decoded_max_error=decoded_max,
            quantization_relative_l2=quantization_l2,
            quantization_max_error=quantization_max,
        )

    blas = common.BLAS_IMPLEMENTATIONS[device]
    product("dequant", f"dequant->{blas}:fp32", "fp32", inputs, read=encoded_bytes, written=decoded_bytes)
    if args.machine == "mi300a" or (device == "hip" and preset == "nvfp4"):
        return

    widen = block_formats.FORMATS[preset].bits == 6 or (preset == "mxfp4" and device != "hip")
    effective = _E4 if widen else preset
    # Widening writes one E4M3 byte per logical element of each operand.
    widened_bytes = 2 * n * n if widen else 0
    if device == "cpu":
        product("pure", "pure", preset, inputs)
        if not widen:
            return
        pure = c.copy()
        product("widen", "widen->pure", effective, inputs, read=elements, written=widened_bytes, bitwise=pure)
    else:
        lt = blas + "Lt"
        route = f"{lt}:{effective}"
        prefix = "widen->" if widen else ""
        read = elements if widen else 0
        written = widened_bytes
        if device == "cuda":
            height, width = map(int, block_scaled_layout.tiled_shape(*sa.shape))
            prefix += "tile->"
            read += scales
            written += 2 * height * width
        try:
            product(lt, prefix + route, effective, inputs, read=read, written=written)
        except RuntimeError as error:
            if device != "cuda" or preset != "mxfp8_e5m2":
                raise
            _unsupported(output, n, error)
            return

    if widen:
        wa = xp.empty((n, n), dtype=np.uint8)
        wb = xp.empty_like(wa)
        samples = measure_graph(preset, "widen", "widening", _a=a, _b=b, _a_wide=wa, _b_wide=wb)
        conversion("widening", samples, elements, wa.nbytes + wb.nbytes)
        a, b = wa, wb
    if device == "cpu":
        return
    if device == "cuda":
        ta = xp.empty((height, width), dtype=np.uint8)
        tb = xp.empty_like(ta)
        layout = "nvfp4" if preset == "nvfp4" else _E4
        samples = measure_graph(layout, lt, "tiling", sa=sa, sb=sb, sa_tiled=ta, sb_tiled=tb)
        conversion("tiling", samples, scales, ta.nbytes + tb.nbytes)
        sa, sb = ta, tb
    prepared = a, sa, b, sb
    # Plain, native HIP cases already have no transformations in their end-to-end graph.
    if widen or device == "cuda":
        product(lt, route, effective, prepared, "kernel")
    product(lt, route, effective, prepared, "direct")


def _size(args: argparse.Namespace, xp: ModuleType, n: int) -> None:
    """Use identical deterministic FP32 originals for all baselines and all six presets."""
    a, b = gemm._operands(n)
    gemm.benchmark_baselines(a, b, args.device, args.output, args.repetitions, trans_b=True, suite="block")
    original = _reference(xp.asarray(a, dtype=np.float64), xp.asarray(b, dtype=np.float64), xp)
    # Each cached program retains its most recent arguments. Share the two large FP32 buffers
    # across presets; the first is also reused as the destination of every product.
    c = xp.empty((n, n), dtype=np.float32)
    other = xp.empty_like(c)
    for preset in reference.PRESETS:
        _preset(args, xp, preset, a, b, original, c, other)


def main() -> None:
    """Run the prescribed hardware sizes or an explicitly requested small smoke workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    args = common._gemm_args(parser, block=True)
    xp, machine = np, "cpu"
    if args.device != "cpu":
        xp = common._cupy(args.device)
        runtime = xp.cuda.runtime
        arch = common._gpu_arch(args.device, runtime.getDeviceProperties(runtime.getDevice()))
        machine = {"sm_100": "b200", "gfx950": "gfx950", "gfx942": "mi300a"}.get(arch)
        if machine is None:
            parser.error(f"unsupported benchmark architecture {arch}")
        if machine == "gfx950" and any(n % 128 for n in args.sizes):
            parser.error("hipBLASLt requires K divisible by 128")
    if args.machine is not None and args.machine != machine:
        parser.error(f"requested {args.machine} but detected {machine}")
    args.machine = machine
    if dace.Config.get_bool("library", "blas", "override"):
        parser.error("disable library.blas.override to measure the requested implementations")
    with dace.config.set_temporary("library", "blas", "default_implementation", value="pure"):
        for n in args.sizes:
            _size(args, xp, n)


if __name__ == "__main__":
    main()
