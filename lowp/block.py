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
import csv
import os
import re
import sys
from pathlib import Path
from statistics import median
from types import ModuleType
from typing import TYPE_CHECKING

import common
import gemm
import numpy as np
from block_phases import measure_graph

import dace
from dace.libraries.blas.block_formats import FORMATS

# Reuse the independent NumPy oracles and graph factory shipped with the integration checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests/library/blas"))
from block_scaled_reference import PRESETS, decode, quantize

if TYPE_CHECKING:
    import cupy as cp

    Array = np.ndarray | cp.ndarray
    Operands = tuple[Array, Array, Array, Array]


_SIZES = (4096, 8192, 16384)
_E4 = "mxfp8_e4m3"
_BLAS = {"cpu": "pure", "cuda": "cuBLAS", "hip": "hipBLAS"}


def _reference(left: Array, right: Array, xp: ModuleType, alpha: float = 1.0) -> tuple[Array, float]:
    """Accumulate in FP64 on the target and use the exact FP32 tensor multiplier."""
    product = left @ right.T
    if alpha != 1:
        product *= alpha
    return product, float(xp.linalg.norm(product.ravel()))


def _unsupported(output: Path, size: int, error: RuntimeError) -> None:
    """Record only CUDA E5/E5 no-solution diagnostics, never synthetic timing samples."""
    diagnostic = str(error)
    if (
        not re.search(
            r"cublasLtMatmul(?:AlgoGetHeuristic(?: candidate)?)?: status=CUBLAS_STATUS_NOT_SUPPORTED;"
            r"|cublasLtMatmulAlgoGetHeuristic: status=NO_ALGORITHM;",
            diagnostic,
        )
        or "dequant" not in diagnostic
    ):
        raise error
    print(f"Unsupported native CUDA E5/E5 at size {size}: {diagnostic}", file=sys.stderr)
    with (output / "block_unsupported.csv").open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(("device", "preset", "size", "route", "diagnostic"))
        writer.writerow(("cuda", "mxfp8_e5m2", size, "cuBLASLt", diagnostic))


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
    print(f"BlockScaledMatMul: {device} {preset} {n}x{n}x{n}", flush=True)
    ha, hsa, fa = quantize(left, preset)
    hb, hsb, fb = quantize(right, preset)
    alpha = float(np.float32(fa * fb))
    a, sa, b, sb = inputs = tuple(xp.asarray(x) for x in (ha, hsa, hb, hsb))
    elements, scales = a.nbytes + b.nbytes, sa.nbytes + sb.nbytes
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
        common.record(
            output,
            "block",
            samples,
            **case,
            variant="maps",
            route=phase,
            phase=phase,
            physical_bytes=written,
            traffic_bytes=read + written,
            gb_s=(read + written) / (median(samples) * 1e6),
        )

    # Decode one host operand at a time; all large products and error reductions stay on the GPU.
    x = xp.asarray(decode(ha, hsa, preset))
    y = xp.asarray(decode(hb, hsb, preset))
    del ha, hsa, hb, hsb
    c.fill(np.nan)
    other.fill(np.nan)
    samples = measure_graph(
        device,
        preset,
        "dequant",
        "dequantization",
        n,
        repetitions,
        stream,
        _a=a,
        _a_scale=sa,
        _b=b,
        _b_scale=sb,
        _a_decoded=c,
        _b_decoded=other,
    )
    if not xp.array_equal(x, c) or not xp.array_equal(y, other):
        raise ArithmeticError(f"{preset}: isolated dequantization disagrees with FP64 decoding")
    conversion("dequantization", samples, elements + scales, 2 * c.nbytes)
    decoded = _reference(x, y, xp, alpha)
    quantization = gemm._errors(decoded[0], original, xp)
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
        u, su, v, sv = operands
        c.fill(np.nan)
        if phase == "direct":
            from direct_lt import measure_direct

            times = measure_direct(effective, u, su, v, sv, c, alpha, device, repetitions, stream)
        else:
            scalar = {"tensor_alpha": np.float32(alpha)} if preset == "nvfp4" else {}
            graph_preset = preset if phase == "end_to_end" else effective
            times = measure_graph(
                device,
                graph_preset,
                implementation,
                phase,
                n,
                repetitions,
                stream,
                a=u,
                sa=su,
                b=v,
                sb=sv,
                c=c,
                **scalar,
            )
        try:
            decoded_error = gemm._errors(c, decoded, xp, bound)
            error = gemm._errors(c, original, xp)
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
            tflops=2 * n**3 / (median(times) * 1e9),
            relative_l2=error[0],
            max_error=error[1],
            decoded_relative_l2=decoded_error[0],
            decoded_max_error=decoded_error[1],
            quantization_relative_l2=quantization[0],
            quantization_max_error=quantization[1],
        )

    product("dequant", f"dequant->{_BLAS[device]}:fp32", "fp32", inputs, read=elements + scales, written=2 * c.nbytes)
    if args.machine == "mi300a" or (device == "hip" and preset == "nvfp4"):
        return
    widen = FORMATS[preset].bits == 6 or (preset == "mxfp4" and device != "hip")
    effective = _E4 if widen else preset
    if device == "cpu":
        product("pure", "pure", preset, inputs)
        if not widen:
            return
        pure = c.copy()
        product("widen", "widen->pure", effective, inputs, read=elements, written=2 * n * n, bitwise=pure)
    else:
        lt = _BLAS[device] + "Lt"
        route = f"{lt}:{effective}"
        read = elements if widen else 0
        written = 2 * n * n if widen else 0
        if device == "cuda":
            from dace.libraries.blas.block_scaled_layout import tiled_shape

            height, width = map(int, tiled_shape(*sa.shape))
            read += scales
            written += 2 * height * width
        prefix = ("widen->" if widen else "") + ("tile->" if device == "cuda" else "")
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
        samples = measure_graph(
            device, preset, "widen", "widening", n, repetitions, stream, _a=a, _b=b, _a_wide=wa, _b_wide=wb
        )
        conversion("widening", samples, elements, wa.nbytes + wb.nbytes)
        a, b = wa, wb
    if device == "cpu":
        return
    if device == "cuda":
        ta = xp.empty((height, width), dtype=np.uint8)
        tb = xp.empty_like(ta)
        layout = "nvfp4" if preset == "nvfp4" else _E4
        samples = measure_graph(
            device, layout, lt, "tiling", n, repetitions, stream, sa=sa, sb=sb, sa_tiled=ta, sb_tiled=tb
        )
        conversion("tiling", samples, scales, ta.nbytes + tb.nbytes)
        sa, sb = ta, tb
    prepared = a, sa, b, sb
    # Plain, native HIP cases already have no transformations in their end-to-end graph.
    if widen or device == "cuda":
        product(lt, route, effective, prepared, "kernel")
    product(lt, route, effective, prepared, "direct")


def _size(args: argparse.Namespace, xp: ModuleType, n: int) -> None:
    """Use identical deterministic FP32 originals for all baselines and all six presets."""
    rng = np.random.default_rng(n)
    a = rng.standard_normal((n, n), dtype=np.float32)
    b = rng.standard_normal((n, n), dtype=np.float32)
    gemm.benchmark_baselines(a, b, args.device, args.output, args.repetitions, trans_b=True, suite="block")
    original = _reference(xp.asarray(a, dtype=np.float64), xp.asarray(b, dtype=np.float64), xp)
    # Each cached program retains its most recent arguments. Share the two large FP32 buffers
    # across presets; the first is also reused as the destination of every product.
    c = xp.empty((n, n), dtype=np.float32)
    other = xp.empty_like(c)
    for preset in PRESETS:
        _preset(args, xp, preset, a, b, original, c, other)


def main() -> None:
    """Run the prescribed hardware sizes or an explicitly requested small smoke workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=_BLAS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--machine", choices=("b200", "gfx950", "mi300a"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--repetitions", type=int)
    args = parser.parse_args()
    if args.device == "cpu" and not args.smoke:
        parser.error("CPU runs are smoke checks only; use --smoke")
    if args.repetitions is None:
        args.repetitions = 3 if args.smoke else 30
    smoke_size = 32 if args.device == "cpu" else 256
    sizes = args.sizes or ((smoke_size,) if args.smoke else _SIZES)
    if args.repetitions < 1 or any(n <= 0 or n % 32 for n in sizes):
        parser.error("sizes must be positive multiples of 32 and repetitions must be positive")
    if not args.smoke and (not set(sizes).issubset(_SIZES) or args.repetitions < 30):
        parser.error(f"use sizes from {_SIZES} and at least 30 repetitions, or pass --smoke")
    xp, machine = np, "cpu"
    if args.device != "cpu":
        xp = common._cupy(args.device)
        runtime = xp.cuda.runtime
        props = runtime.getDeviceProperties(runtime.getDevice())
        if args.device == "cuda":
            arch = f"sm_{props['major']}{props['minor']}"
        else:
            arch = os.fsdecode(props["gcnArchName"]).split(":", 1)[0]
        machine = {"sm_100": "b200", "gfx950": "gfx950", "gfx942": "mi300a"}.get(arch)
        if machine is None:
            parser.error(f"unsupported benchmark architecture {arch}")
        if machine == "gfx950" and any(n % 128 for n in sizes):
            parser.error("hipBLASLt requires K divisible by 128")
    if args.machine is not None and args.machine != machine:
        parser.error(f"requested {args.machine} but detected {machine}")
    args.machine = machine
    if dace.Config.get_bool("library", "blas", "override"):
        parser.error("disable library.blas.override to measure the requested implementations")
    with dace.config.set_temporary("library", "blas", "default_implementation", value="pure"):
        for n in sizes:
            _size(args, xp, n)


if __name__ == "__main__":
    main()
