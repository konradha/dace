# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Measure resident 7-point and ICON correction kernels against a same-device FP32 triad.

Each size denotes that many 128 x 128 planes (128 edges by 128 levels for ICON).
The default smallest working set is 768 MiB for triad, 1 GiB for narrow ICON.
Bandwidth counts one load per input field and one store per point, assuming cache
reuse of neighbors and no write allocation. It is not a hardware traffic counter.
"""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median
from typing import Any

import common
import ml_dtypes
import numpy as np
from stencil_kernels import COEFFICIENTS, FIELDS, ICON, METRICS, SEVEN, SIDE, TRIAD, build

import dace
from dace.config import Config

Fields = dict[str, np.ndarray]
# Bound the host scratch space for references and range checks independently of problem size.
SLAB = 64


def _inputs(kernel: str, size: int, metrics: Path | None) -> tuple[Fields, str]:
    """Generate reproducible FP64 fields, optionally using a local ICON metric pair.

    :param kernel: Kernel to initialize.
    :param size: Number of output planes.
    :param metrics: Local NPZ with equally shaped ddxn_z_full and ddxt_z_full fields.
    :returns: Owning C-contiguous inputs and the provenance of the static fields.
    """
    rng = np.random.default_rng(2026 + size)
    shape = (size, SIDE, SIDE)
    fields: Fields = {}
    local = kernel == ICON and metrics is not None
    for name in (*FIELDS[kernel], *METRICS[kernel]):
        if local and name in METRICS[ICON]:
            continue
        dims = tuple(n + 2 for n in shape) if name == "u" else shape
        field = rng.random(dims, dtype=np.float32 if kernel == TRIAD else np.float64)
        low = 0.1 if name == "ddxt_z_full" else -1.0
        field *= 1.0 - low
        field += low
        fields[name] = field
    if not local:
        return fields, "synthetic"

    # The upstream unit-test fixture itself uses random fields. Never identify it as real data.
    with np.load(metrics, allow_pickle=False) as archive:
        original = None
        for name in METRICS[ICON]:
            source = archive[name]
            if not source.size or not np.issubdtype(source.dtype, np.floating) or not np.isfinite(source).all():
                raise ValueError(f"Expected a nonempty finite floating point field: {name}")
            if original is not None and source.shape != original:
                raise ValueError("ICON metric shapes differ")
            original = source.shape
            fields[name] = np.empty(shape, dtype=np.float64)
            # Flat assignment repeats a small field, or takes a prefix of a large field.
            fields[name].flat = source.ravel()
    return fields, f"local metrics {metrics} shape={original} (cyclic prefix), synthetic velocities"


def _ranges(source: np.ndarray, stored: np.ndarray) -> dict[str, int]:
    """Distinguish source values outside the normal range from actual conversion outcomes.

    :param source: FP32 field before conversion.
    :param stored: Corresponding half or BF16 field.
    :returns: Counts over all points, excluding exact source zeros from underflow.
    """
    info = ml_dtypes.finfo(stored.dtype)
    tiny, largest = float(info.tiny), float(info.max)
    counts = dict(below_normal=0, above_max=0, subnormal=0, rounded_to_zero=0, overflow=0)
    for i in range(0, len(source), SLAB):
        before = np.abs(source[i : i + SLAB])
        after = np.abs(stored[i : i + SLAB].astype(np.float32))
        counts["below_normal"] += int(np.count_nonzero((before > 0) & (before < tiny)))
        counts["above_max"] += int(np.count_nonzero(before > largest))
        counts["subnormal"] += int(np.count_nonzero((after > 0) & (after < tiny)))
        counts["rounded_to_zero"] += int(np.count_nonzero((before > 0) & (after == 0)))
        counts["overflow"] += int(np.count_nonzero(np.isinf(after)))
    return counts


def _convert(
    fields: Fields, kernel: str, narrow: dace.typeclass, args: argparse.Namespace, case: dict[str, Any]
) -> Fields:
    """Measure only the one-time host conversion, not allocation or device transfer.

    :param fields: Full-width computation inputs.
    :param kernel: Select the read-only fields to convert.
    :param narrow: Storage precision.
    :param args: Benchmark options.
    :param case: Metadata shared with the kernel record.
    :returns: Input arguments with full-size storage changed only for the selected fields.
    """
    buffers = {name: np.empty_like(fields[name], dtype=narrow.type) for name in METRICS[kernel]}

    def convert() -> None:
        """Copy FP32 metrics into preallocated 16-bit host buffers."""
        for name, array in buffers.items():
            np.copyto(array, fields[name], casting="unsafe")

    with np.errstate(over="ignore", under="ignore"):
        samples = common.measure(convert, "cpu", args.repetitions)
    ranges = {name: _ranges(fields[name], array) for name, array in buffers.items()}
    common.record(
        args.output, "stencil", samples, phase="conversion", route="numpy_host", ranges=json.dumps(ranges), **case
    )
    if any(counts["overflow"] for counts in ranges.values()):
        raise ValueError(f"Metric conversion overflow; refusing to time non-finite arithmetic: {ranges}")
    return fields | buffers


def _reference(kernel: str, fields: Fields, start: int, stop: int, dtype: np.dtype) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate one slab from the exact stored inputs, widening only after loading a value.

    :param kernel: Operation under test.
    :param fields: Host input storage, including any narrowed arrays.
    :param start: First output plane.
    :param stop: Exclusive end plane.
    :param dtype: Output and metric computation precision.
    :returns: Rounded NumPy result and the sum of absolute product magnitudes for an FMA-aware bound.
    """
    if kernel == SEVEN:
        u = fields["u"][start : stop + 2]
        neighbors = (
            u[1:-1, 1:-1, 1:-1],
            u[1:-1, 1:-1, :-2],
            u[1:-1, 1:-1, 2:],
            u[1:-1, :-2, 1:-1],
            u[1:-1, 2:, 1:-1],
            u[:-2, 1:-1, 1:-1],
            u[2:, 1:-1, 1:-1],
        )
        total = np.zeros_like(neighbors[0])
        magnitude = np.zeros_like(total)
        for name, neighbor in zip(COEFFICIENTS, neighbors, strict=True):
            term = fields[name][start:stop].astype(dtype, copy=False) * neighbor
            total += term
            magnitude += np.abs(term)
        return total, magnitude

    if kernel == TRIAD:
        first = fields["x"][start:stop]
        second = np.multiply(3, fields["y"][start:stop], dtype=np.float64)
        return first + second, np.abs(first) + np.abs(second)

    # compute_contravariant_correction_numpy in C2SM/icon4py:
    # model/atmosphere/dycore/tests/dycore/stencil_tests/test_compute_contravariant_correction.py
    # vn * ddxn_z_full + vt * ddxt_z_full. Only vn is FP64 in mixed mode.
    first = fields["vn"][start:stop] * fields["ddxn_z_full"][start:stop].astype(dtype, copy=False)
    second = fields["vt"][start:stop] * fields["ddxt_z_full"][start:stop].astype(dtype, copy=False)
    return (first + second).astype(dtype, copy=False), np.abs(first) + np.abs(second)


def _check(kernel: str, fields: Fields, out: Any, reference: np.ndarray | None) -> tuple[float, float]:
    """Gate timing on agreement with NumPy and accumulate errors without wide device staging.

    :param kernel: Operation under test.
    :param fields: Inputs used by the compiled graph.
    :param out: Resident result, already synchronized.
    :param reference: FP64 NumPy output, populated by the FP64 run; omitted for triad.
    :returns: Relative L2 and maximum absolute error against FP64 NumPy.
    """
    error_sq = norm_sq = maximum = 0.0
    info = np.finfo(out.dtype)
    for start in range(0, len(out), SLAB):
        stop = min(start + SLAB, len(out))
        actual = out[start:stop]
        if not isinstance(actual, np.ndarray):
            actual = actual.get()
        expected, magnitude = _reference(kernel, fields, start, stop, out.dtype)
        # Both NumPy and the kernel round, but a contracted multiply-add rounds only once.
        tolerance = (16 if kernel == SEVEN else 4) * info.eps * magnitude + 16 * info.smallest_subnormal
        finite = np.isfinite(actual).all() and np.isfinite(expected).all()
        if not finite or not np.all(np.abs(actual - expected) <= tolerance):
            raise AssertionError(f"{kernel} {out.dtype} differs from NumPy in planes [{start}, {stop}); no timing")
        if reference is not None:
            if out.dtype == np.float64:
                reference[start:stop] = expected
            expected = reference[start:stop]
        delta = np.subtract(actual, expected, dtype=np.float64)
        maximum = max(maximum, float(np.max(np.abs(delta))))
        error_sq += np.einsum("ijk,ijk->", delta, delta)
        norm_sq += np.einsum("ijk,ijk->", expected, expected)
    if not norm_sq and error_sq:
        raise ValueError("Nonzero output error against an all-zero reference")
    return float(np.sqrt(error_sq / norm_sq)) if norm_sq else 0.0, maximum


def _run(
    args: argparse.Namespace,
    kernel: str,
    size: int,
    precision: str,
    narrow: dace.typeclass | None,
    fields: Fields,
    source: str,
    reference: np.ndarray | None,
    triad: float | None = None,
    baseline: float | None = None,
) -> tuple[float, float]:
    """Check and measure one configuration. Only resident kernel launches enter the timed loop.

    :param args: Benchmark options.
    :param kernel: Operation to measure.
    :param size: Number of output planes.
    :param precision: Computation precision, including the ICON mixed option.
    :param narrow: Optional storage type for static fields.
    :param fields: Computation inputs before narrowing.
    :param source: Static field provenance.
    :param reference: FP64 NumPy result buffer, except for triad.
    :param triad: Measured bandwidth in GB/s at this size.
    :param baseline: Median time of the corresponding unnarrowed configuration.
    :returns: Median milliseconds and effective GB/s.
    """
    variant = precision if narrow is None else f"{precision}_{narrow.to_string()}"
    shape = (size, SIDE, SIDE)
    points = size * SIDE * SIDE
    case = dict(kernel=kernel, variant=variant, size=size, points=points, device=args.device, data_source=source)
    if narrow is not None:
        fields = _convert(fields, kernel, narrow, args, case)
    graph = build(kernel, size, precision, narrow, args.device)
    compiled = graph.compile()
    dtype = graph.arrays["out"].dtype.type
    if args.device == "cpu":
        resident = fields
        out = np.full(shape, np.nan, dtype=dtype)
    else:
        import cupy as cp

        # CuPy need not support BF16: transfer its raw bits, never a float32 staging array.
        resident = {
            name: cp.asarray(arr.view(np.uint16) if arr.dtype == ml_dtypes.bfloat16 else arr)
            for name, arr in fields.items()
        }
        out = cp.full(shape, np.nan, dtype=dtype)
        cp.cuda.runtime.deviceSynchronize()
    call = partial(compiled.fast_call, *compiled.construct_arguments(**resident, out=out), do_gpu_check=True)
    call()
    if args.device != "cpu":
        cp.cuda.runtime.deviceSynchronize()
    relative, maximum = _check(kernel, fields, out, reference)
    samples = common.measure(call, args.device, args.repetitions)
    ms = median(samples)
    traffic = out.dtype.itemsize + sum(a.dtype.itemsize for a in fields.values())
    bandwidth = traffic * points / (ms * 1e6)
    common.record(
        args.output,
        "stencil",
        samples,
        **case,
        phase="kernel",
        route="dace",
        relative_l2=relative,
        max_error=maximum,
        bytes_per_point=traffic,
        gb_s=bandwidth,
        triad_fraction=bandwidth / triad if triad is not None else 1.0,
        speedup=baseline / ms if baseline is not None else 1.0,
    )
    return ms, bandwidth


def _sweep(args: argparse.Namespace, kernel: str, size: int, triad: float, mi300a: bool) -> None:
    """Validate FP64 first and reuse its reference across all variants of this problem.

    :param args: Benchmark options.
    :param kernel: Seven-point or ICON stencil.
    :param size: Number of planes.
    :param triad: Same-size FP32 triad GB/s.
    :param mi300a: Enforce the Tuolumne performance stop before proceeding to ICON.
    """
    fields, source = _inputs(kernel, size, args.metrics)
    reference = np.empty((size, SIDE, SIDE), dtype=np.float64)
    _run(args, kernel, size, "fp64", None, fields, source, reference, triad)
    # Release each FP64 field as it is converted, retaining only ICON's mixed-precision vn.
    vn = fields.get("vn")
    for name in fields:
        fields[name] = fields[name].astype(np.float32)
    for precision in ("fp32", "mixed") if kernel == ICON else ("fp32",):
        if precision == "mixed":
            fields["vn"] = vn
        baseline, bandwidth = _run(args, kernel, size, precision, None, fields, source, reference, triad)
        for narrow in (dace.float16, dace.bfloat16):
            ms, gb_s = _run(args, kernel, size, precision, narrow, fields, source, reference, triad, baseline)
            if mi300a and kernel == SEVEN and baseline / ms < 1.2:
                raise RuntimeError(
                    f"MI300A seven-point size {size} {narrow.to_string()} speedup {baseline / ms:.3f}x < 1.2x. "
                    f"Stopped before ICON: investigate bandwidth first (FP32 {bandwidth / triad:.1%}, "
                    f"narrow {gb_s / triad:.1%} of triad)."
                )


def main() -> None:
    """Run the CPU smoke check or the complete CUDA/HIP benchmark from the checkout root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "hip"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, help="Plane counts (default: 4096 8192 16384)")
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--smoke", action="store_true", help="Use small defaults and permit short runs")
    parser.add_argument("--metrics", type=Path, help="Local NPZ: ddxn_z_full and ddxt_z_full; otherwise synthetic")
    args = parser.parse_args()
    if args.device == "cpu":
        args.smoke = True
    if args.sizes is None:
        args.sizes = [2] if args.smoke else [4096, 8192, 16384]
    if args.repetitions is None:
        args.repetitions = 2 if args.smoke else 30
    if args.repetitions < 1 or min(args.sizes) < 1 or max(args.sizes) > 65535:
        parser.error("Require positive repetitions and 1 to 65535 planes (GPU grid z)")
    if not args.smoke and (len(set(args.sizes)) < 3 or min(args.sizes) < 4096 or args.repetitions < 30):
        parser.error("Full runs require three distinct sizes >= 4096 and at least 30 repetitions")
    mi300a = False
    if args.device != "cpu":
        import cupy as cp

        if bool(cp.cuda.runtime.is_hip) != (args.device == "hip"):
            parser.error("CuPy runtime does not match --device")
        Config.set("compiler", "cuda", "backend", value=args.device)
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
        mi300a = "MI300A" in str(props["name"]).upper()

    triads = {}
    for size in args.sizes:
        fields, source = _inputs(TRIAD, size, None)
        _, triads[size] = _run(args, TRIAD, size, "fp32", None, fields, source, None)
        del fields
        _sweep(args, SEVEN, size, triads[size], mi300a)
    # No ICON graph is built until every size has passed the 7-point gate.
    for size in args.sizes:
        _sweep(args, ICON, size, triads[size], mi300a)


if __name__ == "__main__":
    main()
