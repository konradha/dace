# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Block-scaled Lt routing without a toolkit, and numerical conformance on the target device."""

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType

import numpy as np
import pytest
from block_scaled_layout_test import tiled_scales
from block_scaled_matmul_test import FP8, INPUTS, _product, _wire, make_sdfg
from block_scaled_reference import PRESETS, check_result, quantize

import dace
from dace.codegen.common import get_gpu_backend
from dace.libraries.blas import BlockScaledMatMul
from dace.libraries.blas.blas_helpers import connect_scale
from dace.libraries.blas.block_formats import FORMATS
from dace.libraries.blas.block_scaled_layout import tiled_shape

GPU = dace.StorageType.GPU_Global
LT_CALL = {"cuda": "__dace_cublaslt.matmul(", "hip": "__dace_hipblaslt.matmul("}
LT_IMPLEMENTATION = {"cuda": "cuBLASLt", "hip": "hipBLASLt"}
MX_PRESETS = tuple(preset for preset in PRESETS if preset != "nvfp4")


@contextmanager
def _codegen(backend: str) -> Iterator[None]:
    """Generate for Blackwell or gfx950 without probing the build machine or caching the test backend."""
    with dace.config.temporary_config():
        dace.Config.set("compiler", "cuda", "backend", value=backend)
        dace.Config.set("compiler", "cuda", backend + "_arch", value="gfx950" if backend == "hip" else "100")
        get_gpu_backend.cache_clear()
        try:
            yield
        finally:
            get_gpu_backend.cache_clear()


def _expand_lt(sdfg: dace.SDFG, count: int = 1) -> list[str]:
    """Require the actual stream-aware vendor calls in the graph about to be compiled."""
    sdfg.expand_library_nodes()
    lt_call = LT_CALL[get_gpu_backend()]
    calls = [
        node.code.as_string
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet) and lt_call in node.code.as_string
    ]
    assert len(calls) == count
    assert all("__dace_current_stream" in call for call in calls)
    return calls


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("implementation", ["cuBLASLt", "cuBLAS"])
def test_cuda_codegen(preset: str, implementation: str) -> None:
    """Check the final format after routing, not just the implementation on the outer node."""
    sdfg = make_sdfg(preset, 32, 48, 64, implementation, low_first=preset != "nvfp4", storage=GPU)
    if preset in FP8:
        for name in ("a", "b"):
            sdfg.arrays[name].dtype = FP8[preset]
    elif preset == "nvfp4":
        for name in ("sa", "sb"):
            sdfg.arrays[name].dtype = dace.float8_e4m3fn
    with _codegen("cuda"):
        # An unpinned widened product would silently pick pure here.
        dace.Config.set("library", "blas", "default_implementation", value="pure")
        _expand_lt(sdfg)
        code = "\n".join(file.clean_code for file in sdfg.generate_code())
    assert LT_CALL["cuda"] in code
    assert "CUDA_R_32F" in code
    if preset == "nvfp4":
        assert "CUDA_R_4F_E2M1" in code
        assert "CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3" in code
    else:
        input_type = "CUDA_R_8F_E5M2" if preset == "mxfp8_e5m2" else "CUDA_R_8F_E4M3"
        assert input_type in code
        assert "CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0" in code

    # Both scales need tiling. MXFP4/6 also widen both operands, and high-first NVFP4
    # swaps both operands' nibbles (a permutation invisible in the dot product).
    schedules = [node.schedule for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    maps_per_operand = 1 if preset in FP8 else 2
    assert schedules == [dace.ScheduleType.GPU_Device] * (2 * maps_per_operand)


@pytest.mark.parametrize(
    "preset,implementation,layout,low_first,dtype,output_type",
    [
        ("mxfp8_e4m3", "hipBLASLt", "plain", True, dace.float32, "HIP_R_32F"),
        ("mxfp8_e5m2", "hipBLAS", "native", True, dace.float16, "HIP_R_16F"),
        ("mxfp4", "rocBLAS", "plain", True, dace.bfloat16, "HIP_R_16BF"),
        ("mxfp4", "hipBLASLt", "native", False, dace.float32, "HIP_R_32F"),
        ("mxfp6_e2m3", "hipBLAS", "plain", True, dace.float32, "HIP_R_32F"),
        ("mxfp6_e3m2", "rocBLAS", "native", True, dace.float16, "HIP_R_16F"),
    ],
)
def test_hip_codegen(
    preset: str, implementation: str, layout: str, low_first: bool, dtype: dace.dtypes.typeclass, output_type: str
) -> None:
    """Check OCP types, GPU conversions and plain scale order through both aliases and the library default."""
    sdfg = make_sdfg(preset, 32, 48, 128, implementation, dtype, low_first=low_first, storage=GPU)
    node, _ = _product(sdfg)
    node.scale_layout = layout
    if preset in FP8:
        for name in ("a", "b"):
            sdfg.arrays[name].dtype = FP8[preset]
    with _codegen("hip"):
        if implementation == "rocBLAS" and preset == "mxfp4":
            node.implementation = None
            dace.Config.set("library", "blas", "default_implementation", value=implementation)
        else:
            dace.Config.set("library", "blas", "default_implementation", value="pure")
        (call,) = _expand_lt(sdfg)
        code = "\n".join(file.clean_code for file in sdfg.generate_code())
    # Both MXFP6 formats reach the same product as MXFP8 E4M3.
    input_type = {
        "mxfp4": "static_cast<hipDataType>(HIP_R_4F_E2M1_EXT)",
        "mxfp8_e5m2": "HIP_R_8F_E5M2",
    }.get(preset, "HIP_R_8F_E4M3")
    assert LT_CALL["hip"] in code
    assert f"{input_type}, {output_type}" in call
    assert "HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0" in call
    assert "CUDA_R_" not in call and "CUBLASLT_" not in call

    # Neither layout needs scale conversion. Only widening and nibble swaps need a map per operand.
    # Swapping both operands preserves their dot product, so the numerical test cannot detect a missing swap.
    widen = preset.startswith("mxfp6")
    maps = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    assert len(maps) == (2 if widen or not low_first else 0)
    assert all(node.schedule == dace.ScheduleType.GPU_Device for node in maps)
    if widen:
        assert code.count("& 0x3f") >= 2, "both FP6 inputs must ignore the upper two bits"


def test_hip_symbolic_codegen() -> None:
    """Preserve the runtime dimensions for the native checks even through an exact FP6 widening."""
    m, n, k = (dace.symbol(name) for name in ("RowsA", "RowsB", "Width"))
    sdfg = make_sdfg("mxfp6_e2m3", m, n, k, "hipBLASLt")
    with _codegen("hip"):
        _expand_lt(sdfg)
        code = "\n".join(file.clean_code for file in sdfg.generate_code())
    assert re.search(r"__dace_hipblaslt\.matmul\([^;]*\bRowsA\b[^;]*\bRowsB\b[^;]*\bWidth\b", code)
    assert "HIP_R_8F_E4M3" in code


@pytest.mark.parametrize(
    "m,n,k,reason",
    [
        (0, 48, 128, "positive|16"),
        (32, 0, 128, "positive|16"),
        (32, 48, 0, "positive|128"),
        (17, 48, 128, "16"),
        (32, 47, 128, "16"),
        (32, 48, 96, "128"),
        # A symbolic dimension must not defer validation of the other two.
        (dace.symbol("RowsA"), 47, 128, "16"),
        (32, dace.symbol("RowsB"), 64, "128"),
        (17, 48, dace.symbol("Width"), "16"),
        # Exactly 4 GiB in A, B (one byte per element), or C (four bytes per element).
        (2**16, 16, 2**16, "4 GiB"),
        (16, 2**16, 2**16, "4 GiB"),
        (2**15, 2**15, 128, "4 GiB"),
    ],
)
def test_hip_reject_invalid_extent(
    m: int | dace.symbol, n: int | dace.symbol, k: int | dace.symbol, reason: str
) -> None:
    """Reject each known violation independently, before allocating or widening the operands."""
    sdfg = make_sdfg("mxfp6_e3m2", m, n, k, "hipBLAS", storage=GPU)
    node, state = _product(sdfg)
    with _codegen("hip"), pytest.raises(ValueError, match=reason):
        node.implementations[node.implementation].expansion(node, state, sdfg)


@pytest.mark.parametrize("implementation", ["hipBLASLt", "hipBLAS", "rocBLAS"])
def test_hip_reject_nvfp4(implementation: str) -> None:
    """Neither native MXFP4 nor widening implements NVFP4's block-16 UE4M3 semantics."""
    sdfg = make_sdfg("nvfp4", 32, 48, 128, implementation, storage=GPU)
    node, state = _product(sdfg)
    with _codegen("hip"), pytest.raises(ValueError, match="dequant"):
        node.implementations[implementation].expansion(node, state, sdfg)


def test_hip_reject_cuda_native_layout() -> None:
    """A native HIP scale matrix must still have one row per operand row, not 128-row tile padding."""
    sdfg = make_sdfg("mxfp4", 32, 48, 128, "hipBLASLt", storage=GPU)
    node, state = _product(sdfg)
    node.scale_layout = "native"
    for connector in ("_a_scale", "_b_scale"):
        (edge,) = state.edges_by_connector(node, connector)
        tiled = dace.data.Array(dace.uint8, (128, 4), storage=GPU)
        sdfg.arrays[edge.data.data] = tiled
        edge.data.subset = dace.subsets.Range.from_array(tiled)
    with _codegen("hip"), pytest.raises(ValueError, match="scale"):
        node.implementations[node.implementation].expansion(node, state, sdfg)


def test_library_default_and_native_opt_in() -> None:
    """The library-wide alias honors explicit native MXFP4 instead of widening it to E4M3."""
    sdfg = make_sdfg("mxfp4", 32, 48, 128, dtype=dace.float16)
    node, _ = _product(sdfg)
    node.implementation = None
    node.native_mxfp4 = True
    with _codegen("cuda"):
        dace.Config.set("library", "blas", "default_implementation", value="cuBLAS")
        _expand_lt(sdfg)
        code = "\n".join(file.clean_code for file in sdfg.generate_code())
    assert "CUDA_R_4F_E2M1" in code
    assert "CUDA_R_16F" in code
    assert "CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0" in code


@pytest.mark.parametrize("preset", ["mxfp8_e4m3", "mxfp4"])
def test_native_rejects_plain_scales(preset: str) -> None:
    """A 129-by-5 plain buffer cannot hold the 256-by-8 physical layout, even through widening."""
    sdfg = make_sdfg(preset, 129, 144, 160, "cuBLASLt", storage=GPU)
    node, state = _product(sdfg)
    node.scale_layout = "native"
    with _codegen("cuda"), pytest.raises(ValueError, match="scale|native"):
        node.implementations[node.implementation].expansion(node, state, sdfg)


@pytest.mark.parametrize(
    "backend,preset", [("cuda", "nvfp4"), ("hip", "mxfp4"), ("cuda", "mxfp6_e2m3"), ("hip", "mxfp6_e2m3")]
)
def test_reject_device_alpha(backend: str, preset: str) -> None:
    """A device pointer is not a host BLAS scalar, including on the widened route."""
    sdfg = make_sdfg(preset, 32, 48, 128, LT_IMPLEMENTATION[backend], storage=GPU)
    sdfg.add_array("alpha", [1], dace.float32, storage=GPU)
    node, state = _product(sdfg)
    node.alpha = connect_scale(sdfg, state, node, "alpha", "alpha")
    with _codegen(backend), pytest.raises(ValueError, match="host.*alpha"):
        node.implementations[node.implementation].expansion(node, state, sdfg)


def _gpu() -> ModuleType:
    """Allow non-target CI to skip, but never turn a missing device on a required run into a pass."""
    required = os.environ.get("DACE_LOWP_REQUIRE_GPU") == "1"
    if required:
        import cupy as cp
    else:
        cp = pytest.importorskip("cupy")
    reason = None
    if not cp.is_available():
        reason = "BLASLt block scaling requires an available GPU"
    elif cp.cuda.runtime.is_hip:
        arch = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["gcnArchName"]
        if isinstance(arch, bytes):
            arch = arch.decode()
        # HIP may append target features, e.g. gfx950:sramecc+:xnack-.
        if arch.partition(":")[0] != "gfx950":
            reason = f"hipBLASLt block scaling requires gfx950, got {arch}"
    elif int(cp.cuda.Device().compute_capability) < 100:
        reason = "cuBLASLt block scaling requires a CUDA device of compute capability 10.0 or newer"
    if reason:
        if required:
            pytest.fail(reason)
        pytest.skip(reason)
    assert get_gpu_backend() == ("hip" if cp.cuda.runtime.is_hip else "cuda")
    return cp


def _operands(
    preset: str, m: int, n: int, k: int, low_first: bool, seed: int
) -> tuple[dict[str, np.ndarray], np.float32]:
    """Choose independent nonperiodic block magnitudes on both sides of a rectangular product."""
    rng = np.random.default_rng(seed)
    block = FORMATS[preset].block_size
    offsets = np.arange(k // block, dtype=np.uint8) if get_gpu_backend() == "hip" else None
    raw = {}
    alpha = np.float32(1)
    for name, rows in (("a", m), ("b", n)):
        values = rng.standard_normal((rows, k // block, block), dtype=np.float32)
        np.ldexp(values, rng.integers(-2, 3, size=(*values.shape[:2], 1)), out=values)
        raw[name], scales, factor = quantize(values.reshape(rows, k), preset, low_first)
        if offsets is not None:
            # Give each block a distinct E8M0 exponent without increasing the row's peak scale.
            # Shuffle each row independently so an incorrect scale order changes the product.
            np.subtract(scales.max(axis=1, keepdims=True), offsets, out=scales)
            rng.permuted(scales, axis=1, out=scales)
        raw["s" + name] = scales
        alpha *= factor
        if preset.startswith("mxfp6"):
            raw[name] |= 0xC0
    return raw, alpha


def _with_pure(sdfg: dace.SDFG, resident: bool) -> None:
    """Compile an independent FP32 host reference alongside Lt, sharing the same runtime alpha."""
    node, state = _product(sdfg)
    sdfg.add_scalar("alpha", dace.float32)
    node.alpha = connect_scale(sdfg, state, node, "alpha", "alpha")
    pure = BlockScaledMatMul("reference", node.preset, fp4_low_nibble_first=node.fp4_low_nibble_first)
    pure.implementation = "pure"
    if resident:
        inputs = {}
        for connector, name in INPUTS.items():
            inputs[connector] = "host_" + name
            sdfg.add_array(inputs[connector], sdfg.arrays[name].shape, dace.uint8)
    else:
        inputs = INPUTS
    sdfg.add_array("reference_c", sdfg.arrays["c"].shape, dace.float32)
    _wire(state, pure, inputs, "reference_c")
    pure.alpha = connect_scale(sdfg, state, pure, "alpha", "alpha")


def _check_error(error: RuntimeError, preset: str, m: int, n: int, k: int) -> None:
    """Require the original row-major dimensions and a user-actionable alternative."""
    text = str(error)
    vendor = LT_IMPLEMENTATION[get_gpu_backend()]
    assert f"{vendor} {preset} M={m}, N={n}, K={k}:" in text
    assert "dequant" in text


@pytest.mark.gpu
@pytest.mark.parametrize("preset", [*MX_PRESETS, "native_fp4"])
@pytest.mark.parametrize("resident", [False, True], ids=["host-small", "device-large"])
def test_lt_product(preset: str, resident: bool) -> None:
    """Exercise every supported route, including both FP4 byte orders and two alphas per binary."""
    cp = _gpu()
    backend = get_gpu_backend()
    hip = backend == "hip"
    # CUDA's extra native product is NVFP4. HIP uses MXFP4 with native scales and half output.
    native_fp4 = preset == "native_fp4"
    dtype = dace.float32
    if native_fp4:
        preset = "mxfp4" if hip else "nvfp4"
        if hip or not resident:
            dtype = dace.float16
    elif preset == "mxfp4" and not resident:
        dtype = dace.bfloat16

    block = FORMATS[preset].block_size
    if resident:
        m, n, k = 144, 176, 12 * block
        implementation = LT_IMPLEMENTATION[backend]
    else:
        m, n, k = 64, 96, 128 if hip else 2 * block
        implementation = "hipBLAS" if hip else "cuBLAS"

    low_first = resident or preset not in ("mxfp4", "nvfp4")
    raw, factor = _operands(preset, m, n, k, low_first, seed=k)
    sdfg = make_sdfg(
        preset,
        m,
        n,
        k,
        implementation,
        dtype,
        low_first=low_first,
        storage=GPU if resident else dace.StorageType.Default,
    )
    if hip and native_fp4:
        node, _ = _product(sdfg)
        node.scale_layout = "native"
    _with_pure(sdfg, resident)
    _expand_lt(sdfg)
    compiled = sdfg.compile()
    if resident:
        args = {name: cp.asarray(value) for name, value in raw.items()}
        args.update({"host_" + name: value for name, value in raw.items()})
    else:
        args = raw
    c = (cp if resident else np).empty((m, n), dtype=dtype.type)
    pure = np.empty((m, n), np.float32)
    for run, multiplier in enumerate((-1.375, 0.875)):
        alpha = np.float32(multiplier * factor)
        c.fill(np.nan)
        pure.fill(np.nan)
        if resident:
            cp.cuda.get_current_stream().synchronize()
        try:
            compiled(**args, alpha=alpha, c=c, reference_c=pure)
        except RuntimeError as error:
            # E5 x E5 is not a documented cuBLASLt combination. A launch, compilation,
            # descriptor or resource failure is NOT an unsupported heuristic result.
            if hip or preset != "mxfp8_e5m2" or run != 0:
                raise
            _check_error(error, preset, m, n, k)
            assert re.search(
                r"cublasLtMatmulAlgoGetHeuristic(?: candidate)?: status=(?:NO_ALGORITHM|CUBLAS_STATUS_NOT_SUPPORTED)\b",
                str(error),
            )
            return
        actual = c.get() if resident else c
        check_result(actual, **raw, preset=preset, alpha=alpha, low_first=low_first, pure=pure)


def _parallel_products() -> dace.SDFG:
    """Build two disconnected components sharing a program-state Lt wrapper but no data."""
    backend = get_gpu_backend()
    # CUDA pads a partial third scale tile. HIP needs whole groups of four blocks.
    m, n = 144, 176
    blocks = 12 if backend == "hip" else 10
    k = blocks * FORMATS["mxfp8_e4m3"].block_size
    sdfg = dace.SDFG("parallel_native_products_" + backend)
    state = sdfg.add_state()
    sa, sb = (m, blocks), (n, blocks)
    if backend == "cuda":
        sa, sb = tiled_shape(*sa), tiled_shape(*sb)
    shapes = {"a": (m, k), "sa": sa, "b": (n, k), "sb": sb}
    for suffix in ("0", "1"):
        for name, shape in shapes.items():
            sdfg.add_array(name + suffix, shape, dace.uint8, storage=GPU)
        sdfg.add_array("c" + suffix, (m, n), dace.float32, storage=GPU)
        node = BlockScaledMatMul("product" + suffix, "mxfp8_e4m3", scale_layout="native", alpha=-0.75)
        node.implementation = LT_IMPLEMENTATION[backend]
        _wire(state, node, {key: name + suffix for key, name in INPUTS.items()}, "c" + suffix)
    _expand_lt(sdfg, count=2)
    return sdfg


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_native_multistream_codegen(backend: str) -> None:
    """Require two real streams and no scale conversion kernels for native arguments."""
    with _codegen(backend):
        dace.Config.set("compiler", "cuda", "gpu_stream_scheduler", value="per_component")
        sdfg = _parallel_products()
        assert not any(isinstance(node, dace.nodes.MapEntry) for node, _ in sdfg.all_nodes_recursive())
        code = "\n".join(file.clean_code for file in sdfg.generate_code())
    # Check which stream each call uses, independently of how the GPU context is accessed.
    streams = re.findall(r"\b__dace_current_stream\s*=\s*[^;]*?\bstreams\s*\[\s*(\d+)\s*\]", code)
    assert len(set(streams)) == 2, streams


@pytest.mark.gpu
def test_parallel_native_and_alignment() -> None:
    """Check pointer offsets at the native boundary, then reuse the wrapper on two streams."""
    cp = _gpu()
    backend = get_gpu_backend()
    with dace.config.temporary_config():
        dace.Config.set("compiler", "cuda", "gpu_stream_scheduler", value="per_component")
        dace.Config.set("compiler", "allow_view_arguments", value=True)
        sdfg = _parallel_products()
        m, k = sdfg.arrays["a0"].shape
        n = sdfg.arrays["b0"].shape[0]
        compiled = sdfg.compile()
        inputs = [_operands("mxfp8_e4m3", m, n, k, True, seed)[0] for seed in range(2)]
        args = {}
        for i, raw in enumerate(inputs):
            for name, value in raw.items():
                if backend == "cuda" and name.startswith("s"):
                    value = tiled_scales(value)
                # Meet the advertised 16-byte guarantee, not the heuristic's default 256.
                buf = cp.empty(value.size + 16, dtype=cp.uint8)
                view = buf[16:].reshape(value.shape)
                view.set(value)
                args[f"{name}{i}"] = view
            args[f"c{i}"] = cp.empty((m, n), dtype=cp.float32)
        bad = cp.empty(args["sa0"].size + 1, dtype=cp.uint8)[1:].reshape(args["sa0"].shape)
        cp.cuda.get_current_stream().synchronize()
        with pytest.raises(RuntimeError, match="pointer alignment: status=INVALID_VALUE") as exc:
            compiled(**{**args, "sa0": bad})
        _check_error(exc.value, "mxfp8_e4m3", m, n, k)
        for _ in range(3):
            for i in range(2):
                args[f"c{i}"].fill(cp.nan)
            cp.cuda.get_current_stream().synchronize()
            compiled(**args)
            for i, raw in enumerate(inputs):
                check_result(args[f"c{i}"].get(), **raw, preset="mxfp8_e4m3", alpha=-0.75)


@pytest.mark.gpu
@pytest.mark.parametrize("mx4", [True, False], ids=["mxfp4", "nvfp4-or-hip-fp8"])
def test_native_constraints(mx4: bool) -> None:
    """Check native capability and pitch errors on CUDA, dynamic dimensions on HIP."""
    cp = _gpu()
    if get_gpu_backend() == "hip":
        preset = "mxfp4" if mx4 else "mxfp8_e4m3"
        rows = dace.symbol("Rows")
        width = 128 if mx4 else dace.symbol("Width")
        sdfg = make_sdfg(preset, rows, 96, width, "hipBLASLt", storage=GPU)
        _expand_lt(sdfg)
        compiled = sdfg.compile()

        def run(m: int, k: int) -> None:
            raw, _ = _operands(preset, m, 96, k, True, seed=3)
            args = {name: cp.asarray(value) for name, value in raw.items()}
            if not mx4:
                args["Width"] = k
            c = cp.empty((m, 96), dtype=cp.float32)
            cp.cuda.get_current_stream().synchronize()
            compiled(**args, Rows=m, c=c)
            check_result(c.get(), **raw, preset=preset)

        # Reject a partial row tile for FP4 or a partial group of four scales for FP8.
        m, k = (63, 128) if mx4 else (64, 96)
        with pytest.raises(RuntimeError, match="shape: status=INVALID_VALUE") as exc:
            run(m, k)
        _check_error(exc.value, preset, m, 96, k)
        # Reuse the same compiled graph after the shape error.
        run(64, 128)
        return

    preset, k = ("mxfp4", 128) if mx4 else ("nvfp4", 16)
    m, n = 64, 96
    sdfg = make_sdfg(preset, m, n, k, "cuBLASLt", storage=GPU)
    node, _ = _product(sdfg)
    node.native_mxfp4 = preset == "mxfp4"
    _expand_lt(sdfg)
    compiled = sdfg.compile()
    raw, _ = _operands(preset, m, n, k, True, seed=3)
    args = {name: cp.asarray(value) for name, value in raw.items()}
    c = cp.empty((m, n), dtype=cp.float32)
    cp.cuda.get_current_stream().synchronize()
    if preset == "mxfp4" and int(cp.cuda.Device().compute_capability) == 107:
        compiled(**args, c=c)
        check_result(c.get(), **raw, preset=preset)
    else:
        message = "compute capability: status=NOT_SUPPORTED" if preset == "mxfp4" else "shape: status=INVALID_VALUE"
        with pytest.raises(RuntimeError, match=message) as exc:
            compiled(**args, c=c)
        _check_error(exc.value, preset, m, n, k)
        if preset == "mxfp4":
            assert "10.7" in str(exc.value)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
