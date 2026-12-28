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
from block_scaled_reference import PRESETS, check_result, decode, quantize

import dace
from dace.codegen.common import get_gpu_backend
from dace.libraries.blas import BlockScaledMatMul
from dace.libraries.blas.blas_helpers import connect_scale

GPU = dace.StorageType.GPU_Global
LT_CALL = "__dace_cublaslt.matmul("


@contextmanager
def _cuda_codegen() -> Iterator[None]:
    """Generate for Blackwell without probing the build machine or changing its cached backend."""
    with dace.config.temporary_config():
        dace.Config.set("compiler", "cuda", "backend", value="cuda")
        dace.Config.set("compiler", "cuda", "cuda_arch", value="100")
        get_gpu_backend.cache_clear()
        try:
            yield
        finally:
            get_gpu_backend.cache_clear()


def _expand_lt(sdfg: dace.SDFG, count: int = 1) -> None:
    """Require the actual stream-aware vendor calls in the graph about to be compiled."""
    sdfg.expand_library_nodes()
    calls = [
        node.code.as_string
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet) and LT_CALL in node.code.as_string
    ]
    assert len(calls) == count
    assert all("__dace_current_stream" in call for call in calls)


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
    with _cuda_codegen():
        # An unpinned widened product would silently pick pure here.
        dace.Config.set("library", "blas", "default_implementation", value="pure")
        _expand_lt(sdfg)
        code = "\n".join(file.clean_code for file in sdfg.generate_code())
    assert LT_CALL in code
    assert "CUDA_R_32F" in code
    if preset == "nvfp4":
        assert "CUDA_R_4F_E2M1" in code and "CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3" in code
    else:
        assert ("CUDA_R_8F_E5M2" if preset == "mxfp8_e5m2" else "CUDA_R_8F_E4M3") in code
        assert "CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0" in code
    maps = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    # Reversing *both* operands preserves the product. Require the two high-first NVFP4
    # repacking maps here, in addition to the tiling maps, just as MXFP4/6 need two widenings.
    assert len(maps) == (2 if preset in FP8 else 4)
    assert all(node.schedule == dace.ScheduleType.GPU_Device for node in maps)


def test_library_default_and_native_opt_in() -> None:
    """The library-wide alias honors explicit native MXFP4 instead of widening it to E4M3."""
    sdfg = make_sdfg("mxfp4", 32, 48, 128, dtype=dace.float16)
    node, _ = _product(sdfg)
    node.implementation = None
    node.native_mxfp4 = True
    with _cuda_codegen():
        dace.Config.set("library", "blas", "default_implementation", value="cuBLAS")
        _expand_lt(sdfg)
        code = "\n".join(file.clean_code for file in sdfg.generate_code())
    assert "CUDA_R_4F_E2M1" in code and "CUDA_R_16F" in code
    assert "CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0" in code


@pytest.mark.parametrize("preset", ["mxfp8_e4m3", "mxfp4"])
def test_native_rejects_plain_scales(preset: str) -> None:
    """A 129-by-5 plain buffer cannot hold the 256-by-8 physical layout, even through widening."""
    sdfg = make_sdfg(preset, 129, 144, 160, "cuBLASLt", storage=GPU)
    node, state = _product(sdfg)
    node.scale_layout = "native"
    with _cuda_codegen(), pytest.raises(ValueError, match="scale|native"):
        node.implementations[node.implementation].expansion(node, state, sdfg)


@pytest.mark.parametrize("preset", ["nvfp4", "mxfp6_e2m3"])
def test_reject_device_alpha(preset: str) -> None:
    """A device pointer is not a host BLAS scalar, including on the widened route."""
    sdfg = make_sdfg(preset, 32, 48, 128, "cuBLASLt", storage=GPU)
    sdfg.add_array("alpha", [1], dace.float32, storage=GPU)
    node, state = _product(sdfg)
    node.alpha = connect_scale(sdfg, state, node, "alpha", "alpha")
    with _cuda_codegen(), pytest.raises(ValueError, match="host.*alpha"):
        node.implementations[node.implementation].expansion(node, state, sdfg)


def _cuda() -> ModuleType:
    """Allow non-target CI to skip, but never turn a missing device on a required run into a pass."""
    required = os.environ.get("DACE_LOWP_REQUIRE_GPU") == "1"
    if required:
        import cupy as cp
    else:
        cp = pytest.importorskip("cupy")
    if not cp.is_available() or cp.cuda.runtime.is_hip or int(cp.cuda.Device().compute_capability) < 100:
        reason = "cuBLASLt block scaling requires a CUDA device of compute capability 10.0 or newer"
        if required:
            pytest.fail(reason)
        pytest.skip(reason)
    assert get_gpu_backend() == "cuda"
    return cp


def _operands(
    preset: str, m: int, n: int, k: int, low_first: bool, seed: int
) -> tuple[dict[str, np.ndarray], np.float32]:
    """Choose independent nonperiodic block magnitudes on both sides of a rectangular product."""
    rng = np.random.default_rng(seed)
    block = 16 if preset == "nvfp4" else 32
    raw = {}
    alpha = np.float32(1)
    for name, rows in (("a", m), ("b", n)):
        values = rng.standard_normal((rows, k // block, block), dtype=np.float32)
        np.ldexp(values, rng.integers(-2, 3, size=(*values.shape[:2], 1)), out=values)
        raw[name], raw["s" + name], factor = quantize(values.reshape(rows, k), preset, low_first)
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
    inputs = INPUTS.copy()
    if resident:
        for connector, name in INPUTS.items():
            inputs[connector] = "host_" + name
            sdfg.add_array(inputs[connector], sdfg.arrays[name].shape, dace.uint8)
    sdfg.add_array("reference_c", sdfg.arrays["c"].shape, dace.float32)
    _wire(state, pure, inputs, "reference_c")
    pure.alpha = connect_scale(sdfg, state, pure, "alpha", "alpha")


def _check_error(error: RuntimeError, preset: str, m: int, n: int, k: int) -> None:
    """Require the original row-major dimensions and a user-actionable alternative."""
    text = str(error)
    assert f"cuBLASLt {preset} M={m}, N={n}, K={k}:" in text
    assert "dequant" in text


@pytest.mark.gpu
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("resident", [False, True], ids=["host-partial", "device-multitile"])
def test_lt_product(preset: str, resident: bool) -> None:
    """Exercise both partial tiles and two row tiles by three K tiles, with two alphas per binary."""
    cp = _cuda()
    block = 16 if preset == "nvfp4" else 32
    m, n, k = (144, 176, 12 * block) if resident else (64, 96, 2 * block)
    low_first = resident or preset not in ("mxfp4", "nvfp4")
    dtype = dace.float32
    if not resident:
        dtype = {"nvfp4": dace.float16, "mxfp4": dace.bfloat16}.get(preset, dtype)
    raw, factor = _operands(preset, m, n, k, low_first, seed=k)
    sdfg = make_sdfg(
        preset,
        m,
        n,
        k,
        "cuBLASLt" if resident else "cuBLAS",
        dtype,
        low_first=low_first,
        storage=GPU if resident else dace.StorageType.Default,
    )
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
    left = decode(raw["a"], raw["sa"], preset, low_first)
    right = decode(raw["b"], raw["sb"], preset, low_first)
    bound = (np.abs(left) @ np.abs(right).T) * (k * 2**-23)
    for multiplier in (-1.375, 0.875):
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
            if preset != "mxfp8_e5m2" or multiplier != -1.375:
                raise
            _check_error(error, preset, m, n, k)
            assert re.search(
                r"cublasLtMatmulAlgoGetHeuristic(?: candidate)?: status=(?:NO_ALGORITHM|CUBLAS_STATUS_NOT_SUPPORTED)\b",
                str(error),
            )
            return
        actual = c.get() if resident else c
        check_result(actual, **raw, preset=preset, alpha=alpha, low_first=low_first)
        check_result(pure, **raw, preset=preset, alpha=alpha, low_first=low_first)
        # Both accumulations get the FP32 allowance, but only Lt rounds to the destination type.
        delta = 2 * abs(float(alpha)) * bound
        assert np.all((pure - delta).astype(actual.dtype) <= actual)
        assert np.all(actual <= (pure + delta).astype(actual.dtype))


# Padded native buffers: both products have two row tiles and a partial third K tile.
M, N, K = 144, 176, 320


def _parallel_products() -> dace.SDFG:
    """Build two disconnected components sharing a program-state Lt wrapper but no data."""
    sdfg = dace.SDFG("parallel_native_products")
    state = sdfg.add_state()
    shapes = {"a": (M, K), "sa": (256, 12), "b": (N, K), "sb": (256, 12)}
    for suffix in ("0", "1"):
        for name, shape in shapes.items():
            sdfg.add_array(name + suffix, shape, dace.uint8, storage=GPU)
        sdfg.add_array("c" + suffix, (M, N), dace.float32, storage=GPU)
        node = BlockScaledMatMul("product" + suffix, "mxfp8_e4m3", scale_layout="native", alpha=-0.75)
        node.implementation = "cuBLASLt"
        _wire(state, node, {key: name + suffix for key, name in INPUTS.items()}, "c" + suffix)
    _expand_lt(sdfg, count=2)
    return sdfg


def test_native_multistream_codegen() -> None:
    """Require two real CUDA streams and no scale conversion kernels for already tiled arguments."""
    with _cuda_codegen():
        dace.Config.set("compiler", "cuda", "gpu_stream_scheduler", value="per_component")
        sdfg = _parallel_products()
        assert not any(isinstance(node, dace.nodes.MapEntry) for node, _ in sdfg.all_nodes_recursive())
        code = "\n".join(file.clean_code for file in sdfg.generate_code())
    streams = re.findall(r"__dace_current_stream\s*=\s*__state->gpu_context->streams\[(\d+)\]", code)
    assert len(set(streams)) == 2


@pytest.mark.gpu
def test_parallel_native_and_alignment() -> None:
    """Check pointer offsets at the native boundary, then reuse the wrapper on two streams."""
    cp = _cuda()
    with dace.config.temporary_config():
        dace.Config.set("compiler", "cuda", "gpu_stream_scheduler", value="per_component")
        dace.Config.set("compiler", "allow_view_arguments", value=True)
        compiled = _parallel_products().compile()
        inputs = [_operands("mxfp8_e4m3", M, N, K, True, seed)[0] for seed in range(2)]
        args = {}
        for i, raw in enumerate(inputs):
            for name, value in raw.items():
                value = tiled_scales(value) if name.startswith("s") else value
                # Meet the advertised 16-byte guarantee, not the heuristic's default 256.
                buf = cp.empty(value.size + 16, dtype=cp.uint8)
                view = buf[16:].reshape(value.shape)
                view.set(value)
                args[f"{name}{i}"] = view
            args[f"c{i}"] = cp.empty((M, N), dtype=cp.float32)
        bad = cp.empty(args["sa0"].size + 1, dtype=cp.uint8)[1:].reshape(args["sa0"].shape)
        cp.cuda.get_current_stream().synchronize()
        with pytest.raises(RuntimeError, match="pointer alignment: status=INVALID_VALUE") as exc:
            compiled(**{**args, "sa0": bad})
        _check_error(exc.value, "mxfp8_e4m3", M, N, K)
        for _ in range(3):
            for i in range(2):
                args[f"c{i}"].fill(cp.nan)
            cp.cuda.get_current_stream().synchronize()
            compiled(**args)
            for i, raw in enumerate(inputs):
                check_result(args[f"c{i}"].get(), **raw, preset="mxfp8_e4m3", alpha=-0.75)


@pytest.mark.gpu
@pytest.mark.parametrize("preset,k", [("mxfp4", 128), ("nvfp4", 16)])
def test_native_fp4_constraints(preset: str, k: int) -> None:
    """Reject unsupported native MXFP4 and 8-byte NVFP4 row pitches without terminating Python."""
    cp = _cuda()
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
