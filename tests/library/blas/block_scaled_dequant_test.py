# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Block-scaled products through FP32 GEMM, without native block-scaled BLAS support."""

import numpy as np
import pytest
from block_scaled_matmul_test import FP8, INPUTS, _product, _wire, make_sdfg
from block_scaled_reference import PRESETS, check_result, decode, quantize

import dace
from dace.codegen import common
from dace.libraries.blas import BlockScaledMatMul, Gemm
from dace.libraries.blas.blas_helpers import connect_scale
from dace.libraries.blas.block_formats import FORMATS
from dace.transformation.auto import auto_optimize

# Rectangular products spanning three MX blocks or six NVFP4 blocks per row.
M, N, K = 7, 11, 3 * FORMATS["mxfp4"].block_size


def _expand(node: BlockScaledMatMul, state: dace.SDFGState, gpu: bool) -> None:
    """Check the FP32 GEMM and expose the decoded MXFP4 inputs on CPU."""
    # Several products share the state. Follow this one's output to its expansion.
    (write,) = state.out_edges(node)
    node.expand(state)
    (edge,) = state.in_edges(write.dst)
    nested = edge.src
    ((gemm, compute),) = ((n, s) for n, s in nested.sdfg.all_nodes_recursive() if isinstance(n, Gemm))
    assert not gemm.transA
    assert gemm.transB
    (result_edge,) = compute.out_edges(gemm)
    result = compute.sdfg.arrays[result_edge.data.data]
    assert result.dtype == dace.float32
    if gpu:
        assert result.storage == dace.StorageType.GPU_Global
        assert gemm.implementation == ("hipBLAS" if common.get_gpu_backend() == "hip" else "cuBLAS")
        maps = [n for n, _ in nested.sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
        assert len(maps) >= 2  # Both operands must be decoded on the device.
        for entry in maps:
            assert entry.map.schedule == dace.ScheduleType.GPU_Device

    for connector, rows in (("_a", M), ("_b", N)):
        (edge,) = compute.in_edges_by_connector(gemm, connector)
        name = edge.data.data
        desc = compute.sdfg.arrays[name]
        assert desc.transient
        assert desc.dtype == dace.float32
        assert tuple(desc.shape) == (rows, K)
        if gpu:
            assert desc.storage == dace.StorageType.GPU_Global
        elif node.preset == "mxfp4":
            # Swapping adjacent elements in *both* matrices would leave the product unchanged.
            desc.transient = False
            nested.add_out_connector(name)
            target = f"decoded{connector}"
            state.sdfg.add_array(target, desc.shape, desc.dtype)
            state.add_edge(nested, name, state.add_write(target), None, dace.Memlet(target))


def _run(gpu: bool) -> None:
    """Compile all six presets once, then vary both the scalar and symbolic alpha."""
    sdfg = dace.SDFG("dequant_gpu" if gpu else "dequant_cpu")
    sdfg.add_scalar("multiplier", dace.float32)
    sdfg.add_symbol("gain", dace.float32)
    state = sdfg.add_state()
    rng = np.random.default_rng(42)
    arguments = {}
    cases = {}
    alphas = {}
    powers = np.exp2(np.array([-20, 0, 20], np.float32))
    outputs = {"mxfp4": dace.float16, "mxfp6_e2m3": dace.bfloat16}
    for preset in PRESETS:
        low_first = preset != "mxfp4"
        x = rng.standard_normal((M, K), dtype=np.float32)
        y = rng.standard_normal((N, K), dtype=np.float32)
        if preset != "nvfp4":
            # Opposing scale gradients keep the dot products in range even for the FP16 result.
            block = FORMATS[preset].block_size
            x.reshape(M, -1, block)[:] *= powers[:, None]
            y.reshape(N, -1, block)[:] *= powers[::-1, None]
        a, sa, fa = quantize(x, preset, low_first)
        b, sb, fb = quantize(y, preset, low_first)
        if preset in FP8:
            # Identical element format but different container types on the two sides.
            a = a.view(FP8[preset].type).copy()
        elif preset == "nvfp4":
            sa[::2, ::2] |= 0x80  # UE4M3 ignores the sign bit, including in a typed container.
            sa = sa.view(dace.float8_e4m3fn.type).copy()
        elif preset == "mxfp4":
            a[0, 0] = 0x21  # Distinct codes for the high-nibble-first check.
        else:
            b[:, ::3] |= 0xC0  # FP6 consumes the low six bits.

        c = np.full((M, N), np.nan, outputs.get(preset, dace.float32).type)
        cases[preset] = (c, a, sa, b, sb)
        for name, value in (("a", a), ("sa", sa), ("b", b), ("sb", sb), ("c", c)):
            key = f"{preset}_{name}"
            arguments[key] = value
            sdfg.add_array(key, value.shape, dace.dtype_to_typeclass(value.dtype.type))

        node = BlockScaledMatMul(preset, preset, fp4_low_nibble_first=low_first)
        node.implementation = "dequant"
        if gpu:
            # Exercise the host staging path without depending on CuPy support for ml_dtypes.
            node.schedule = dace.ScheduleType.GPU_Device
        _wire(state, node, {conn: f"{preset}_{name}" for conn, name in INPUTS.items()}, f"{preset}_c")
        if preset == "nvfp4":
            alphas[preset] = -float(fa * fb)
            node.alpha = alphas[preset]
        elif preset == "mxfp6_e3m2":
            node.alpha = dace.symbol("gain", dtype=dace.float32)
        else:
            node.alpha = connect_scale(sdfg, state, node, "alpha", "multiplier")
        _expand(node, state, gpu)

    if not gpu:
        arguments["decoded_a"] = np.empty((M, K), np.float32)
        arguments["decoded_b"] = np.empty((N, K), np.float32)
    compiled = sdfg.compile()
    for multiplier in (np.float32(1.1), np.float32(-0.75)):
        gain = -multiplier
        alphas["mxfp6_e3m2"] = gain
        compiled(**arguments, multiplier=multiplier, gain=gain)
        for preset, (c, a, sa, b, sb) in cases.items():
            alpha = alphas.get(preset, multiplier)
            check_result(c, a, sa, b, sb, preset, alpha, low_first=preset != "mxfp4")
            if not gpu and preset == "mxfp4":
                np.testing.assert_array_equal(arguments["decoded_a"], decode(a, sa, preset, low_first=False))
                np.testing.assert_array_equal(arguments["decoded_b"], decode(b, sb, preset, low_first=False))


def test_dequant_cpu() -> None:
    """Check all presets against FP64, including the values fed to GEMM for high-first FP4."""
    _run(False)


@pytest.mark.gpu
def test_dequant_gpu() -> None:
    """Run the same cases with the active GPU backend's FP32 BLAS, not a native low-precision extension."""
    _run(True)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_dequant_gpu_codegen(backend: str) -> None:
    """Auto-selection must keep dequant on device arrays and emit the backend's FP32 GEMM."""
    with dace.config.temporary_config() as config:
        config.set("compiler", "cuda", "backend", value=backend)
        config.set("compiler", "cuda", "cuda_arch", value="90")
        config.set("compiler", "cuda", "hip_arch", value="gfx942")
        config.set("compiler", "cuda", "chiplet_number", value=1)
        common.get_gpu_backend.cache_clear()
        try:
            sdfg = make_sdfg("mxfp4", M, N, K, "dequant", dace.float16, storage=dace.StorageType.GPU_Global)
            node, state = _product(sdfg)
            sdfg.add_scalar("alpha", dace.float32)
            node.alpha = connect_scale(sdfg, state, node, "alpha", "alpha")
            auto_optimize.set_fast_implementations(sdfg, dace.DeviceType.GPU)
            assert node.implementation == "dequant"
            _expand(node, state, True)
            code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
        finally:
            common.get_gpu_backend.cache_clear()
    assert "__global__" in code
    if backend == "cuda":
        assert "cublasGemmEx(" in code
        assert "CUBLAS_COMPUTE_32F_PEDANTIC" in code
    else:
        assert "hipblasSgemm(" in code


def test_dequant_rejects_native_scales() -> None:
    """A pre-tiled scale buffer must never be treated as plain row-major blocks."""
    sdfg = make_sdfg("mxfp8_e4m3", M, N, K, "dequant")
    node, state = _product(sdfg)
    node.scale_layout = "native"
    with pytest.raises(ValueError, match="native"):
        node.implementations["dequant"].expansion(node, state, sdfg)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
