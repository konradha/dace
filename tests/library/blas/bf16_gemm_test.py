# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Two-dimensional BF16 GEMM on cuBLAS and hipBLAS, with FP32 compute and scales."""

import ml_dtypes
import numpy as np
import pytest

import dace
from dace.codegen.common import get_gpu_backend
from dace.libraries.blas import Gemm

# Distinct dimensions expose swaps; multiples of eight keep BF16 rows 16-byte aligned.
M, K, N = 8, 16, 24
EPS = float(ml_dtypes.finfo(ml_dtypes.bfloat16).eps)


def gpu_implementation() -> str:
    return "hipBLAS" if get_gpu_backend() == "hip" else "cuBLAS"


def gemm_sdfg(ctype: dace.typeclass, scaled: bool, storage: dace.StorageType) -> dace.SDFG:
    """Connect C directly to Gemm: assigning a BF16 ``a @ b`` to FP32 would round the product first."""
    sdfg = dace.SDFG(f"bf16_gemm_{ctype.to_string()}")
    sdfg.add_array("a", [M, K], dace.bfloat16, storage)
    sdfg.add_array("b", [K, N], dace.bfloat16, storage)
    sdfg.add_array("c", [M, N], ctype, storage)
    state = sdfg.add_state()
    if scaled:
        # Both scales lie halfway between adjacent BF16 values.
        alpha = 1 + EPS / 2
        gemm = Gemm("gemm", alpha=alpha, beta=-alpha / 2)
    else:
        gemm = Gemm("gemm")
    state.add_edge(state.add_read("a"), None, gemm, "_a", dace.Memlet("a"))
    state.add_edge(state.add_read("b"), None, gemm, "_b", dace.Memlet("b"))
    if scaled:
        state.add_edge(state.add_read("c"), None, gemm, "_c", dace.Memlet("c"))
    state.add_edge(gemm, "_c", state.add_write("c"), None, dace.Memlet("c"))
    return sdfg


def gemm_node(sdfg: dace.SDFG) -> Gemm:
    (gemm,) = (node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, Gemm))
    return gemm


@pytest.mark.parametrize("implementation", ["cuBLAS", "hipBLAS"])
@pytest.mark.parametrize("ctype", [dace.bfloat16, dace.float32])
@pytest.mark.parametrize("scaled", [False, True])
def test_bf16_gemm_expansion(implementation: str, ctype: dace.typeclass, scaled: bool) -> None:
    """GemmEx reads BF16 operands but takes FP32 scales even when C is BF16."""
    sdfg = gemm_sdfg(ctype, scaled, dace.StorageType.GPU_Global)
    gemm_node(sdfg).implementation = implementation
    sdfg.expand_library_nodes()
    (tasklet,) = (n for n in sdfg.start_state.nodes() if isinstance(n, dace.nodes.Tasklet))
    code = tasklet.code.as_string

    blas = implementation.upper()
    runtime = "CUDA" if implementation == "cuBLAS" else "HIP"
    assert code.count(f"{implementation.lower()}GemmEx") == 1
    assert f"{blas}_COMPUTE_32F" in code
    assert code.count(f"{runtime}_R_16BF") == (3 if ctype == dace.bfloat16 else 2)
    assert code.count(f"{runtime}_R_32F") == (1 if ctype == dace.float32 else 0)
    if scaled:
        assert f"{blas}_POINTER_MODE_HOST" in code
        assert f"{blas}_POINTER_MODE_DEVICE" in code
    else:
        assert "FloatPone()" in code and "FloatZero()" in code
        assert f"{blas}_POINTER_MODE_HOST" not in code
    if implementation == "hipBLAS":
        assert "HIPBLAS_GEMM_DEFAULT" in code
        upper = code.upper()
        assert "CUBLAS" not in upper and "CUDA_" not in upper and "TENSOR_OP" not in upper


def operands() -> tuple[np.ndarray, np.ndarray]:
    """Exact FP32 sums. The first two dot products in column zero tie in BF16, one down and one up."""
    a = np.subtract.outer(np.arange(M), np.arange(K)).astype(ml_dtypes.bfloat16)
    b = np.add.outer(np.arange(K), np.arange(N)).astype(ml_dtypes.bfloat16)
    # Adding one or three half-ULPs to 1 tests both directions of ties-to-even.
    a[:2] = 0
    a[:2, 0] = 1
    a[0, 1] = a[1, 1:4] = EPS / 2
    b[:, 0] = 1
    return a, b


@pytest.mark.gpu
def test_bf16_matmul() -> None:
    """Frontend ``@`` specializes to vendor Gemm and rounds the FP32 product once to BF16."""

    a, b = operands()

    @dace.program
    def bf16_matmul(a: dace.bfloat16[a.shape], b: dace.bfloat16[b.shape]):
        return a @ b

    sdfg = bf16_matmul.to_sdfg()
    sdfg.expand_library_nodes(recursive=False)  # MatMul -> Gemm
    gemm_node(sdfg).implementation = gpu_implementation()
    expected = (a.astype(np.float32) @ b.astype(np.float32)).astype(ml_dtypes.bfloat16)
    result = sdfg(a=a, b=b)
    assert result.dtype == ml_dtypes.bfloat16
    np.testing.assert_array_equal(result, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("ctype", [dace.bfloat16, dace.float32])
def test_bf16_gemm_scaled(ctype: dace.typeclass) -> None:
    """Exercise host FP32 alpha and beta, including the copy of the initial C to the device."""
    sdfg = gemm_sdfg(ctype, True, dace.StorageType.Default)
    gemm_node(sdfg).implementation = gpu_implementation()
    a, b = operands()
    c = np.subtract.outer(np.arange(a.shape[0]), np.arange(b.shape[1])).astype(ctype.type)
    # alpha * (1 + u) + beta * (2u) = 1 + u, which must survive in FP32 but rounds to 1 in BF16.
    u = EPS / 2
    c[0, 0] = EPS
    product = a.astype(np.float32) @ b.astype(np.float32)
    expected = (1 + u) * (product - c.astype(np.float32, copy=False) / 2)
    sdfg(a=a, b=b, c=c)
    assert float(c[0, 0]) == (1 + u if ctype == dace.float32 else 1)
    np.testing.assert_array_equal(c, expected.astype(ctype.type, copy=False))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
