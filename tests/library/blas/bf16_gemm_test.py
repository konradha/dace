# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Two-dimensional BF16 GEMM on cuBLAS and hipBLAS, with FP32 compute and scales."""

import itertools

import ml_dtypes
import numpy as np
import pytest

import dace
from dace.codegen.common import get_gpu_backend
from dace.libraries.blas import Gemm

M, K, N = 16, 32, 48
OUTPUTS = (dace.bfloat16, dace.float32)
HALF_ULP = 2**-8
# Both scales would round if passed in BF16.
ALPHA = 1 + HALF_ULP
BETA = -ALPHA / 2


def gpu_implementation() -> str:
    return "hipBLAS" if get_gpu_backend() == "hip" else "cuBLAS"


def gemm_sdfg(ctype: dace.typeclass, scaled: bool, storage: dace.StorageType) -> dace.SDFG:
    """Connect C directly to Gemm: assigning a BF16 ``a @ b`` to FP32 would round the product first."""
    sdfg = dace.SDFG(f"bf16_gemm_{ctype.to_string()}")
    sdfg.add_array("a", [M, K], dace.bfloat16, storage)
    sdfg.add_array("b", [K, N], dace.bfloat16, storage)
    sdfg.add_array("c", [M, N], ctype, storage)
    state = sdfg.add_state()
    gemm = Gemm("gemm", alpha=ALPHA, beta=BETA) if scaled else Gemm("gemm")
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
@pytest.mark.parametrize("ctype", OUTPUTS)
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
    assert code.count(f"{implementation.lower()}GemmEx(") == 1
    assert f"{blas}_COMPUTE_32F" in code
    assert code.count(f"{runtime}_R_16BF") == (3 if ctype == dace.bfloat16 else 2)
    assert code.count(f"{runtime}_R_32F") == (1 if ctype == dace.float32 else 0)
    if scaled:
        assert code.split().count("float") == 2  # host alpha and beta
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
    rng = np.random.default_rng(42)
    a = rng.integers(-4, 5, size=(M, K)).astype(ml_dtypes.bfloat16)
    b = rng.integers(-4, 5, size=(K, N)).astype(ml_dtypes.bfloat16)
    a[:2] = 0
    a[:2, 0] = 1
    a[0, 1] = HALF_ULP
    a[1, 1:4] = HALF_ULP
    b[:, 0] = 1
    return a, b


@pytest.mark.gpu
def test_bf16_matmul() -> None:
    """Frontend ``@`` specializes to vendor Gemm and rounds the FP32 product once to BF16."""

    @dace.program
    def bf16_matmul(a: dace.bfloat16[M, K], b: dace.bfloat16[K, N]):
        return a @ b

    sdfg = bf16_matmul.to_sdfg()
    sdfg.expand_library_nodes(recursive=False)  # MatMul -> Gemm
    gemm_node(sdfg).implementation = gpu_implementation()
    a, b = operands()
    expected = (a.astype(np.float32) @ b.astype(np.float32)).astype(ml_dtypes.bfloat16)
    result = sdfg(a=a, b=b)
    assert result.dtype == ml_dtypes.bfloat16
    np.testing.assert_array_equal(result, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("ctype", OUTPUTS)
def test_bf16_gemm_scaled(ctype: dace.typeclass) -> None:
    """Exercise host FP32 alpha and beta, including the copy of the initial C to the device."""
    sdfg = gemm_sdfg(ctype, True, dace.StorageType.Default)
    gemm_node(sdfg).implementation = gpu_implementation()
    a, b = operands()
    c = (np.arange(M * N).reshape(M, N) % 7 - 3).astype(ctype.type)
    # alpha * (1 + u) + beta * (2u) = 1 + u, which must survive in FP32 but rounds to 1 in BF16.
    c[0, 0] = 2 * HALF_ULP
    product = a.astype(np.float32) @ b.astype(np.float32)
    expected = ALPHA * product + BETA * c.astype(np.float32, copy=False)
    sdfg(a=a, b=b, c=c)
    assert float(c[0, 0]) == (1 + HALF_ULP if ctype == dace.float32 else 1)
    np.testing.assert_array_equal(c, expected.astype(ctype.type, copy=False))


if __name__ == "__main__":
    for implementation, ctype, scaled in itertools.product(("cuBLAS", "hipBLAS"), OUTPUTS, (False, True)):
        test_bf16_gemm_expansion(implementation, ctype, scaled)
    test_bf16_matmul()
    for ctype in OUTPUTS:
        test_bf16_gemm_scaled(ctype)
