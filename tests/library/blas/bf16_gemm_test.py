# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Two-dimensional BF16 GEMM on cuBLAS and hipBLAS, with FP32 compute and scales."""

import re

import ml_dtypes
import numpy as np
import pytest

import dace
from dace.codegen.common import get_gpu_backend
from dace.libraries.blas import Gemm

M, K, N = 16, 32, 48
OUTPUTS = (dace.bfloat16, dace.float32)
# Neither scale survives conversion to BF16.
HALF_ULP = 2**-8
ALPHA = 1 + HALF_ULP
BETA = -ALPHA / 2


def gpu_implementation() -> str:
    """The BLAS implementation for the configured GPU backend."""
    return "hipBLAS" if get_gpu_backend() == "hip" else "cuBLAS"


def gemm_sdfg(ctype: dace.typeclass, scaled: bool, storage: dace.StorageType) -> dace.SDFG:
    """Connect C directly to Gemm: assigning a BF16 ``a @ b`` to FP32 would round the product first."""
    sdfg = dace.SDFG(f"bf16_gemm_{ctype.to_string()}")
    state = sdfg.add_state()
    sdfg.add_array("a", [M, K], dace.bfloat16, storage)
    sdfg.add_array("b", [K, N], dace.bfloat16, storage)
    sdfg.add_array("c", [M, N], ctype, storage)
    gemm = Gemm("gemm", alpha=ALPHA, beta=BETA) if scaled else Gemm("gemm")
    for name in ("a", "b", "c") if scaled else ("a", "b"):
        state.add_edge(state.add_read(name), None, gemm, f"_{name}", dace.Memlet.from_array(name, sdfg.arrays[name]))
    state.add_edge(gemm, "_c", state.add_write("c"), None, dace.Memlet.from_array("c", sdfg.arrays["c"]))
    return sdfg


def expand_gemm(sdfg: dace.SDFG, implementation: str) -> str:
    """Expand in place and require the vendor call in the graph that will run."""
    (gemm,) = (node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, Gemm))
    gemm.implementation = implementation
    sdfg.expand_library_nodes()
    code = "\n".join(
        node.code.as_string for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.Tasklet)
    )
    assert f"{implementation.lower()}GemmEx(" in code, code
    return code


@pytest.mark.parametrize("implementation", ["cuBLAS", "hipBLAS"])
@pytest.mark.parametrize("ctype", OUTPUTS)
@pytest.mark.parametrize("scaled", [False, True])
def test_bf16_gemm_expansion(implementation: str, ctype: dace.typeclass, scaled: bool) -> None:
    """Check both dialects and both scalar pointer modes without a GPU or a toolkit."""
    sdfg = gemm_sdfg(ctype, scaled, dace.StorageType.GPU_Global)
    code = expand_gemm(sdfg, implementation)
    blas = implementation.upper()
    runtime = "CUDA" if implementation == "cuBLAS" else "HIP"
    before, call = code.split(f"{implementation.lower()}GemmEx(")
    args = [arg.strip() for arg in call.split(",")]
    # GemmEx has separate type arguments after A, B and C, then a compute type after ldc.
    assert args[8] == args[11] == f"{runtime}_R_16BF"
    assert args[15] == (f"{runtime}_R_16BF" if ctype == dace.bfloat16 else f"{runtime}_R_32F")
    assert args[17] == f"{blas}_COMPUTE_32F"
    if scaled:
        assert f"{blas}_POINTER_MODE_HOST" in before
        assert f"{blas}_POINTER_MODE_DEVICE" in call
        for name, value, arg in (("__alpha", ALPHA, args[6]), ("__beta", BETA, args[13])):
            assert re.search(rf"\bfloat\s+{name}\s*=[^;]*{re.escape(str(value))}", before)
            assert f"&{name}" in arg
    else:
        assert "FloatPone()" in args[6]
        assert "FloatZero()" in args[13]
    if implementation == "hipBLAS":
        assert not re.search(r"cublas|cuda_|TENSOR_OP", code, re.IGNORECASE)


def operands() -> tuple[np.ndarray, np.ndarray]:
    """Exactly summable inputs, including a BF16 midpoint and a sum that moves past it."""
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
    expand_gemm(sdfg, gpu_implementation())
    a, b = operands()
    expected = (a.astype(np.float32) @ b.astype(np.float32)).astype(ml_dtypes.bfloat16)
    result = sdfg(a=a, b=b)
    assert result.dtype == ml_dtypes.bfloat16
    np.testing.assert_array_equal(result.astype(np.float32), expected.astype(np.float32))


@pytest.mark.gpu
@pytest.mark.parametrize("ctype", OUTPUTS)
def test_bf16_gemm_scaled(ctype: dace.typeclass) -> None:
    """Exercise host FP32 alpha and beta, including the copy of the initial C to the device."""
    sdfg = gemm_sdfg(ctype, True, dace.StorageType.Default)
    expand_gemm(sdfg, gpu_implementation())
    a, b = operands()
    c = (np.arange(M * N).reshape(M, N) % 7 - 3).astype(ctype.type)
    # alpha * (1 + u) + beta * (2u) = 1 + u, which must survive in FP32 but rounds to 1 in BF16.
    c[0, 0] = 2 * HALF_ULP
    product = a.astype(np.float32) @ b.astype(np.float32)
    expected = np.float32(ALPHA) * product + np.float32(BETA) * c.astype(np.float32)
    sdfg(a=a, b=b, c=c)
    assert float(c[0, 0]) == (1 + HALF_ULP if ctype == dace.float32 else 1)
    np.testing.assert_array_equal(c.astype(np.float32), expected.astype(ctype.type).astype(np.float32))


if __name__ == "__main__":
    for implementation in ("cuBLAS", "hipBLAS"):
        for ctype in OUTPUTS:
            for scaled in (False, True):
                test_bf16_gemm_expansion(implementation, ctype, scaled)
    test_bf16_matmul()
    for ctype in OUTPUTS:
        test_bf16_gemm_scaled(ctype)
