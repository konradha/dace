# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Pure BLAS computes in FP32 and rounds once into the operand type."""

import ml_dtypes
import numpy as np
import pytest

import dace
from dace.libraries import blas
from dace.library import change_default

LOWP = (dace.bfloat16, dace.float8_e4m3fn, dace.float8_e5m2)
K = 320


@pytest.mark.parametrize("dtype", LOWP)
def test_pure_matmul_and_dot(dtype: dace.typeclass) -> None:
    """Check both product and accumulation precision through the NumPy frontend."""

    @dace.program
    def products(
        a: dtype[2, K],
        b: dtype[K, 3],
        batch_a: dtype[2, 2, K],
        batch_b: dtype[2, K, 3],
        x: dtype[K],
        y: dtype[K],
        dot: dtype[1],
    ):
        # An explicit output keeps vector dot independent of elementwise multiply's type inference.
        np.dot(x, y, dot)
        return a @ b, batch_a @ batch_b, a @ y

    sdfg = products.to_sdfg()
    with change_default(blas, "pure"):
        sdfg.expand_library_nodes()
    run = sdfg.compile()

    # Rounding the two products first gives 2u instead of 2u + 2u².
    u = float(ml_dtypes.finfo(dtype.type).eps)
    left = np.zeros(K, dtype=np.float32)
    right = np.zeros(K, dtype=np.float32)
    left[:2] = 1 + u
    right[:2] = [1 + u, -(1 - u)]
    # All products are exact here, but even BF16 stops counting ones at 256.
    ones = np.ones(K, dtype=np.float32)
    for x, y in ((left, right), (ones, ones)):
        a = np.stack((x, y))
        b = np.stack((y, x, -x), axis=1)
        batch_a = np.stack((a, -a))
        batch_b = np.stack((b, b[:, ::-1]))
        dot = np.zeros(1, dtype=dtype.type)
        mm, bmm, mv = run(
            a=a.astype(dtype.type),
            b=b.astype(dtype.type),
            batch_a=batch_a.astype(dtype.type),
            batch_b=batch_b.astype(dtype.type),
            x=x.astype(dtype.type),
            y=y.astype(dtype.type),
            dot=dot,
        )
        np.testing.assert_array_equal(mm, (a @ b).astype(dtype.type), strict=True)
        np.testing.assert_array_equal(bmm, (batch_a @ batch_b).astype(dtype.type), strict=True)
        np.testing.assert_array_equal(mv, (a @ y).astype(dtype.type), strict=True)
        np.testing.assert_array_equal(dot, np.array([np.dot(x, y)], dtype=dtype.type), strict=True)


@pytest.mark.parametrize("dtype", LOWP)
def test_pure_scaled_gemm_and_gemv(dtype: dace.typeclass) -> None:
    """Use transposed input windows and accumulate into padded, nonzero outputs."""
    u = float(ml_dtypes.finfo(dtype.type).eps)
    # Both coefficients would round to unit magnitude in the operand type.
    alpha, beta = 1 + u / 2, -(1 + u / 4)
    a = np.array([[8, 1, 2, 8], [8, u / 4, -0.5, 8], [8, 0, 1, 8]], dtype=dtype.type)
    b = np.array([[1, 0.5], [1, 1], [0, -1]], dtype=dtype.type)
    x = np.array([1, 1, 0], dtype=dtype.type)
    c = np.array([[7, 1, -2, 7], [7, 3, 0.5, 7]], dtype=dtype.type)
    y = np.array([7, 1, -1, 7], dtype=dtype.type)

    sdfg = dace.SDFG(f"scaled_products_{dtype.to_string()}")
    arrays = dict(a=a, b=b, x=x, c=c, y=y)
    for name, array in arrays.items():
        sdfg.add_array(name, array.shape, dtype)
    state = sdfg.add_state()
    gemm = blas.Gemm("gemm", transA=True, alpha=alpha, beta=beta)
    gemv = blas.Gemv("gemv", transA=True, alpha=alpha, beta=beta)
    gemm.implementation = gemv.implementation = "pure"
    state.add_edge(state.add_read("a"), None, gemm, "_a", dace.Memlet("a[0:3, 1:3]"))
    state.add_edge(state.add_read("b"), None, gemm, "_b", dace.Memlet("b"))
    state.add_edge(state.add_read("c"), None, gemm, "_c", dace.Memlet("c[0:2, 1:3]"))
    state.add_edge(gemm, "_c", state.add_write("c"), None, dace.Memlet("c[0:2, 1:3]"))
    state.add_edge(state.add_read("a"), None, gemv, "_A", dace.Memlet("a[0:3, 1:3]"))
    state.add_edge(state.add_read("x"), None, gemv, "_x", dace.Memlet("x"))
    state.add_edge(state.add_read("y"), None, gemv, "_y", dace.Memlet("y[1:3]"))
    state.add_edge(gemv, "_y", state.add_write("y"), None, dace.Memlet("y[1:3]"))

    matrix = a[:, 1:3].T.astype(np.float32)
    expected_c = c.astype(np.float32)
    expected_y = y.astype(np.float32)
    expected_c[:, 1:3] = alpha * (matrix @ b.astype(np.float32)) + beta * expected_c[:, 1:3]
    expected_y[1:3] = alpha * (matrix @ x.astype(np.float32)) + beta * expected_y[1:3]
    sdfg(**arrays)
    np.testing.assert_array_equal(c, expected_c.astype(dtype.type), strict=True)
    np.testing.assert_array_equal(y, expected_y.astype(dtype.type), strict=True)


if __name__ == "__main__":
    for dtype in LOWP:
        test_pure_matmul_and_dot(dtype)
        test_pure_scaled_gemm_and_gemv(dtype)
