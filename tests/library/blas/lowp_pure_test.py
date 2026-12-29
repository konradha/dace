# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Pure BLAS multiplies and accumulates in FP32, rounding only on output."""

import ml_dtypes
import numpy as np
import pytest

import dace
from dace.libraries import blas
from dace.library import change_default

LOWP = (dace.bfloat16, dace.float8_e4m3fn, dace.float8_e5m2)


@pytest.mark.parametrize("dtype", LOWP)
def test_pure_matmul_and_dot(dtype: dace.typeclass) -> None:
    # Two beyond the last consecutive integer: the exact sum is representable,
    # but adding ones in the input dtype stalls before reaching it.
    K = 2 ** (ml_dtypes.finfo(dtype.type).nmant + 1) + 2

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
        # Specify the dot output rather than inferring its dtype from elementwise multiplication.
        np.dot(x, y, dot)
        return a @ b, batch_a @ batch_b, a @ y

    with change_default(blas, "pure"):
        run = products.to_sdfg().compile()
    np_dtype = dtype.type

    def check_products(x: np.ndarray, y: np.ndarray) -> None:
        a = np.stack((x, y))
        b = np.stack((y, x, -x), axis=1)
        batch_a = np.stack((a, -a))
        batch_b = np.stack((b, b[:, ::-1]))
        dot = np.zeros(1, dtype=np_dtype)
        mm, bmm, mv = run(
            a=a.astype(np_dtype),
            b=b.astype(np_dtype),
            batch_a=batch_a.astype(np_dtype),
            batch_b=batch_b.astype(np_dtype),
            x=x.astype(np_dtype),
            y=y.astype(np_dtype),
            dot=dot,
        )
        np.testing.assert_array_equal(mm, (a @ b).astype(np_dtype), strict=True)
        np.testing.assert_array_equal(bmm, (batch_a @ batch_b).astype(np_dtype), strict=True)
        np.testing.assert_array_equal(mv, (a @ y).astype(np_dtype), strict=True)
        np.testing.assert_array_equal(dot, np.array([np.dot(x, y)], dtype=np_dtype), strict=True)

    # Cancellation exposes rounded products: 2u instead of 2u + 2u².
    u = float(ml_dtypes.finfo(np_dtype).eps)
    x = np.zeros(K, dtype=np.float32)
    y = np.zeros(K, dtype=np.float32)
    x[:2] = 1 + u
    y[:2] = [1 + u, -(1 - u)]
    check_products(x, y)

    # Each product is exact, so only the accumulation can lose precision.
    ones = np.ones(K, dtype=np.float32)
    check_products(ones, ones)


@pytest.mark.parametrize("dtype", LOWP)
def test_pure_scaled_gemm_and_gemv(dtype: dace.typeclass) -> None:
    """Scale a transposed submatrix product without touching the output padding."""
    np_dtype = dtype.type
    u = float(ml_dtypes.finfo(np_dtype).eps)
    # Cancellation at c[0, 1] and y[1] exposes scales rounded to 1 and -1.
    alpha, beta = 1 + u / 2, -(1 + u / 4)
    a = np.array([[8, 1, 2, 8], [8, u / 4, -0.5, 8], [8, 0, 1, 8]], dtype=np_dtype)
    b = np.array([[1, 0.5], [1, 1], [0, -1]], dtype=np_dtype)
    x = np.array([1, 1, 0], dtype=np_dtype)
    c = np.array([[7, 1, -2, 7], [7, 3, 0.5, 7]], dtype=np_dtype)
    y = np.array([7, 1, -1, 7], dtype=np_dtype)

    sdfg = dace.SDFG(f"scaled_products_{dtype.to_string()}")
    arrays = dict(a=a, b=b, x=x, c=c, y=y)
    for name, array in arrays.items():
        sdfg.add_array(name, array.shape, dtype)
    state = sdfg.add_state()

    gemm = blas.Gemm("gemm", transA=True, alpha=alpha, beta=beta)
    gemm.implementation = "pure"
    state.add_edge(state.add_read("a"), None, gemm, "_a", dace.Memlet("a[0:3, 1:3]"))
    state.add_edge(state.add_read("b"), None, gemm, "_b", dace.Memlet("b"))
    state.add_edge(state.add_read("c"), None, gemm, "_c", dace.Memlet("c[0:2, 1:3]"))
    state.add_edge(gemm, "_c", state.add_write("c"), None, dace.Memlet("c[0:2, 1:3]"))

    gemv = blas.Gemv("gemv", transA=True, alpha=alpha, beta=beta)
    gemv.implementation = "pure"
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
    np.testing.assert_array_equal(c, expected_c.astype(np_dtype), strict=True)
    np.testing.assert_array_equal(y, expected_y.astype(np_dtype), strict=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
