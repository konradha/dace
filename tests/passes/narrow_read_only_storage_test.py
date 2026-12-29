# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for narrowing selected inputs without narrowing their consumers."""

import json

import numpy as np
import pytest

import dace
from dace.transformation.passes import NarrowReadOnlyStorage


@dace.program
def _products(
    a: dace.float32[2], b: dace.float64[2], bias: dace.float32[2], out: dace.float32[1], wide: dace.float64[1]
) -> None:
    out[0] = a[0] * a[1] + bias[0]
    wide[0] = b[0] * b[1] + bias[1]


@pytest.mark.parametrize("target_type", [dace.float16, dace.bfloat16])
def test_widen_before_arithmetic(target_type: dace.typeclass) -> None:
    """Only the selected inputs change dtype, not the FP32 and FP64 computations."""
    # Keep the frontend's element-to-scalar copies.
    sdfg = _products.to_sdfg(simplify=False)
    sdfg.name += "_" + target_type.to_string()
    original = {name: desc.dtype for name, desc in sdfg.arrays.items()}
    inputs = ("a", "b")
    NarrowReadOnlyStorage(inputs, target_type=target_type).apply_pass(sdfg, {})
    sdfg.validate()
    for name, dtype in original.items():
        expected = target_type if name in inputs else dtype
        assert sdfg.arrays[name].dtype == expected, name

    # The products are not representable in the storage type. The second bias is also lost in FP32.
    a = np.array([1.01, -1.02], dtype=target_type.type)
    b = np.array([1.04, -1.06], dtype=target_type.type)
    bias = np.array([2**-18, 2**-34], dtype=np.float32)
    a32, b64 = a.astype(np.float32), b.astype(np.float64)
    out = np.full(1, np.nan, dtype=np.float32)
    wide = np.full(1, np.nan, dtype=np.float64)
    sdfg(a=a, b=b, bias=bias, out=out, wide=wide)
    np.testing.assert_array_equal(out, [a32[0] * a32[1] + bias[0]])
    np.testing.assert_array_equal(wide, [b64[0] * b64[1] + bias[1]])


def _mapped_square(dtype: dace.typeclass = dace.float32, *, raw_pointer: bool = False) -> dace.SDFG:
    """Stage one element per iteration, optionally sharing its map input with a raw pointer consumer."""
    sdfg = dace.SDFG("mapped_square")
    sdfg.add_array("a", [4], dtype)
    sdfg.add_array("out", [4], dtype)
    sdfg.add_scalar("local", dtype, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("elements", {"i": "0:4"})
    local = state.add_access("local")
    state.add_memlet_path(state.add_read("a"), entry, local, memlet=dace.Memlet("a[i]"))
    square = state.add_tasklet("square", {"x"}, {"y"}, "y = x * x")
    state.add_edge(local, None, square, "x", dace.Memlet("local[0]"))
    state.add_memlet_path(square, exit_, state.add_write("out"), src_conn="y", memlet=dace.Memlet("out[i]"))
    if raw_pointer:
        sdfg.add_array("other", [4], dtype)
        raw = state.add_tasklet(
            "raw", {"p": dace.dtypes.pointer(dtype)}, {"v": dtype}, "v = p[3 - i];", language=dace.Language.CPP
        )
        # Fan out from the same connector as the scalar copy, not a second map input.
        (read,) = state.in_edges(local)
        state.add_edge(entry, read.src_conn, raw, "p", dace.Memlet("a[0:4]"))
        state.add_memlet_path(raw, exit_, state.add_write("other"), src_conn="v", memlet=dace.Memlet("other[i]"))
    return sdfg


def test_default_storage() -> None:
    """The default narrows the map input to FP16 but leaves the scalar and output in FP32."""
    sdfg = _mapped_square()
    NarrowReadOnlyStorage(["a"]).apply_pass(sdfg, {})
    sdfg.validate()
    assert sdfg.arrays["a"].dtype == dace.float16
    assert sdfg.arrays["local"].dtype == sdfg.arrays["out"].dtype == dace.float32


def _check_square(sdfg: dace.SDFG) -> None:
    """Compare against widening the stored values before multiplying."""
    a = np.array([1.01, -0.83, 2.37, -3.14], dtype=np.float16)
    expected = np.square(a.astype(np.float32))
    out = np.full(4, np.nan, dtype=np.float32)
    sdfg(a=a, out=out)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.gpu
def test_narrow_before_gpu_transform() -> None:
    """Only the output needs full-size FP32 storage on the device; widening belongs inside the map."""
    sdfg = _mapped_square()
    NarrowReadOnlyStorage(["a"], target_type=dace.float16).apply_pass(sdfg, {})
    sdfg.apply_gpu_transformations()
    sdfg.validate()
    device_types = [
        desc.dtype
        for desc in sdfg.arrays.values()
        if desc.storage == dace.StorageType.GPU_Global and desc.total_size == 4
    ]
    assert device_types.count(dace.float16) == 1, device_types
    assert device_types.count(dace.float32) == 1, device_types
    _check_square(sdfg)


def _reject(sdfg: dace.SDFG, *names: str) -> None:
    """The last name must be reported and the entire SDFG must remain unchanged."""
    sdfg.validate()
    before = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(ValueError, match=rf"\b{names[-1]}\b"):
        NarrowReadOnlyStorage(names).apply_pass(sdfg, {})
    assert json.dumps(sdfg.to_json(), sort_keys=True) == before


@pytest.mark.parametrize("invalid", ["missing", "out"])
def test_rejected_batch_is_atomic(invalid: str) -> None:
    """Neither a missing name nor a written output may leave a partially narrowed batch."""
    _reject(_mapped_square(), "a", invalid)


@pytest.mark.parametrize("dtype", [dace.int32, dace.complex64, dace.float16, dace.bfloat16])
def test_invalid_source_type(dtype: dace.typeclass) -> None:
    """Only FP32 and FP64 are candidates for narrowing."""
    _reject(_mapped_square(dtype), "a")


@pytest.mark.parametrize("dtype", [dace.float32, dace.float8_e4m3fn, dace.int16])
def test_invalid_target_type(dtype: dace.typeclass) -> None:
    """Neither arbitrary floats nor arbitrary two-byte types are storage targets."""
    sdfg = _mapped_square()
    with pytest.raises(ValueError):
        NarrowReadOnlyStorage(["a"], target_type=dtype).apply_pass(sdfg, {})


def test_later_wcr_write() -> None:
    """A reduction in another state makes an otherwise read-only input writable."""
    sdfg = _mapped_square()
    state = sdfg.add_state_after(sdfg.start_state)
    one = state.add_tasklet("one", {}, {"v"}, "v = 1.0")
    state.add_edge(one, "v", state.add_write("a"), None, dace.Memlet("a[0]", wcr="lambda x, y: x + y"))
    _reject(sdfg, "a")


@pytest.mark.parametrize("reference", [False, True])
def test_aliased_write(reference: bool) -> None:
    """Binding a reference or writing through a view is not an element read."""
    sdfg = _mapped_square()
    state = sdfg.add_state_after(sdfg.start_state)
    if reference:
        sdfg.add_reference("alias", [4], dace.float32)
        state.add_edge(state.add_read("a"), None, state.add_write("alias"), "set", dace.Memlet("a[0:4]"))
        state = sdfg.add_state_after(state)
        alias = state.add_write("alias")
    else:
        sdfg.add_view("alias", [4], dace.float32)
        alias = state.add_write("alias")
        state.add_edge(alias, "views", state.add_write("a"), None, dace.Memlet("a[0:4]"))
    one = state.add_tasklet("one", {}, {"v"}, "v = 1.0")
    state.add_edge(one, "v", alias, None, dace.Memlet("alias[1]"))
    _reject(sdfg, "a")


@pytest.mark.parametrize("assignment", [False, True])
def test_interstate_read(assignment: bool) -> None:
    """Reads in conditions and assignment expressions have no dataflow edge to cast."""
    sdfg = _mapped_square()
    sdfg.add_symbol("s", dace.float32)
    if assignment:
        edge = dace.InterstateEdge(assignments={"s": "a[1]"})
    else:
        edge = dace.InterstateEdge(condition="a[0] > 0")
    sdfg.add_edge(sdfg.start_state, sdfg.add_state(), edge)
    _reject(sdfg, "a")


@pytest.mark.parametrize("inout", [False, True])
def test_nested_access(inout: bool) -> None:
    """Reject nested writes; a read through a renamed connector must widen correctly or fail explicitly."""
    sdfg = dace.SDFG("nested_square")
    inner = dace.SDFG("inner")
    sdfg.add_array("a", [4], dace.float32)
    inner.add_array("x", [4], dace.float32)
    if inout:
        dst, result = "x", "a"
    else:
        dst, result = "y", "out"
        inner.add_array(dst, [4], dace.float32)
        sdfg.add_array(result, [4], dace.float32)

    inner.add_state().add_mapped_tasklet(
        "square",
        {"i": "0:4"},
        {"v": dace.Memlet("x[i]")},
        "w = v * v",
        {"w": dace.Memlet(f"{dst}[i]")},
        external_edges=True,
    )
    state = sdfg.add_state()
    nested = state.add_nested_sdfg(inner, {"x"}, {dst})
    state.add_edge(state.add_read("a"), None, nested, "x", dace.Memlet("a[0:4]"))
    state.add_edge(nested, dst, state.add_write(result), None, dace.Memlet(f"{result}[0:4]"))

    if inout:
        _reject(sdfg, "a")
        return

    sdfg.validate()
    before = json.dumps(sdfg.to_json(), sort_keys=True)
    try:
        NarrowReadOnlyStorage(["a"]).apply_pass(sdfg, {})
    except ValueError as exc:
        assert "nested" in str(exc).lower()
        assert json.dumps(sdfg.to_json(), sort_keys=True) == before
    else:
        sdfg.validate()
        assert sdfg.arrays["a"].dtype == dace.float16
        _check_square(sdfg)


def test_unsupported_fanout_leaf() -> None:
    """A supported scalar read cannot hide a raw pointer read sharing its map entry connector."""
    _reject(_mapped_square(raw_pointer=True), "a")


if __name__ == "__main__":
    for target in (dace.float16, dace.bfloat16):
        test_widen_before_arithmetic(target)
    test_default_storage()
    for name in ("missing", "out"):
        test_rejected_batch_is_atomic(name)
    for source in (dace.int32, dace.complex64, dace.float16, dace.bfloat16):
        test_invalid_source_type(source)
    for target in (dace.float32, dace.float8_e4m3fn, dace.int16):
        test_invalid_target_type(target)
    test_later_wcr_write()
    for flag in (False, True):
        test_aliased_write(flag)
        test_interstate_read(flag)
        test_nested_access(flag)
    test_unsupported_fanout_leaf()
    test_narrow_before_gpu_transform()
