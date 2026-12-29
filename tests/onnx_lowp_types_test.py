# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""ONNX tensor type conversion and pure Cast eligibility for low-precision types."""

import pytest

onnx = pytest.importorskip("onnx", reason="ONNX not installed. Please install with: pip install dace[ml]")

import dace
import dace.libraries.onnx as donnx

pytestmark = pytest.mark.onnx

# ONNX 1.14 introduced the FP8 enums and Cast-19. Older releases must still map FLOAT.
HAS_FP8 = hasattr(onnx.TensorProto, "FLOAT8E4M3FN")
TENSOR_TYPES = [(dace.float32, "float"), (dace.bfloat16, "bfloat16")]
if HAS_FP8:
    TENSOR_TYPES.extend([(dace.float8_e4m3fn, "float8e4m3fn"), (dace.float8_e5m2, "float8e5m2")])


@pytest.mark.parametrize("dtype, name", TENSOR_TYPES)
def test_onnx_tensor_type(dtype: dace.dtypes.typeclass, name: str) -> None:
    """Check both conversion directions against the ONNX enum and schema spelling."""
    enum_id = onnx.TensorProto.DataType.Value(name.upper())
    assert donnx.converters.typeclass_to_onnx_tensor_type_int(dtype) == enum_id
    assert donnx.converters.onnx_tensor_type_to_typeclass(enum_id) == dtype
    assert donnx.converters.typeclass_to_onnx_str(dtype) == name
    assert donnx.converters.onnx_type_str_to_typeclass(f"tensor({name})") == dtype


@pytest.mark.parametrize("name", ["float8e4m3fnuz", "float8e5m2fnuz"])
def test_onnx_fnuz_unsupported(name: str) -> None:
    """FNUZ formats are not aliases of DaCe's FP8 formats."""
    assert donnx.converters.onnx_type_str_to_typeclass(f"tensor({name})") is None
    if HAS_FP8:
        enum_id = onnx.TensorProto.DataType.Value(name.upper())
        with pytest.raises(ValueError):
            donnx.converters.onnx_tensor_type_to_typeclass(enum_id)


@pytest.mark.skipif(not HAS_FP8, reason="Cast-19 requires ONNX 1.14 or newer")
@pytest.mark.parametrize("target", [dace.float8_e4m3fn, dace.float8_e5m2])
@pytest.mark.parametrize("saturate", [0, 1])
def test_pure_cast_rejects_fp8(target: dace.dtypes.typeclass, saturate: int) -> None:
    """A schema-valid FP8 conversion cannot be lowered to a plain assignment."""
    # Only the operator implementations depend on PyTorch.
    pytest.importorskip("torch", reason="PyTorch not installed. Please install with: pip install dace[ml]")
    from dace.libraries.onnx.op_implementations import array_ops

    sdfg = dace.SDFG("cast_to_fp8")
    sdfg.add_array("X", [1], dace.float32)
    sdfg.add_array("Y", [1], target)
    state = sdfg.add_state()
    cast_type = donnx.get_onnx_node("Cast", version=19)
    cast = cast_type("Cast", to=donnx.converters.typeclass_to_onnx_tensor_type_int(target), saturate=saturate)
    state.add_node(cast)
    state.add_edge(state.add_read("X"), None, cast, "input", sdfg.make_array_memlet("X"))
    state.add_edge(cast, "output", state.add_write("Y"), None, sdfg.make_array_memlet("Y"))

    cast.validate(sdfg, state)
    assert not array_ops.PureCast.forward_can_be_applied(cast, state, sdfg)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
