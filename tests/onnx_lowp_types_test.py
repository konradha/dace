# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""ONNX tensor type conversion and pure Cast eligibility for low-precision types."""

import pytest

onnx = pytest.importorskip("onnx", reason="ONNX not installed. Please install with: pip install dace[ml]")

import dace
import dace.libraries.onnx as donnx

pytestmark = pytest.mark.onnx

# TensorProto wire IDs are independent of DaCe's converter tables.
TENSOR_TYPES = [(dace.float32, "float", 1), (dace.bfloat16, "bfloat16", 16)]
_FP8_TYPES = [(dace.float8_e4m3fn, "float8e4m3fn", 17), (dace.float8_e5m2, "float8e5m2", 19)]
FNUZ_TYPES = [("float8e4m3fnuz", 18), ("float8e5m2fnuz", 20)]
FP8_TARGETS = tuple(dtype for dtype, _, _ in _FP8_TYPES)

# ONNX 1.14 introduced the FP8 enums and Cast-19. Older releases must still map FLOAT.
HAS_FP8 = hasattr(onnx.TensorProto, "FLOAT8E4M3FN")
if HAS_FP8:
    TENSOR_TYPES.extend(_FP8_TYPES)


@pytest.mark.parametrize("dtype, name, enum_id", TENSOR_TYPES)
def test_onnx_tensor_type(dtype: dace.dtypes.typeclass, name: str, enum_id: int) -> None:
    """Check both conversion directions against the ONNX enum and schema spelling."""
    assert onnx.TensorProto.DataType.Name(enum_id) == name.upper()
    assert donnx.converters.typeclass_to_onnx_tensor_type_int(dtype) == enum_id
    assert donnx.converters.onnx_tensor_type_to_typeclass(enum_id) == dtype
    assert donnx.converters.typeclass_to_onnx_str(dtype) == name
    assert donnx.converters.onnx_type_str_to_typeclass(f"tensor({name})") == dtype


@pytest.mark.parametrize("name, enum_id", FNUZ_TYPES)
def test_onnx_fnuz_unsupported(name: str, enum_id: int) -> None:
    """FNUZ formats are not aliases of DaCe's FP8 formats."""
    assert donnx.converters.onnx_type_str_to_typeclass(f"tensor({name})") is None
    if HAS_FP8:
        with pytest.raises(ValueError):
            donnx.converters.onnx_tensor_type_to_typeclass(enum_id)


@pytest.mark.skipif(not HAS_FP8, reason="Cast-19 requires ONNX 1.14 or newer")
@pytest.mark.parametrize("target", FP8_TARGETS)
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
    for dtype, name, enum_id in TENSOR_TYPES:
        test_onnx_tensor_type(dtype, name, enum_id)
    for name, enum_id in FNUZ_TYPES:
        test_onnx_fnuz_unsupported(name, enum_id)
    if HAS_FP8:
        for target in FP8_TARGETS:
            for saturate in (0, 1):
                test_pure_cast_rejects_fp8(target, saturate)
