# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""CPU conformance tests for block-scaled products, including the bytes consumed by the inner E4M3 product."""

import ml_dtypes
import numpy as np
import pytest
from block_scaled_reference import PRESETS, check_result, decode, quantize

import dace
from dace.libraries.blas import BlockScaledMatMul
from dace.libraries.blas.block_formats import FORMATS, decode_table, widening_table

INPUTS = {"_a": "a", "_a_scale": "sa", "_b": "b", "_b_scale": "sb"}
FP8 = {"mxfp8_e4m3": dace.float8_e4m3fn, "mxfp8_e5m2": dace.float8_e5m2}


def _wire(state: dace.SDFGState, node: BlockScaledMatMul, inputs: dict[str, str], output: str) -> None:
    """Connect ``node`` to whole arrays in ``state``."""
    state.add_node(node)
    for connector, name in inputs.items():
        state.add_edge(state.add_read(name), None, node, connector, dace.Memlet(name))
    state.add_edge(node, "_c", state.add_write(output), None, dace.Memlet(output))


def make_sdfg(
    preset: str,
    m: int,
    n: int,
    k: int,
    implementation: str = "pure",
    dtype: dace.dtypes.typeclass = dace.float32,
    alpha: float = 1,
    low_first: bool = True,
    storage: dace.StorageType = dace.StorageType.Default,
) -> dace.SDFG:
    """Build a single block-scaled product over contiguous raw codes and plain scales.

    :param preset: Element and block scale format.
    :param m: Rows of A.
    :param n: Rows of B.
    :param k: Logical elements per row before packing.
    :param implementation: Expansion to select on the node.
    :param dtype: Output type.
    :param alpha: Tensor scale product.
    :param low_first: Whether even FP4 indices occupy the low nibble.
    :param storage: Storage of all five arrays.
    :return: An SDFG with inputs ``a``, ``sa``, ``b``, ``sb`` and output ``c``.
    """
    fmt = FORMATS[preset]
    sdfg = dace.SDFG(f"block_{preset}_{implementation}_{m}_{n}_{k}_{dtype.to_string()}")
    for name, rows in (("a", m), ("b", n)):
        sdfg.add_array(name, [rows, k // fmt.packing], dace.uint8, storage=storage)
        sdfg.add_array(f"s{name}", [rows, k // fmt.block_size], dace.uint8, storage=storage)
    sdfg.add_array("c", [m, n], dtype, storage=storage)
    node = BlockScaledMatMul("product", preset, alpha=alpha, fp4_low_nibble_first=low_first)
    node.implementation = implementation
    _wire(sdfg.add_state(), node, INPUTS, "c")
    return sdfg


def _product(sdfg: dace.SDFG) -> tuple[BlockScaledMatMul, dace.SDFGState]:
    """Return the single block-scaled product and its containing state."""
    (product,) = ((node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, BlockScaledMatMul))
    return product


def test_small_format_tables() -> None:
    """Check every small-format code, including the sign bit of negative zero."""
    positive = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    fp4 = np.concatenate((positive, -positive))
    for preset in ("mxfp4", "nvfp4"):
        np.testing.assert_array_equal(decode_table(preset).view(np.uint32), fp4.view(np.uint32))
    # E4M3 encodings of the same eight magnitudes, with the sign bit clear and set.
    e4m3 = np.array([0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C], np.uint8)
    np.testing.assert_array_equal(widening_table("mxfp4"), np.concatenate((e4m3, e4m3 | 0x80)))
    for preset, scalar in (("mxfp6_e2m3", ml_dtypes.float6_e2m3fn), ("mxfp6_e3m2", ml_dtypes.float6_e3m2fn)):
        expected = np.arange(64, dtype=np.uint8).view(scalar).astype(np.float32)
        widened = widening_table(preset).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
        np.testing.assert_array_equal(widened.view(np.uint32), expected.view(np.uint32))
        np.testing.assert_array_equal(decode_table(preset).view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("preset", PRESETS)
def test_pure_and_alternate_representation(preset: str) -> None:
    """Check the raw product against FP64 and require the typed or widened product to match it bit for bit."""
    m, n, k = 3, 4, 64
    rng = np.random.default_rng(42)
    a, sa, fa = quantize(rng.standard_normal((m, k), dtype=np.float32), preset)
    b, sb, fb = quantize(rng.standard_normal((n, k), dtype=np.float32), preset)
    alpha = float(fa * fb) if preset == "nvfp4" else -1.375
    sdfg = make_sdfg(preset, m, n, k, alpha=alpha)

    # FP8 has typed elements, NVFP4 has typed scales. MXFP4 and MXFP6 widen to E4M3 instead.
    typed = {}
    if preset in FP8:
        typed = {"_a": a, "_b": b}
    elif preset == "nvfp4":
        typed = {"_a_scale": sa, "_b_scale": sb}

    inputs = INPUTS.copy()
    typed_args = {}
    for connector, raw in typed.items():
        name = f"typed_{inputs[connector]}"
        dtype = FP8.get(preset, dace.float8_e4m3fn)
        sdfg.add_array(name, raw.shape, dtype)
        inputs[connector] = name
        typed_args[name] = np.empty_like(raw, dtype=dtype.type)

    other = BlockScaledMatMul("alternate", preset, alpha=alpha)
    other.implementation = "pure" if typed else "widen"
    sdfg.add_array("alternate_c", [m, n], dace.float32)
    _wire(sdfg.start_state, other, inputs, "alternate_c")
    compiled = sdfg.compile()
    c = np.empty((m, n), np.float32)
    alternate = np.empty_like(c)

    def run() -> None:
        # Keep distinct owned buffers, copying the bits rather than converting the code values.
        for connector, raw in typed.items():
            typed_args[inputs[connector]].view(np.uint8)[:] = raw
        c.fill(np.nan)
        alternate.fill(np.nan)
        compiled(a=a, sa=sa, b=b, sb=sb, c=c, alternate_c=alternate, **typed_args)
        np.testing.assert_array_equal(alternate.view(np.uint32), c.view(np.uint32))

    run()
    check_result(c, a, sa, b, sb, preset, alpha)

    # Distinct scales per block on both sides. UE4M3 has a smaller range and ignores its sign bit.
    count = sa.size + sb.size
    if preset == "nvfp4":
        scales = np.linspace(1, 126, count, dtype=np.uint8)
        scales[scales == 0x38] = 0x39
        scales[1] = 0xB8
    else:
        scales = rng.permutation(np.linspace(107, 147, count, dtype=np.uint8))
    sa.flat[:] = scales[: sa.size]
    sb.flat[:] = scales[sa.size :]
    if preset.startswith("mxfp6"):
        # The upper two bits are not part of an FP6 code.
        a |= 0xC0
        b |= 0x80
    run()
    check_result(c, a, sa, b, sb, preset, alpha)

    if preset == "nvfp4":
        signed = c.copy()
        sa[0, 1] = 0x38
        run()
        np.testing.assert_array_equal(c, signed)
    elif preset in FP8:
        # With unit scales and B filled with ones, only A's first column contributes.
        sa.fill(127)
        sb.fill(127)
        a.fill(0)
        if preset == "mxfp8_e4m3":
            b.fill(0x38)
            a[:, 0] = [0x7F, 0xFF, 0xB8]  # Both NaNs and -1.
            run()
            assert np.isnan(c[:2]).all()
            assert (c[2] == -alpha).all()
        else:
            b.fill(0x3C)
            a[:, 0] = [0x7C, 0xFC, 0x7D]  # +inf, -inf, NaN. Alpha is negative.
            run()
            assert np.isneginf(c[0]).all()
            assert np.isposinf(c[1]).all()
            assert np.isnan(c[2]).all()


def test_ue8m0_extremes() -> None:
    """Apply combined exponents to the block sum, not to individual inputs or a separately rounded scale product."""
    sdfg = make_sdfg("mxfp4", 4, 5, 32)
    a = np.zeros((4, 16), np.uint8)
    b = np.zeros((5, 16), np.uint8)
    # The diagonal tests 2^-127 * 2^127 in both orders, 0.5^2 * 2^128, and cancellation before scaling.
    a[:, 0] = [2, 2, 1, 0x44]
    b[:, 0] = [2, 2, 1, 0xC4, 2]
    sa = np.array([[0], [254], [191], [190]], np.uint8)
    sb = np.array([[254], [0], [191], [190], [255]], np.uint8)
    c = np.full((4, 5), -1.0, np.float32)
    sdfg(a=a, sa=sa, b=b, sb=sb, c=c)
    np.testing.assert_array_equal(c.diagonal(), [1.0, 1.0, 2.0**126, 0.0])
    assert np.isnan(c[:, 4]).all()


@dace.program
def frontend(
    a: dace.uint8[2, 16],
    sa: dace.uint8[2, 1],
    b: dace.uint8[3, 16],
    sb: dace.uint8[3, 1],
    c: dace.float16[2, 3],
    d: dace.bfloat16[2, 3],
    alpha: dace.float32,
) -> None:
    """Mutate two narrow outputs using the same runtime alpha and opposite FP4 packing orders."""
    dace.libraries.blas.block_scaled_matmul(a, sa, b, sb, c, preset="mxfp4", alpha=alpha)
    dace.libraries.blas.block_scaled_matmul(a, sa, b, sb, d, preset="mxfp4", alpha=alpha, fp4_low_nibble_first=False)


def test_frontend_widen_and_round_once() -> None:
    """Round-trip the frontend graph and observe widened bytes: a dot product alone hides pairwise permutations."""
    sdfg = frontend.to_sdfg(simplify=False)
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, BlockScaledMatMul):
            node.implementation = "widen"
    sdfg = dace.SDFG.from_json(sdfg.to_json())
    # Expose the actual array read by each inner product, without duplicating the unpacking tasklet in the test.
    for state in sdfg.states():
        for node in list(state.nodes()):
            if not isinstance(node, BlockScaledMatMul):
                continue
            name = "low" if node.fp4_low_nibble_first else "high"
            (output,) = (edge.dst for edge in state.out_edges(node))
            state.expand_library_node(node, node.implementation)
            (nested,) = (edge.src for edge in state.in_edges(output))
            inner, compute = _product(nested.sdfg)
            wide = next(compute.in_edges_by_connector(inner, "_a")).data.data
            nested.sdfg.arrays[wide].transient = False
            nested.add_out_connector(wide)
            sdfg.add_array(name, [2, 32], dace.uint8)
            state.add_edge(nested, wide, state.add_write(name), None, dace.Memlet(name))
    compiled = sdfg.compile()
    a = np.full((2, 16), 0x21, np.uint8)
    a[1] = np.arange(16, dtype=np.uint8) * 17
    b = np.random.default_rng(9).integers(0, 256, (3, 16), dtype=np.uint8)
    sa = np.array([[127], [128]], np.uint8)
    sb = np.array([[126], [127], [129]], np.uint8)
    c = np.empty((2, 3), np.float16)
    d = np.empty((2, 3), ml_dtypes.bfloat16)
    low = np.empty((2, 32), np.uint8)
    high = np.empty_like(low)
    for alpha in (np.float32(1.1), np.float32(-0.75)):
        compiled(a=a, sa=sa, b=b, sb=sb, c=c, d=d, alpha=alpha, low=low, high=high)
        # The two nibbles of 0x21 encode 0.5 and 1, i.e., E4M3 bytes 0x30 and 0x38.
        np.testing.assert_array_equal(low[0], np.tile([0x30, 0x38], 16))
        np.testing.assert_array_equal(high[0], np.tile([0x38, 0x30], 16))
        for output, low_first in ((c, True), (d, False)):
            check_result(output, a, sa, b, sb, "mxfp4", alpha, low_first)
            exact = decode(a, sa, "mxfp4", low_first) @ decode(b, sb, "mxfp4", low_first).T
            rounded = (exact.astype(np.float32) * alpha).astype(output.dtype)
            np.testing.assert_array_equal(output.view(np.uint16), rounded.view(np.uint16))


# Maxima just above the largest finite code distinguish OCP shared exponents from ceil(log2(amax / max)).
MX_CASES = (
    ("mxfp8_e4m3", 480, 448, 1 / 8),
    ("mxfp8_e5m2", 63488, 57344, 1 / 4),
    ("mxfp6_e2m3", 7.875, 7.5, 1 / 8),
    ("mxfp6_e3m2", 31, 28, 1 / 4),
    ("mxfp4", 7, 6, 1 / 2),
)


@pytest.mark.parametrize("preset,peak,limit,step", MX_CASES)
def test_mx_quantization(preset: str, peak: float, limit: float, step: float) -> None:
    """Check saturation, ties to even, a zero block and the smallest allowed shared exponent."""
    x = np.zeros((1, 96), np.float32)
    x[0, :4] = [4 * peak, -4 * peak, 4 + 2 * step, 4 + 6 * step]
    x[0, 64] = np.finfo(np.float32).tiny / 8
    codes, scales, factor = quantize(x, preset)
    np.testing.assert_array_equal(scales, [[129, 127, 0]])
    assert factor == 1
    y = decode(codes, scales, preset)
    np.testing.assert_array_equal(y[0, :4], [4 * limit, -4 * limit, 4, 4 + 8 * step])
    assert not y[0, 32:64].any()


def test_nvfp4_quantization() -> None:
    """Separate the tensor factor from UE4M3 block scales and E2M1 rounding."""
    x = np.zeros((1, 48), np.float32)
    x[0, 0] = 0.5 * 6 * 448  # Half the product of the largest element and block scale.
    x[0, 16:19] = [3, 0.625, 0.875]
    codes, scales, factor = quantize(x, "nvfp4")
    assert factor == 0.5
    np.testing.assert_array_equal(scales, [[0x7E, 0x38, 0]])
    np.testing.assert_array_equal(codes[0, [0, 8, 9]], [7, 0x27, 4])
    assert not codes[0, 16:].any()


@pytest.mark.parametrize("name", (*INPUTS.values(), "c"))
@pytest.mark.parametrize("inner_stride", [1, 2])
def test_reject_noncontiguous(name: str, inner_stride: int) -> None:
    """Reject row padding even at unit inner stride, and reject gaps within a row."""
    sdfg = make_sdfg("mxfp4", 3, 4, 64)
    desc = sdfg.arrays[name]
    rows, width = desc.shape
    pitch = width + 1 if inner_stride == 1 else width * inner_stride
    desc.strides = (pitch, inner_stride)
    desc.total_size = rows * pitch
    node, state = _product(sdfg)
    with pytest.raises(ValueError, match="contiguous row-major"):
        node.validate(sdfg, state)


INVALID_TYPES = (("a", dace.float8_e4m3fn), ("b", dace.float32), ("sa", dace.float8_e4m3fn), ("c", dace.float64))


@pytest.mark.parametrize("name,dtype", INVALID_TYPES)
def test_reject_container(name: str, dtype: dace.dtypes.typeclass) -> None:
    """Reject wrong element, scale and output types before generating code."""
    sdfg = make_sdfg("mxfp8_e5m2", 3, 4, 64)
    sdfg.arrays[name].dtype = dtype
    node, state = _product(sdfg)
    with pytest.raises(ValueError, match="output _c" if name == "c" else "containers"):
        node.validate(sdfg, state)


@pytest.mark.parametrize("connector", ["_a_scale", "_b", "_b_scale", "_c"])
@pytest.mark.parametrize("axis", [0, 1])
def test_reject_mismatched_extent(connector: str, axis: int) -> None:
    """Change one extent without introducing padding that would invalidate the layout on its own."""
    sdfg = make_sdfg("mxfp4", 3, 4, 64)
    node, state = _product(sdfg)
    (edge,) = state.edges_by_connector(node, connector)
    name = edge.data.data
    desc = sdfg.arrays[name]
    shape = list(desc.shape)
    shape[axis] *= 2
    sdfg.arrays[name] = dace.data.Array(desc.dtype, shape)
    edge.data.subset = dace.subsets.Range.from_array(sdfg.arrays[name])
    with pytest.raises(ValueError, match="has shape"):
        node.validate(sdfg, state)


def test_reject_invalid_block_or_layout() -> None:
    """NVFP4 accepts a single 16-element block; MXFP4 rejects a trailing half block."""
    sdfg = make_sdfg("nvfp4", 2, 3, 16)
    node, state = _product(sdfg)
    node.validate(sdfg, state)
    node.scale_layout = "native"
    with pytest.raises(ValueError, match="native scale layout"):
        node.implementations["pure"].expansion(node, state, sdfg)

    sdfg = make_sdfg("mxfp4", 2, 3, 48)
    node, state = _product(sdfg)
    with pytest.raises(ValueError, match="block size"):
        node.validate(sdfg, state)


@pytest.mark.parametrize("preset", (*FP8, "nvfp4"))
def test_reject_ineligible_widening(preset: str) -> None:
    """Widening requires sub-byte elements and MX scales."""
    sdfg = make_sdfg(preset, 2, 3, 32, "widen")
    node, state = _product(sdfg)
    with pytest.raises(ValueError, match="widen requires"):
        node.implementations["widen"].expansion(node, state, sdfg)


if __name__ == "__main__":
    test_small_format_tables()
    for preset in PRESETS:
        test_pure_and_alternate_representation(preset)
    test_ue8m0_extremes()
    test_frontend_widen_and_round_once()
    for case in MX_CASES:
        test_mx_quantization(*case)
    test_nvfp4_quantization()
    for name in (*INPUTS.values(), "c"):
        for stride in (1, 2):
            test_reject_noncontiguous(name, stride)
    for name, dtype in INVALID_TYPES:
        test_reject_container(name, dtype)
    for connector in ("_a_scale", "_b", "_b_scale", "_c"):
        for axis in (0, 1):
            test_reject_mismatched_extent(connector, axis)
    test_reject_invalid_block_or_layout()
    for preset in (*FP8, "nvfp4"):
        test_reject_ineligible_widening(preset)
