# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Exercise the block-scaled layout maps on the CPU without a vendor toolkit."""

import ml_dtypes
import numpy as np

import dace
from dace.libraries.blas.block_scaled_layout import swap_nibbles, tile_scales, tiled_shape


def tiled_scales(plain: np.ndarray) -> np.ndarray:
    """Arrange plain scales in cuBLASLt order by permuting axes, independently of the tasklet's index arithmetic.

    :param plain: Matrix indexed by operand row and K-block.
    :return: Padded matrix whose storage is a row-major sequence of 128-by-4 tiles.
    """
    rows, blocks = plain.shape
    padded = np.pad(plain, ((0, -rows % 128), (0, -blocks % 4)))
    row_tiles, block_tiles = padded.shape[0] // 128, padded.shape[1] // 4
    # Group tiles first, then interleave four groups of 32 rows within each tile.
    grouped = padded.reshape(row_tiles, 4, 32, block_tiles, 4)
    return grouped.transpose(0, 3, 2, 1, 4).reshape(padded.shape)


def test_tile_scales() -> None:
    """Check every offset and padding byte, varying both symbolic extents on a single compiled map."""
    sdfg = dace.SDFG("tile_block_scales")
    sdfg.add_array("plain", [dace.symbol("R"), dace.symbol("B")], dace.uint8)
    tile_scales(sdfg, sdfg.add_state(), "plain", "tiled")
    sdfg.arrays["tiled"].transient = False
    compiled = sdfg.compile()

    rng = np.random.default_rng(42)
    for rows, blocks in ((1, 1), (1, 9), (33, 1), (128, 4), (128, 7), (129, 4), (129, 5), (256, 12), (259, 11)):
        # Two byte planes give each source position a unique nonzero label even across multiple tiles.
        labels = np.arange(1, rows * blocks + 1, dtype=np.uint16)
        plain = rng.permutation(labels).reshape(rows, blocks)
        expected = tiled_scales(plain)
        assert tiled_shape(rows, blocks) == expected.shape
        got = np.zeros_like(expected)
        result = np.empty(expected.shape, np.uint8)
        for shift in (0, 8):
            result.fill(0xA5)
            compiled(plain=(plain >> shift).astype(np.uint8), tiled=result, R=rows, B=blocks)
            got |= result.astype(np.uint16) << shift
        np.testing.assert_array_equal(np.sort(got[got != 0]), labels)
        assert not got[expected == 0].any()
        np.testing.assert_array_equal(got, expected)


def test_nvfp4_scale_bytes() -> None:
    """Move all E4M3 bit patterns verbatim, including signed zeros and NaNs, and handle a static singleton."""
    sdfg = dace.SDFG("tile_nvfp4_scales")
    state = sdfg.add_state()
    args = {}
    for name, shape in (("scales", (129, 5)), ("singleton", (1, 1))):
        sdfg.add_array(name, shape, dace.float8_e4m3fn)
        target = name + "_tiled"
        tile_scales(sdfg, state, name, target)
        sdfg.arrays[target].transient = False
        values = np.empty(shape, ml_dtypes.float8_e4m3fn)
        values.view(np.uint8).flat[:] = np.arange(values.size, dtype=np.uint8) + 0xB8
        args[name] = values
        args[target] = np.full(tiled_shape(*shape), 0xA5, np.uint8)
    sdfg.compile()(**args)
    for name in ("scales", "singleton"):
        np.testing.assert_array_equal(args[name + "_tiled"], tiled_scales(args[name].view(np.uint8)))


def test_swap_nibbles() -> None:
    """Check both FP4 codes directly for all 256 packed pairs; a dot product cannot observe a symmetric swap."""
    sdfg = dace.SDFG("repack_fp4")
    sdfg.add_array("packed", [16, 16], dace.uint8)
    swap_nibbles(sdfg, sdfg.add_state(), "packed", "swapped")
    sdfg.arrays["swapped"].transient = False
    packed = np.arange(256, dtype=np.uint8).reshape(16, 16).copy()
    swapped = np.empty_like(packed)
    sdfg.compile()(packed=packed, swapped=swapped)
    np.testing.assert_array_equal(swapped, packed.T)


if __name__ == "__main__":
    test_tile_scales()
    test_nvfp4_scale_bytes()
    test_swap_nibbles()
