# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Byte layout conversions for block-scaled matrix products."""

from dace import SDFG, Memlet, SDFGState, dtypes, subsets, symbolic
from dace.codegen.common import sym2cpp

_Extent = int | symbolic.SymbolicType


def tiled_shape(rows: _Extent, blocks: _Extent) -> tuple[_Extent, _Extent]:
    """Return the physical matrix extents for cuBLASLt's 128-row by 4-scale tiles.

    :param rows: Number of operand rows.
    :param blocks: Number of K-blocks per row.
    """
    return 128 * symbolic.int_ceil(rows, 128), 4 * symbolic.int_ceil(blocks, 4)


def _schedule(storage: dtypes.StorageType) -> dtypes.ScheduleType:
    """Launch a device map for device-resident operands."""
    return dtypes.ScheduleType.GPU_Device if storage == dtypes.StorageType.GPU_Global else dtypes.ScheduleType.Default


def tile_scales(sdfg: SDFG, state: SDFGState, source: str, target: str) -> None:
    """Pack plain scale bytes into cuBLASLt tiles, including zeroes for all unused positions.

    :param sdfg: Graph containing the plain scales.
    :param state: State in which to place the conversion map.
    :param source: Plain row-major scale matrix of uint8 codes or typed E4M3 scales.
    :param target: Name of the new padded uint8 transient in the same storage.
    """
    scales = sdfg.arrays[source]
    rows, blocks = scales.shape
    height, pitch = tiled_shape(rows, blocks)
    sdfg.add_transient(target, [height, pitch], dtypes.uint8, storage=scales.storage, alignment=16)

    # Walk the padded output so the same map also writes the padding. Each 128-row strip
    # contains consecutive 512-byte tiles, each indexed by [row % 32, row // 32, block % 4].
    code = f"""const int64_t __pitch = {sym2cpp(pitch)};
const int64_t __offset = (__i % 128) * __pitch + __j;
const int64_t __in_tile = __offset % 512;
const int64_t __row = (__i / 128) * 128 + (__in_tile / 4 % 4) * 32 + __in_tile / 16;
const int64_t __block = (__offset / 512) * 4 + __in_tile % 4;
__out = (__row < ({sym2cpp(rows)}) && __block < ({sym2cpp(blocks)}))
    ? reinterpret_cast<const unsigned char *>(__scales)[__row * ({sym2cpp(scales.strides[0])}) + __block]
    : 0;"""
    tasklet, _, _ = state.add_mapped_tasklet(
        "tile_scales_" + source,
        {"__i": subsets.Range([(0, height - 1, 1)]), "__j": subsets.Range([(0, pitch - 1, 1)])},
        {"__scales": Memlet(data=source, subset=subsets.Range.from_array(scales), volume=1, dynamic=True)},
        code,
        {"__out": Memlet(f"{target}[__i, __j]")},
        schedule=_schedule(scales.storage),
        language=dtypes.Language.CPP,
        external_edges=True,
    )
    # Keep the read inside the guard even when the entire source is a single scale.
    tasklet.in_connectors["__scales"] = dtypes.pointer(scales.dtype)


def swap_nibbles(sdfg: SDFG, state: SDFGState, source: str, target: str) -> None:
    """Exchange the two FP4 codes in each packed byte without converting their values.

    :param sdfg: Graph containing the packed operand.
    :param state: State in which to place the conversion map.
    :param source: Packed uint8 matrix, with two FP4 elements per column.
    :param target: Name of the new uint8 transient with the same shape and storage.
    """
    packed = sdfg.arrays[source]
    rows, width = packed.shape
    sdfg.add_transient(target, packed.shape, dtypes.uint8, storage=packed.storage, alignment=16)
    state.add_mapped_tasklet(
        "swap_nibbles_" + source,
        {"__i": f"0:{rows}", "__j": f"0:{width}"},
        {"__byte": Memlet(f"{source}[__i, __j]")},
        "__out = ((__byte & 0x0f) << 4) | (__byte >> 4);",
        {"__out": Memlet(f"{target}[__i, __j]")},
        schedule=_schedule(packed.storage),
        language=dtypes.Language.CPP,
        external_edges=True,
    )
