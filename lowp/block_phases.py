# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Compile block products and the actual conversion maps from their DaCe expansions."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import common
import gemm

import dace
from dace.libraries.blas import blas_helpers, block_formats, block_scaled_layout

if TYPE_CHECKING:
    import cupy as cp

    from dace.codegen.compiled_sdfg import CompiledSDFG


# Aligned sizes share a symbolic square template; smaller smoke cases can use fixed extents.
_TEMPLATE_SIZE = 128
_PROGRAMS: dict[tuple[str, str, str, str, int], CompiledSDFG] = {}


def _conversion(converted: dace.SDFG, phase: str) -> dace.SDFG:
    """Keep the initial pair of maps and expose their outputs instead of running the product."""
    maps = converted.start_state
    for other in list(converted.states()):
        if other is not maps:
            converted.remove_node(other)
    for unused in set(converted.arrays) - {access.data for access in maps.data_nodes()}:
        converted.remove_data(unused)
    suffix = "wide" if phase == "widening" else "decoded"
    for operand in ("_a", "_b"):
        converted.arrays[f"{operand}_{suffix}"].transient = False
    return converted


def _graph(device: str, preset: str, implementation: str, phase: str, unit: int) -> dace.SDFG:
    """Build a graph for all 128-aligned sizes, or a smaller fixed-size smoke case.

    :param unit: Square template extent. All three full sizes reuse one compiled program per operation.
    :param phase: ``end_to_end``, prepared ``kernel``, or an isolated pair of conversion maps.
    """
    # Import the graph factory only once block.py has made the test helpers available.
    import block_scaled_matmul_test as matmul

    storage = dace.StorageType.Default if device == "cpu" else dace.StorageType.GPU_Global
    tiles = dace.symbol("ntiles") if unit == _TEMPLATE_SIZE else 1
    if phase == "tiling":
        graph = dace.SDFG("scale_tiling")
        state = graph.add_state()
        shape = (unit * tiles, (unit // block_formats.FORMATS[preset].block_size) * tiles)
        for name in ("sa", "sb"):
            target = name + "_tiled"
            graph.add_array(name, shape, dace.uint8, storage=storage)
            block_scaled_layout.tile_scales(graph, state, name, target)
            graph.arrays[target].transient = False
        return graph

    graph = matmul.make_sdfg(preset, unit, unit, unit, implementation, storage=storage)
    node, state = matmul._product(graph)
    if unit == _TEMPLATE_SIZE:
        graph.add_symbol("ntiles", tiles.dtype)
        for desc in graph.arrays.values():
            desc.set_shape([extent * tiles for extent in desc.shape])
    if phase == "kernel" and device == "cuda":
        node.scale_layout = "native"
        for name in ("sa", "sb"):
            desc = graph.arrays[name]
            desc.set_shape(block_scaled_layout.tiled_shape(*desc.shape))
    for edge in state.edges():
        desc = graph.arrays[edge.data.data]
        edge.data.subset = dace.subsets.Range.from_array(desc)
        edge.data.volume = desc.total_size

    if phase in ("widening", "dequantization"):
        return _conversion(node.implementations[node.implementation].expansion(node, state, graph), phase)
    if preset == "nvfp4":
        graph.add_scalar("tensor_alpha", dace.float32)
        node.alpha = blas_helpers.connect_scale(graph, state, node, "alpha", "tensor_alpha")
    graph.expand_library_nodes()
    if device != "cpu":
        if implementation == "dequant":
            expected = "cublasGemmEx(" if device == "cuda" else "hipblasSgemm("
        else:
            expected = "cublaslt.matmul(" if device == "cuda" else "hipblaslt.matmul("
        if not any(
            isinstance(tasklet, dace.nodes.Tasklet) and expected in tasklet.code.as_string
            for tasklet, _ in graph.all_nodes_recursive()
        ):
            raise RuntimeError(f"Expected {expected} for {preset}/{implementation}; check the BLAS override")
    return graph


def measure_graph(
    device: str,
    preset: str,
    implementation: str,
    phase: str,
    size: int,
    repetitions: int,
    stream: cp.cuda.Stream | None,
    **arrays: Any,
) -> list[float]:
    """Bind a resident graph to the same stream as direct Lt and measure pre-marshaled calls.

    :param arrays: Input and output buffers, plus the NVFP4 scalar for product phases.
    :return: Separate synchronized host and (on GPU) stream event samples.
    """
    unit = _TEMPLATE_SIZE if size % _TEMPLATE_SIZE == 0 else size
    if unit == _TEMPLATE_SIZE:
        arrays["ntiles"] = size // unit
    key = device, preset, implementation, phase, unit
    program = _PROGRAMS.get(key)
    if program is None:
        graph = _graph(*key)
        graph.name = f"lowp_block_{device}_{preset}_{implementation}_{phase}_{unit}"
        program = gemm._compile(graph, stream, **arrays)
        _PROGRAMS[key] = program
    args = program.construct_arguments(**arrays)
    call = functools.partial(program.fast_call, *args, do_gpu_check=True)
    try:
        return common.measure(call, device, repetitions, stream=stream)
    except RuntimeError:
        # A failed fast_call may unload the program, invalidating all its function pointers.
        del _PROGRAMS[key]
        raise
