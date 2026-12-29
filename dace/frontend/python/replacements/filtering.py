# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.
"""
Contains replacements for filtering functions. This module includes functions from both
NumPy's Indexing Routines and Sorting, Searching, and Counting Functions.
"""

from numbers import Number

from dace import SDFG, Memlet, SDFGState, data, nodes, subsets
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python.replacements.operators import _constant_code, result_type
from dace.frontend.python.replacements.utils import ProgramVisitor, broadcast_together, cast_str


def merge_node_expresses_where(arrays: dict, cond: str, left: str, right: str, out: str) -> bool:
    """Whether ``out = where(cond, left, right)`` is exactly a MergeLibraryNode: three arrays of one type (so no
    cast), and a condition that does not widen the result."""
    if left not in arrays or right not in arrays or arrays[left].dtype != arrays[right].dtype:
        return False
    return list(broadcast_together(arrays[cond].shape, arrays[out].shape)[0]) == list(arrays[out].shape)


def where_as_merge_node(
    state: SDFGState,
    cond: str,
    left: str,
    right: str,
    out: str,
    left_node: nodes.AccessNode | None,
    right_node: nodes.AccessNode | None,
    generated_nodes: set[nodes.Node] | None,
) -> None:
    """Wire ``out = where(cond, left, right)`` as a MergeLibraryNode, reusing the given access nodes."""
    from dace.libraries.standard.nodes import MergeLibraryNode  # Avoid import loop

    arrays = state.sdfg.arrays
    node = MergeLibraryNode("_where_")
    new_nodes = [node, state.add_write(out)]
    state.add_edge(node, node.OUTPUT_CONNECTOR_NAME, new_nodes[1], None, Memlet.from_array(out, arrays[out]))
    for conn, name, given in (
        (node.TRUE_CONNECTOR_NAME, left, left_node),
        (node.FALSE_CONNECTOR_NAME, right, right_node),
        (node.MASK_CONNECTOR_NAME, cond, None),
    ):
        src = given or state.add_read(name)
        new_nodes += [] if given else [src]
        state.add_edge(src, None, node, conn, Memlet.from_array(name, arrays[name]))
    if generated_nodes is not None:
        generated_nodes.update(new_nodes)


@oprepo.replaces("numpy.where")
def _array_array_where(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    cond_operand: str,
    left_operand: str | Number | None = None,
    right_operand: str | Number | None = None,
    generated_nodes: set[nodes.Node] | None = None,
    left_operand_node: nodes.AccessNode | None = None,
    right_operand_node: nodes.AccessNode | None = None,
):
    if left_operand is None or right_operand is None:
        raise ValueError("numpy.where is only supported for the case where x and y are given")

    cond_arr = sdfg.arrays[cond_operand]
    left_arr = sdfg.arrays[left_operand] if left_operand in sdfg.arrays else None
    right_arr = sdfg.arrays[right_operand] if right_operand in sdfg.arrays else None

    # Pass literals by value so they stay weak, unlike explicitly typed scalar descriptors.
    restype, (left_cast, right_cast) = result_type([left_arr or left_operand, right_arr or right_operand])

    left_shape = left_arr.shape if left_arr else [1]
    right_shape = right_arr.shape if right_arr else [1]
    cond_shape = cond_arr.shape if cond_arr else [1]

    # The result has the broadcast shape of all three arguments: a condition wider than both operands widens it
    full_shape = broadcast_together(broadcast_together(left_shape, right_shape)[0], cond_shape)[0]
    (out_shape, all_idx_dict, out_idx, left_idx, _) = broadcast_together(left_shape, full_shape)
    right_idx = broadcast_together(right_shape, full_shape)[3]
    cond_idx = broadcast_together(cond_shape, full_shape)[3]

    # Fix for Scalars
    if isinstance(left_arr, data.Scalar):
        left_idx = subsets.Range([(0, 0, 1)])
    if isinstance(right_arr, data.Scalar):
        right_idx = subsets.Range([(0, 0, 1)])
    if isinstance(cond_arr, data.Scalar):
        cond_idx = subsets.Range([(0, 0, 1)])

    if left_arr is None and right_arr is None:
        raise ValueError("Both x and y cannot be scalars in numpy.where")
    storage = left_arr.storage if left_arr else right_arr.storage

    out_operand, out_arr = sdfg.add_transient(
        visitor.get_target_name(), out_shape, restype, storage, find_new_name=True
    )

    singleton = list(out_shape) == [1]
    if not singleton and merge_node_expresses_where(
        sdfg.arrays, cond_operand, left_operand, right_operand, out_operand
    ):
        where_as_merge_node(
            state,
            cond_operand,
            left_operand,
            right_operand,
            out_operand,
            left_operand_node,
            right_operand_node,
            generated_nodes,
        )
        return out_operand

    def input_memlet(name, index):
        return Memlet.from_array(name, sdfg.arrays[name]) if singleton else Memlet.simple(name, index)

    branches = []
    inputs = {"__incond": input_memlet(cond_operand, cond_idx)}
    input_nodes = {}
    for arr, operand, connector, cast, index, given in (
        (left_arr, left_operand, "__in1", left_cast, left_idx, left_operand_node),
        (right_arr, right_operand, "__in2", right_cast, right_idx, right_operand_node),
    ):
        if arr is None:
            # A bare floating literal would promote the C++ conditional to double.
            expr = _constant_code(operand)
            cast = cast or cast_str(restype)
        else:
            expr = connector
            inputs[connector] = input_memlet(operand, index)
            if given is not None:
                input_nodes[operand] = given
        branches.append(f"{cast}({expr})" if cast else expr)
    code = f"__out = {branches[0]} if __incond else {branches[1]}"

    if singleton:
        tasklet = state.add_tasklet("_where_", inputs.keys(), {"__out"}, code)
        out = state.add_write(out_operand)
        if generated_nodes is not None:
            generated_nodes.update((tasklet, out))
        for connector, memlet in inputs.items():
            name = memlet.data
            src = input_nodes.get(name) or state.add_read(name)
            if generated_nodes is not None and name not in input_nodes:
                generated_nodes.add(src)
            state.add_edge(src, None, tasklet, connector, memlet)
        state.add_edge(tasklet, "__out", out, None, Memlet.from_array(out_operand, out_arr))
    else:
        tasklet, me, mx = state.add_mapped_tasklet(
            "_where_",
            all_idx_dict,
            inputs,
            code,
            {"__out": Memlet.simple(out_operand, out_idx)},
            external_edges=True,
            input_nodes=input_nodes,
        )
        if generated_nodes is not None:
            generated_nodes.update((tasklet, me, mx))
            generated_nodes.update(e.src for e in state.in_edges(me) if e.src not in input_nodes.values())
            generated_nodes.update(e.dst for e in state.out_edges(mx))

    return out_operand


@oprepo.replaces("numpy.select")
def _array_array_select(
    visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, cond_list: list[str], choice_list: list[str], default=None
):
    if len(cond_list) != len(choice_list):
        raise ValueError("numpy.select is only valid with same-length condition and choice lists")

    default_operand = default if default is not None else 0

    i = len(cond_list) - 1
    cond_operand = cond_list[i]
    left_operand = choice_list[i]
    right_operand = default_operand
    right_operand_node = None
    out_operand = None
    while i >= 0:
        generated_nodes = set()
        out_operand = _array_array_where(
            visitor,
            sdfg,
            state,
            cond_operand,
            left_operand,
            right_operand,
            generated_nodes=generated_nodes,
            right_operand_node=right_operand_node,
        )
        i -= 1
        cond_operand = cond_list[i]
        left_operand = choice_list[i]
        right_operand = out_operand
        right_operand_node = None
        for nd in generated_nodes:
            if isinstance(nd, nodes.AccessNode) and nd.data == out_operand:
                right_operand_node = nd

    return out_operand
