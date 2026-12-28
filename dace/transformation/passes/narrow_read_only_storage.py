# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Narrow selected array inputs without changing the precision of their consumers."""

from collections.abc import Iterable, Iterator
from typing import Any

from dace import data, dtypes, nodes, properties, subsets
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.cast_nested_sdfg_arguments import cast_node, retyped
from dace.transformation.passes.insert_explicit_copies import _carry_write_ordering


def _scalar_copy(state: SDFGState, name: str, edge: MultiConnectorEdge[Memlet]) -> tuple[Memlet, Memlet]:
    """Plan the two sides of a widening copy without modifying the original memlet.

    :param state: State containing the copy.
    :param name: Array at the root of the read tree.
    :param edge: Innermost edge of the read.
    :returns: The input and output memlets, one of which is the original edge's memlet.
    """
    dst = edge.dst
    if not isinstance(dst, nodes.AccessNode):
        raise ValueError(f"Cannot narrow {name!r}: direct read by {type(dst).__name__} {dst}")
    arrays = state.sdfg.arrays
    desc = arrays[dst.data]
    if isinstance(desc, (data.View, data.Reference)) or edge.dst_conn is not None:
        raise ValueError(f"Cannot narrow {name!r}: alias through {dst.data!r}")
    if type(desc) is not data.Scalar or type(desc.dtype) is not dtypes.typeclass or desc.dtype != arrays[name].dtype:
        raise ValueError(f"Cannot narrow {name!r}: {dst.data!r} must be a scalar of the original dtype")
    if any(other is not edge and not other.data.is_empty() for other in state.in_edges(dst)):
        raise ValueError(f"Cannot narrow {name!r}: competing writes to {dst.data!r}")

    # The copy can name either endpoint. Resolving by name avoids initializing (and thus mutating)
    # memlets during preflight. Keep the access policy on the side it describes.
    memlet = edge.data
    if memlet.data not in (name, dst.data) or memlet.dynamic or memlet.volume != 1:
        raise ValueError(f"Cannot narrow {name!r}: expected a static single-element read, got {memlet}")
    other = dst.data if memlet.data == name else name
    subset = memlet.other_subset or subsets.Range.from_array(arrays[other])
    if any(not isinstance(s, subsets.Range) or s.num_elements_exact() != 1 for s in (memlet.subset, subset)):
        raise ValueError(f"Cannot narrow {name!r}: expected a single-element subset, got {memlet}")
    side = Memlet(data=other, subset=subset, debuginfo=memlet.debuginfo, allow_oob=memlet.allow_oob)
    return (memlet, side) if memlet.data == name else (side, memlet)


def _reads(sdfg: SDFG, names: frozenset[str]) -> Iterator[tuple[SDFGState, MultiConnectorEdge[Memlet], Memlet, Memlet]]:
    """Find every scalar read, rejecting uses with no safe widening point.

    :param sdfg: Graph owning the selected descriptors.
    :param names: Arrays to narrow in this graph, not in unrelated nested scopes.
    :yields: The state, leaf edge and proposed input and output memlets of each cast.
    """
    for region in sdfg.all_control_flow_regions():
        for code in region.get_meta_codeblocks():
            if code is None:
                continue
            for name in names & code.get_free_symbols():
                raise ValueError(f"Cannot narrow {name!r}: used in control-flow metadata of {region.label!r}")
        for edge in region.edges():
            for name in names & edge.data.used_symbols(union_lhs_symbols=True):
                raise ValueError(f"Cannot narrow {name!r}: used on an interstate edge")

    for state in sdfg.states():
        for name in names & state.free_symbols:
            raise ValueError(f"Cannot narrow {name!r}: used in an expression in state {state.label!r}")
        visited = set()
        for node in state.data_nodes():
            name = node.data
            if name not in names:
                continue
            if node.setzero or node.has_writes(state):
                raise ValueError(f"Cannot narrow {name!r}: written in state {state.label!r}")
            for root in state.out_edges(node):
                if root.data.is_empty():
                    continue
                # A scope connector can fan out to both supported and unsupported consumers.
                for branch in state.memlet_tree(root).traverse_children(include_self=True):
                    edge = branch.edge
                    visited.add(edge)
                    if edge.data.wcr is not None:
                        raise ValueError(f"Cannot narrow {name!r}: reduction on its read path")
                    if branch.children:
                        if not isinstance(edge.dst, nodes.MapEntry) or edge.data.data != name:
                            raise ValueError(f"Cannot narrow {name!r}: unsupported scope boundary at {edge.dst}")
                    else:
                        inp, out = _scalar_copy(state, name, edge)
                        yield state, edge, inp, out
        # A code-to-code memlet can name storage without an AccessNode at either endpoint.
        for edge in state.edges():
            if edge.data.data in names and edge not in visited:
                raise ValueError(f"Cannot narrow {edge.data.data!r}: unsupported data movement in {state.label!r}")


@properties.make_properties
@transformation.explicit_cf_compatible
class NarrowReadOnlyStorage(ppl.Pass):
    """Store selected FP32/FP64 arrays in 16 bits, widening each element into its original scalar.

    Apply before GPU transformation so the device receives the narrow array and the cast stays
    inside the consuming map. Callers must supply the arguments in the new storage type.
    """

    CATEGORY: str = "Optimization Preparation"

    names = properties.SetProperty(element_type=str, desc="Read-only arrays to narrow")
    target_type = properties.TypeClassProperty(default=dtypes.float16, desc="Storage type: float16 or bfloat16")

    def __init__(self, names: Iterable[str] = (), target_type: dtypes.typeclass = dtypes.float16) -> None:
        """Configure the input storage change.

        :param names: Names of arrays in the supplied SDFG.
        :param target_type: Type of the stored elements, not the computation.
        """
        super().__init__()
        self.names = {names} if isinstance(names, str) else frozenset(names)
        self.target_type = target_type

    def modifies(self) -> ppl.Modifies:
        """:returns: The descriptor and dataflow changes made by this pass."""
        return ppl.Modifies.Descriptors | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        """:returns: False; narrowing changes the argument types exactly once."""
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> set[str] | None:
        """Preflight the entire selection before changing any descriptor or read.

        :param sdfg: Graph whose input storage to change.
        :param pipeline_results: Results of previous passes (unused).
        :returns: Names of narrowed arrays, or ``None`` for an empty selection.
        :raises ValueError: If any selected array or use cannot be narrowed safely.
        """
        if type(self.target_type) is not dtypes.typeclass or self.target_type not in (dtypes.float16, dtypes.bfloat16):
            raise ValueError(f"Expected float16 or bfloat16 storage, got {self.target_type}")
        if not self.names:
            return None
        for name in self.names:
            desc = sdfg.arrays.get(name)
            if desc is None:
                raise ValueError(f"Cannot narrow {name!r}: no such array")
            if type(desc) is not data.Array or desc.may_alias:
                raise ValueError(f"Cannot narrow {name!r}: expected a plain, non-aliasing array")
            if type(desc.dtype) is not dtypes.typeclass or desc.dtype not in (dtypes.float32, dtypes.float64):
                raise ValueError(f"Cannot narrow {name!r}: expected float32 or float64, got {desc.dtype}")
            if name in sdfg.constants_prop or (sdfg.parent_sdfg is not None and not desc.transient):
                raise ValueError(f"Cannot narrow {name!r}: constant or nested SDFG argument")

        reads = list(_reads(sdfg, self.names))
        for name in self.names:
            sdfg.arrays[name] = retyped(sdfg.arrays[name], self.target_type)
        for state, edge, inp, out in reads:
            cast = cast_node(state, f"widen_{inp.data}_to_{out.data}")
            state.remove_edge(edge)
            edge.data.other_subset = None
            state.add_node(cast)
            state.add_edge(edge.src, edge.src_conn, cast, cast.INPUT_CONNECTOR_NAME, inp)
            state.add_edge(cast, cast.OUTPUT_CONNECTOR_NAME, edge.dst, None, out)
            _carry_write_ordering(state, edge.dst, cast)
        return set(self.names)
