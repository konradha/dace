# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Narrow selected array inputs without changing the precision of their consumers."""

from collections.abc import Iterable, Iterator
from typing import Any

from dace import data, dtypes, nodes, properties, subsets
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes import cast_nested_sdfg_arguments, insert_explicit_copies


def _scalar_copy(state: SDFGState, name: str, edge: MultiConnectorEdge[Memlet]) -> tuple[Memlet, Memlet]:
    """Check that the leaf copies one element of ``name`` into a scalar and return the cast's two memlets."""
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

    memlet = edge.data
    if memlet.data not in (name, dst.data) or memlet.dynamic or memlet.volume != 1:
        raise ValueError(f"Cannot narrow {name!r}: expected a static single-element read, got {memlet}")

    # get_src_subset/get_dst_subset can initialize the memlet. Resolve its direction by name instead
    # so a later rejection leaves it untouched, and keep its access policy on the named side.
    other_name = dst.data if memlet.data == name else name
    other_subset = memlet.other_subset or subsets.Range.from_array(arrays[other_name])
    for subset in (memlet.subset, other_subset):
        if not isinstance(subset, subsets.Range) or subset.num_elements_exact() != 1:
            raise ValueError(f"Cannot narrow {name!r}: expected a single-element subset, got {memlet}")
    other = Memlet(data=other_name, subset=other_subset, debuginfo=memlet.debuginfo, allow_oob=memlet.allow_oob)
    return (memlet, other) if memlet.data == name else (other, memlet)


def _read_edges(state: SDFGState, names: frozenset[str]) -> Iterator[tuple[str, MultiConnectorEdge[Memlet]]]:
    """Yield the source array and leaf edge of every direct or map-scoped read in ``state``."""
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
            # A map connector can feed several consumers. Check every branch, not just one path.
            for branch in state.memlet_tree(root).traverse_children(include_self=True):
                edge = branch.edge
                visited.add(edge)
                if edge.data.wcr is not None:
                    raise ValueError(f"Cannot narrow {name!r}: reduction on its read path")
                if not branch.children:
                    yield name, edge
                elif not isinstance(edge.dst, nodes.MapEntry) or edge.data.data != name:
                    raise ValueError(f"Cannot narrow {name!r}: unsupported scope boundary at {edge.dst}")

    # A code-to-code memlet can name storage without an AccessNode at either endpoint.
    for edge in state.edges():
        if edge.data.data in names and edge not in visited:
            raise ValueError(f"Cannot narrow {edge.data.data!r}: unsupported data movement in {state.label!r}")


@properties.make_properties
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
        return ppl.Modifies.Descriptors | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> set[str] | None:
        """Narrow the selected arrays and widen each read at its original scalar copy.

        :param sdfg: Graph whose input storage to change.
        :param pipeline_results: Results of previous passes (unused).
        :returns: Names of narrowed arrays, or ``None`` for an empty selection.
        :raises ValueError: If any selected array or use cannot be narrowed safely.
        """
        if type(self.target_type) is not dtypes.typeclass or self.target_type not in (dtypes.float16, dtypes.bfloat16):
            raise ValueError(f"Expected float16 or bfloat16 storage, got {self.target_type}")
        if not self.names:
            return None

        reads = self._preflight(sdfg)
        for name in self.names:
            sdfg.arrays[name] = cast_nested_sdfg_arguments.retyped(sdfg.arrays[name], self.target_type)

        for state, edge, in_memlet, out_memlet in reads:
            label = f"widen_{in_memlet.data}_to_{out_memlet.data}"
            cast = cast_nested_sdfg_arguments.cast_node(state, label)
            state.remove_edge(edge)
            # The other subset now belongs to the memlet on the opposite side of the cast.
            edge.data.other_subset = None
            state.add_node(cast)
            state.add_edge(edge.src, edge.src_conn, cast, cast.INPUT_CONNECTOR_NAME, in_memlet)
            state.add_edge(cast, cast.OUTPUT_CONNECTOR_NAME, edge.dst, None, out_memlet)
            insert_explicit_copies._carry_write_ordering(state, edge.dst, cast)
        return set(self.names)

    def _preflight(self, sdfg: SDFG) -> list[tuple[SDFGState, MultiConnectorEdge[Memlet], Memlet, Memlet]]:
        """Plan all casts against the original descriptors before changing any part of the SDFG."""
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

        # Control-flow expressions have no dataflow edge on which to insert a cast.
        for region in sdfg.all_control_flow_regions():
            for code in region.get_meta_codeblocks():
                if code is None:
                    continue
                for name in self.names & code.get_free_symbols():
                    raise ValueError(f"Cannot narrow {name!r}: used in control-flow metadata of {region.label!r}")
            for edge in region.edges():
                for name in self.names & edge.data.used_symbols(union_lhs_symbols=True):
                    raise ValueError(f"Cannot narrow {name!r}: used on an interstate edge")

        reads = []
        for state in sdfg.states():
            for name, edge in _read_edges(state, self.names):
                in_memlet, out_memlet = _scalar_copy(state, name, edge)
                reads.append((state, edge, in_memlet, out_memlet))
        return reads
