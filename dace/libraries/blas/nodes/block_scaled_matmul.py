# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Matrix products with one scale per block of each operand's rows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dace import SDFG, Memlet, SDFGState, data, dtypes, library, properties, subsets, symbolic
from dace.codegen.common import sym2cpp
from dace.config import Config
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python.common import StringLiteral
from dace.libraries.blas import blas_helpers, environments
from dace.libraries.blas.block_formats import FORMATS, code_expr, cpp_table, decode_table, scale_table, widening_table
from dace.libraries.blas.block_scaled_layout import tiled_shape
from dace.libraries.blas.nodes.block_scaled_blaslt import blaslt_sdfg, device_operands
from dace.libraries.blas.nodes.block_scaled_dequant import ExpandBlockScaledMatMulDequant
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.transformation.transformation import ExpandTransformation

if TYPE_CHECKING:
    from dace.frontend.python.newast import ProgramVisitor


def _byte_at(array: data.Array, connector: str, index: str) -> str:
    """Read a storage byte, not the numerical value of a typed FP8 element.

    :param array: Matrix whose rows feed the tasklet.
    :param connector: A row pointer, or a scalar for a one-column matrix.
    :param index: C++ column index in stored elements.
    """
    value = connector if array.shape[1] == 1 else f"{connector}[{index}]"
    if array.dtype == dtypes.uint8:
        return value
    return f"reinterpret_cast<const unsigned char &>({value})"


@library.expansion
class ExpandBlockScaledMatMulPure(ExpandTransformation):
    """One independent, ordered FP32 accumulation per output element."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: BlockScaledMatMul, parent_state: SDFGState, parent_sdfg: SDFG, **kwargs: Any) -> SDFG:
        node.validate(parent_sdfg, parent_state, implementation="pure")
        sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        fmt = FORMATS[node.preset]
        a, b, output = (sdfg.arrays[name] for name in ("_a", "_b", "_c"))
        m, n = output.shape
        blocks = sdfg.arrays["_a_scale"].shape[1]
        alpha, alpha_inputs = blas_helpers.scale_term(node, "alpha", node.alpha)
        if not alpha_inputs:
            alpha = sym2cpp(node.alpha)

        index = f"__k / {fmt.packing}"
        code_a = code_expr(node.preset, _byte_at(a, "__a", index), "__k", node.fp4_low_nibble_first)
        code_b = code_expr(node.preset, _byte_at(b, "__b", index), "__k", node.fp4_low_nibble_first)
        sa = _byte_at(sdfg.arrays["_a_scale"], "__a_scale", "__j")
        sb = _byte_at(sdfg.arrays["_b_scale"], "__b_scale", "__j")

        tables = cpp_table("__decode", decode_table(node.preset))
        if node.preset == "nvfp4":
            tables += "\n" + cpp_table("__scale", scale_table(node.preset))
            scaled = "(__scale[__sa] * __scale[__sb]) * __block"
        else:
            # Add the E8M0 exponents (each biased by 127). Multiplying the scales first can overflow.
            scaled = "(__sa == 255 || __sb == 255) ? NAN : std::ldexp(__block, __sa + __sb - 254)"

        # Map only over output elements: a WCR along K could reorder either FP32 sum.
        code = f"""{tables}
float __sum = 0.0f;
for (int64_t __j = 0; __j < {sym2cpp(blocks)}; ++__j) {{
    float __block = 0.0f;
    for (int __i = 0; __i < {fmt.block_size}; ++__i) {{
        const int64_t __k = __j * {fmt.block_size} + __i;
        __block += __decode[{code_a}] * __decode[{code_b}];
    }}
    const int __sa = {sa}, __sb = {sb};
    __sum += {scaled};
}}
__out = static_cast<{output.dtype.ctype}>(static_cast<float>({alpha}) * __sum);"""
        sdfg.add_state().add_mapped_tasklet(
            "block_dot",
            {"__m": f"0:{m}", "__n": f"0:{n}"},
            {
                "__a": Memlet(f"_a[__m, 0:{a.shape[1]}]"),
                "__a_scale": Memlet(f"_a_scale[__m, 0:{blocks}]"),
                "__b": Memlet(f"_b[__n, 0:{b.shape[1]}]"),
                "__b_scale": Memlet(f"_b_scale[__n, 0:{blocks}]"),
                **alpha_inputs,
            },
            code,
            {"__out": Memlet("_c[__m, __n]")},
            language=dtypes.Language.CPP,
            external_edges=True,
        )
        return sdfg


def widen_sdfg(node: BlockScaledMatMul, state: SDFGState, sdfg: SDFG, implementation: str | None = None) -> SDFG:
    """Widen both MXFP4 or MXFP6 operands to E4M3 codes without changing their block scales.

    :param node: Block-scaled product to replace.
    :param state: State containing the node.
    :param sdfg: Parent graph.
    :param implementation: Explicit inner backend for vendor routing. Standalone widening uses the BLAS default.
    :return: A graph with two widening maps followed by a block-scaled FP8 product.
    """
    node.validate(sdfg, state, implementation=implementation or "widen")
    fmt = FORMATS[node.preset]
    if fmt.bits == 8 or fmt.scale != FORMATS["mxfp8_e4m3"].scale:
        raise ValueError(f"{node.label}: widen requires MXFP4 or MXFP6, got {node.preset}")

    nested = blas_helpers.connector_sdfg(node, state, sdfg)
    convert = nested.add_state("widen")
    product = nested.add_state_after(convert, "product")
    backend = node.implementations.get(implementation)
    gpu = (
        backend in (ExpandBlockScaledMatMulCuBLASLt, ExpandBlockScaledMatMulHipBLASLt)
        or node.schedule == dtypes.ScheduleType.GPU_Device
        or any(nested.arrays[c].storage == dtypes.StorageType.GPU_Global for c in node.matrix_connectors)
    )
    names = device_operands(nested, convert, product) if gpu else {name: name for name in nested.arrays}
    schedule = dtypes.ScheduleType.GPU_Device if gpu else dtypes.ScheduleType.Default
    table = cpp_table("__widen", widening_table(node.preset))
    code = code_expr(node.preset, "__byte", "__k", node.fp4_low_nibble_first)
    for name in ("_a", "_b"):
        source = nested.arrays[names[name]]
        rows, width = source.shape
        k = width * fmt.packing
        nested.add_transient(name + "_wide", [rows, k], dtypes.uint8, storage=source.storage)
        convert.add_mapped_tasklet(
            "widen" + name,
            {"__r": f"0:{rows}", "__k": f"0:{k}"},
            {"__byte": Memlet(f"{names[name]}[__r, __k // {fmt.packing}]")},
            f"{table}\n__out = __widen[{code}];",
            {"__out": Memlet(f"{name}_wide[__r, __k]")},
            schedule=schedule,
            language=dtypes.Language.CPP,
            external_edges=True,
        )
        names[name] = name + "_wide"

    inner = BlockScaledMatMul(
        "widened_product",
        "mxfp8_e4m3",
        alpha=node.alpha,
        scale_layout=node.scale_layout,
        workspace_bytes=node.workspace_bytes,
        schedule=schedule,
        location=node.location,
    )
    if implementation is None:
        # A library-wide widening request must terminate at the FP8 product.
        default = node.default_implementation or library.get_library("blas").default_implementation
        if (default or Config.get("library", "blas", "default_implementation")) == "widen":
            implementation = "pure"
    inner.implementation = implementation
    product.add_node(inner)
    if "_alpha" in node.in_connectors:
        inner.add_in_connector("_alpha")
    for connector in inner.in_connectors:
        name = names[connector]
        product.add_edge(product.add_read(name), None, inner, connector, Memlet(name))
    product.add_edge(inner, "_c", product.add_write(names["_c"]), None, Memlet(names["_c"]))
    return nested


@library.expansion
class ExpandBlockScaledMatMulWiden(ExpandTransformation):
    """Expose exact E4M3 widening as a graph rewrite."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: BlockScaledMatMul, parent_state: SDFGState, parent_sdfg: SDFG, **kwargs: Any) -> SDFG:
        """Expand ``node`` with the standalone widening route."""
        return widen_sdfg(node, parent_state, parent_sdfg)


@library.expansion
class ExpandBlockScaledMatMulCuBLASLt(ExpandTransformation):
    """Block-scaled FP8 and FP4 products with cuBLASLt."""

    environments = [environments.cuBLASLt]

    @staticmethod
    def expansion(node: BlockScaledMatMul, parent_state: SDFGState, parent_sdfg: SDFG, **kwargs: Any) -> SDFG:
        """Widen MXFP6 and non-native MXFP4 to E4M3 without changing their block scales."""
        if FORMATS[node.preset].bits == 6 or (node.preset == "mxfp4" and not node.native_mxfp4):
            return widen_sdfg(node, parent_state, parent_sdfg, "cuBLASLt")
        node.validate(parent_sdfg, parent_state, implementation="cuBLASLt")
        return blaslt_sdfg(node, parent_state, parent_sdfg, environments.cuBLASLt)


@library.expansion
class ExpandBlockScaledMatMulHipBLASLt(ExpandTransformation):
    """Use contiguous E8M0 scales for both plain and native hipBLASLt layouts."""

    environments = [environments.hipBLASLt]

    @staticmethod
    def expansion(node: BlockScaledMatMul, parent_state: SDFGState, parent_sdfg: SDFG, **kwargs: Any) -> SDFG:
        """Widen MXFP6 to E4M3 on the GPU. MXFP4 and MXFP8 run natively."""
        if FORMATS[node.preset].bits == 6:
            return widen_sdfg(node, parent_state, parent_sdfg, "hipBLASLt")
        node.validate(parent_sdfg, parent_state, implementation="hipBLASLt")
        return blaslt_sdfg(node, parent_state, parent_sdfg, environments.hipBLASLt)


def _storage_name(state: SDFGState, access: nodes.AccessNode) -> str:
    """Resolve static views to their backing array; dynamic aliases cannot prove disjointness."""
    base = sdutil.get_last_view_node(state, access)
    if base is None or isinstance(base.desc(state.parent), data.Reference) or base.desc(state.parent).may_alias:
        raise ValueError(f"Cannot rule out output overlap for {access.data}")
    return base.data


@library.node
class BlockScaledMatMul(nodes.LibraryNode):
    """Compute ``_c = alpha * A @ B.T`` from block-scaled rows of A and B.

    Each scale describes one consecutive block along K. Both matrices store K innermost;
    packed FP4 rows use K/2 bytes. The two tensor factors of NVFP4 are combined in ``alpha``.
    """

    implementations = {
        "pure": ExpandBlockScaledMatMulPure,
        "widen": ExpandBlockScaledMatMulWiden,
        "dequant": ExpandBlockScaledMatMulDequant,
        "cuBLASLt": ExpandBlockScaledMatMulCuBLASLt,
        "cuBLAS": ExpandBlockScaledMatMulCuBLASLt,
        "hipBLASLt": ExpandBlockScaledMatMulHipBLASLt,
        "hipBLAS": ExpandBlockScaledMatMulHipBLASLt,
        "rocBLAS": ExpandBlockScaledMatMulHipBLASLt,
    }
    default_implementation = None
    bridges_storage = True
    matrix_connectors = ("_a", "_a_scale", "_b", "_b_scale", "_c")

    preset = properties.Property(dtype=str, choices=tuple(FORMATS), default="mxfp8_e4m3")
    alpha = properties.SymbolicProperty(allow_none=False, default=1)
    fp4_low_nibble_first = properties.Property(
        dtype=bool, default=True, desc="Store even FP4 indices in the low nibble."
    )
    scale_layout = properties.Property(dtype=str, choices=("plain", "native"), default="plain")
    native_mxfp4 = properties.Property(
        dtype=bool, default=False, desc="Require native MXFP4 instead of widening to E4M3."
    )
    workspace_bytes = properties.Property(
        dtype=int, default=32 * 1024 * 1024, desc="Maximum backend workspace in bytes."
    )

    def __init__(
        self,
        name: str,
        preset: str,
        alpha: symbolic.SymbolicType | float = 1,
        fp4_low_nibble_first: bool = True,
        scale_layout: str = "plain",
        workspace_bytes: int = 32 * 1024 * 1024,
        native_mxfp4: bool = False,
        **kwargs: Any,
    ) -> None:
        """Create a block-scaled product with no accumulator input.

        :param name: Node label.
        :param preset: Shared format of both operands, from :data:`FORMATS`.
        :param alpha: Real scalar applied to the FP32 product before output conversion.
        :param fp4_low_nibble_first: Whether even FP4 elements use the low nibble.
        :param scale_layout: Plain scale matrices or backend-native storage.
        :param workspace_bytes: Upper bound on backend workspace.
        :param native_mxfp4: Require native MXFP4 (CUDA compute capability 10.7, always native on HIP).
        """
        super().__init__(name, inputs=["_a", "_a_scale", "_b", "_b_scale"], outputs=["_c"], **kwargs)
        self.preset = preset
        self.alpha = blas_helpers.real_scale(alpha)
        self.fp4_low_nibble_first = fp4_low_nibble_first
        self.scale_layout = scale_layout
        self.workspace_bytes = workspace_bytes
        self.native_mxfp4 = native_mxfp4

    def validate(self, sdfg: SDFG, state: SDFGState, *, implementation: str | None = None) -> None:
        """Check storage, shapes and disjointness on the actual connector subsets.

        :param implementation: The selected expansion, which can differ from the node's stored choice.
        :raises ValueError: If dense row-major layout, compatible extents or a disjoint output cannot be established.
        """
        if self.workspace_bytes < 0:
            raise ValueError(f"{self.label}: workspace_bytes must be nonnegative")
        if implementation is None:
            implementation = (
                self.implementation
                or self.default_implementation
                or library.get_library("blas").default_implementation
                or Config.get("library", "blas", "default_implementation")
            )
        expansion = self.implementations.get(implementation)
        cuda = expansion is ExpandBlockScaledMatMulCuBLASLt
        hip = expansion is ExpandBlockScaledMatMulHipBLASLt
        blaslt = cuda or hip
        native_scales = self.scale_layout == "native"
        if hip and self.preset == "nvfp4":
            raise ValueError(f"{self.label}: hipBLASLt does not support nvfp4; use explicit dequantization (dequant)")
        if native_scales and not blaslt:
            raise ValueError(f"{self.label}: native scale layout requires cuBLASLt or hipBLASLt; use plain scales")
        if self.native_mxfp4 and (self.preset != "mxfp4" or not blaslt):
            raise ValueError(f"{self.label}: native_mxfp4 requires the mxfp4 preset and cuBLASLt or hipBLASLt")

        write = sdutil.out_edge_with_name(self, state, "_c")
        output = _storage_name(state, state.memlet_path(write)[-1].dst)
        for edge in state.in_edges(self):
            if _storage_name(state, state.memlet_path(edge)[0].src) != output:
                continue
            if (
                edge.data.data != write.data.data
                or subsets.intersects(edge.data.subset, write.data.subset) is not False
            ):
                raise ValueError(f"{self.label}: _c overlaps or may overlap {edge.dst_conn} on {output}")
        if "_alpha" in self.in_connectors:
            alpha = sdutil.in_edge_with_name(self, state, "_alpha").data
            desc = sdfg.arrays[alpha.data]
            if blaslt and not dtypes.can_access(dtypes.ScheduleType.Default, desc.storage):
                raise ValueError(f"{self.label}: {implementation} requires a host-accessible _alpha scalar")
            dtype = desc.dtype
            real = dtype in dtypes.FLOAT_TYPES or dtype in dtypes.INTEGER_TYPES
            if alpha.subset.num_elements() != 1 or not real:
                raise ValueError(f"{self.label}: _alpha must be a real scalar")

        matrices = [blas_helpers.operand(self, state, sdfg, c) for c in self.matrix_connectors]
        for connector, matrix in zip(self.matrix_connectors, matrices):
            if len(matrix.shape) != 2:
                raise ValueError(f"{self.label}: {connector} must be a matrix")
            layout = blas_helpers.matrix_layout(matrix)
            if layout is None or not layout.row_major or layout.leading[0] != matrix.shape[1]:
                raise ValueError(f"{self.label}: {connector} must be contiguous row-major with no row padding")

        a, sa, b, sb, c = matrices
        fmt = FORMATS[self.preset]
        elements = (dtypes.uint8, getattr(dtypes, fmt.element)) if fmt.bits == 8 else (dtypes.uint8,)
        scales = (dtypes.uint8, dtypes.float8_e4m3fn) if self.preset == "nvfp4" else (dtypes.uint8,)
        if a.desc.dtype not in elements or b.desc.dtype not in elements:
            raise ValueError(f"{self.label}: {self.preset} requires _a and _b element containers of type {elements}")
        if sa.desc.dtype not in scales or sb.desc.dtype not in scales:
            raise ValueError(f"{self.label}: {self.preset} requires scale containers of type {scales}")
        if c.desc.dtype not in (dtypes.float32, dtypes.bfloat16, dtypes.float16):
            raise ValueError(f"{self.label}: output _c must be float32, bfloat16 or float16")

        m, width = a.shape
        n = b.shape[0]
        k = width * fmt.packing
        if hip:
            # Check known extents independently. The HIP wrapper checks symbolic extents at runtime.
            for dim, extent, multiple in (("M", m, 16), ("N", n, 16), ("K", k, 128)):
                value = symbolic.resolve_symbol_to_constant(extent, sdfg)
                if value is not None and (value <= 0 or value % multiple != 0):
                    raise ValueError(
                        f"{self.label}: hipBLASLt {dim} ({value}) must be a positive multiple of {multiple}"
                    )
            # FP6 already uses one byte per element, so widening does not change the byte count.
            for name, matrix in zip(self.matrix_connectors, matrices):
                rows, cols = (symbolic.resolve_symbol_to_constant(x, sdfg) for x in matrix.shape)
                if rows is None or cols is None:
                    continue
                if int(rows) * int(cols) * matrix.desc.dtype.bytes >= 2**32:
                    raise ValueError(f"{self.label}: hipBLASLt requires {name} to be smaller than 4 GiB")
        elif k % fmt.block_size != 0:
            raise ValueError(f"{self.label}: K ({k}) must be a multiple of the block size {fmt.block_size}")
        blocks = k // fmt.block_size
        tiled = cuda and native_scales
        for name, matrix, shape in (
            ("_b", b, (n, width)),
            ("_a_scale", sa, tiled_shape(m, blocks) if tiled else (m, blocks)),
            ("_b_scale", sb, tiled_shape(n, blocks) if tiled else (n, blocks)),
            ("_c", c, (m, n)),
        ):
            if any(not symbolic.equal(x, y) for x, y in zip(matrix.shape, shape)):
                suffix = ""
                if native_scales and name.endswith("_scale"):
                    suffix = " for tiled cuBLASLt native scales" if cuda else " for plain hipBLASLt native scales"
                raise ValueError(f"{self.label}: {name} has shape {matrix.shape}, expected {shape}{suffix}")


@oprepo.replaces("dace.libraries.blas.block_scaled_matmul")
@oprepo.replaces(__name__ + ".block_scaled_matmul")
def block_scaled_matmul(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    a: str,
    a_scale: str,
    b: str,
    b_scale: str,
    c: str,
    preset: str | StringLiteral,
    alpha: str | symbolic.SymbolicType | float = 1,
    fp4_low_nibble_first: bool = True,
    scale_layout: str | StringLiteral = "plain",
    native_mxfp4: bool = False,
) -> list[str]:
    """Lower ``block_scaled_matmul(a, a_scale, b, b_scale, c, preset, alpha)`` inside a :func:`dace.program`.

    :param c: Output matrix, written in place.
    :param preset: Compile-time format shared by both inputs.
    :param alpha: A literal, symbolic factor or scalar data container.
    :param fp4_low_nibble_first: Whether even FP4 elements use the low nibble.
    :param scale_layout: Plain or backend-native scales.
    :param native_mxfp4: Require native MXFP4 instead of widening on CUDA.
    """
    node = BlockScaledMatMul(
        "block_scaled_matmul",
        str(preset),
        fp4_low_nibble_first=fp4_low_nibble_first,
        scale_layout=str(scale_layout),
        native_mxfp4=native_mxfp4,
    )
    state.add_node(node)
    node.alpha = blas_helpers.connect_scale(sdfg, state, node, "alpha", alpha)
    for name, connector in ((a, "_a"), (a_scale, "_a_scale"), (b, "_b"), (b_scale, "_b_scale")):
        state.add_edge(state.add_read(name), None, node, connector, Memlet(name))
    state.add_edge(node, "_c", state.add_write(c), None, Memlet(c))
    return []
