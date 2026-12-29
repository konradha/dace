# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Decode block-scaled operands for ordinary FP32 GEMM on the CPU or GPU."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dace import SDFG, Memlet, SDFGState, dtypes, library, properties
from dace.codegen import common
from dace.config import Config
from dace.libraries.blas import blas_helpers
from dace.libraries.blas.block_formats import FORMATS, code_expr, cpp_table, decode_table, scale_table
from dace.libraries.blas.nodes.gemm import Gemm
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.replace import replace_datadesc_names
from dace.sdfg.scope import is_devicelevel_gpu
from dace.transformation.transformation import ExpandTransformation
from dace.utils import find_new_name

if TYPE_CHECKING:
    from dace.libraries.blas.nodes.block_scaled_matmul import BlockScaledMatMul


def _device_matrices(sdfg: SDFG, decode: SDFGState, names: dict[str, str]) -> None:
    """Point ``names`` at device buffers and upload the inputs that reside on the host."""
    upload = None
    for connector in names:
        desc = sdfg.arrays[connector]
        if desc.storage in (dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned):
            continue
        blas_helpers.check_access(dtypes.ScheduleType.Default, desc)
        name, _ = sdfg.add_transient(connector + "_gpu", desc.shape, desc.dtype, storage=dtypes.StorageType.GPU_Global)
        names[connector] = name
        if connector == "_c":
            continue  # GEMM overwrites C.
        if upload is None:
            upload = sdfg.add_state_before(decode, "upload")
        upload.add_nedge(upload.add_read(connector), upload.add_write(name), Memlet(connector))


def _decode_operands(
    node: BlockScaledMatMul,
    state: SDFGState,
    names: dict[str, str],
    schedule: dtypes.ScheduleType,
    storage: dtypes.StorageType,
) -> None:
    """Unpack and scale each operand in a separate map over its logical elements."""
    sdfg = state.sdfg
    fmt = FORMATS[node.preset]
    elements = f"__dace_{node.preset}_elements"
    scales = f"__dace_{node.preset}_scales"
    gpu = schedule == dtypes.ScheduleType.GPU_Device
    qualifier = "__device__" if gpu else "static"
    tables = (
        f"{qualifier} {cpp_table(elements, decode_table(node.preset))}\n"
        f"{qualifier} {cpp_table(scales, scale_table(node.preset))}"
    )

    # Read the stored bits, not the numerical value of a typed FP8 input.
    byte = "reinterpret_cast<const unsigned char &>(__packed)"
    code = code_expr(node.preset, byte, "__k", node.fp4_low_nibble_first)
    scale = "reinterpret_cast<const unsigned char &>(__scale)"
    body = f"__out = {elements}[{code}] * {scales}[{scale}];"
    if gpu:
        # Keep one copy per preset, not a dynamically indexed local array per GPU thread.
        guard = f"DACE_DEQUANT_{node.preset.upper()}_TABLES"
        tables = f"#ifndef {guard}\n#define {guard}\n{tables}\n#endif"
    else:
        body = f"{tables}\n{body}"

    for operand in ("_a", "_b"):
        rows, width = sdfg.arrays[operand].shape
        k = width * fmt.packing
        decoded, _ = sdfg.add_transient(operand + "_decoded", [rows, k], dtypes.float32, storage=storage)
        tasklet, _, _ = state.add_mapped_tasklet(
            "dequantize" + operand,
            {"__r": f"0:{rows}", "__k": f"0:{k}"},
            {
                "__packed": Memlet(f"{names[operand]}[__r, __k // {fmt.packing}]"),
                "__scale": Memlet(f"{names[operand + '_scale']}[__r, __k // {fmt.block_size}]"),
            },
            body,
            {"__out": Memlet(f"{decoded}[__r, __k]")},
            schedule=schedule,
            language=dtypes.Language.CPP,
            external_edges=True,
        )
        if gpu:
            tasklet.code_global = properties.CodeBlock(tables, dtypes.Language.CPP)


def _gemm(node: BlockScaledMatMul, gpu: bool) -> Gemm:
    """Multiply the decoded rows as ``A @ B.T`` with the CPU default or full-precision GPU BLAS."""
    gemm = Gemm("decoded_product", location=node.location, transB=True)
    if gpu:
        backend = common.get_gpu_backend()
        gemm.schedule = dtypes.ScheduleType.GPU_Device
        gemm.implementation = {"cuda": "cuBLAS", "hip": "hipBLAS"}[backend]
        # Even a 1 x 1 result is a device pointer, not a scalar output of the host call.
        gemm.out_connectors["_c"] = dtypes.pointer(dtypes.float32)
        if backend == "cuda":
            # Do not let the device reduce FP32 inputs to TF32. hipBLAS uses ordinary SGEMM.
            gemm.compute_type = "CUBLAS_COMPUTE_32F_PEDANTIC"
            gemm.algorithm = "CUBLAS_GEMM_DEFAULT"
    else:
        default = gemm.default_implementation or library.get_library("blas").default_implementation
        if (default or Config.get("library", "blas", "default_implementation")) == "dequant":
            # A library-wide dequant request must terminate at an ordinary GEMM.
            gemm.implementation = "pure"
    return gemm


@library.expansion
class ExpandBlockScaledMatMulDequant(ExpandTransformation):
    """Decode both operands to FP32, multiply with GEMM, then scale and convert the result if needed."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: BlockScaledMatMul, parent_state: SDFGState, parent_sdfg: SDFG, **kwargs: Any) -> SDFG:
        """Expand ``node`` over its actual matrix subsets, keeping the GEMM outside device kernels."""
        node.validate(parent_sdfg, parent_state)
        if node.scale_layout != "plain":
            raise ValueError(f"{node.label}: dequant requires plain scales, not native scale layout")
        if is_devicelevel_gpu(parent_sdfg, parent_state, node):
            raise ValueError(f"{node.label}: dequant cannot call GPU BLAS from inside a GPU kernel")
        if "_alpha" in node.in_connectors:
            alpha_desc = sdutil.in_desc_with_name(node, parent_state, parent_sdfg, "_alpha")
            if not dtypes.can_access(dtypes.ScheduleType.Default, alpha_desc.storage):
                raise ValueError(f"{node.label}: dequant requires a host scalar for _alpha")

        sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        names = {name: name for name in node.matrix_connectors}
        gpu = node.schedule in dtypes.GPU_SCHEDULES or any(
            sdfg.arrays[name].storage == dtypes.StorageType.GPU_Global for name in names
        )
        schedule = dtypes.ScheduleType.GPU_Device if gpu else dtypes.ScheduleType.Default
        storage = dtypes.StorageType.GPU_Global if gpu else dtypes.StorageType.CPU_Heap
        decode = sdfg.add_state("dequantize")
        if gpu:
            _device_matrices(sdfg, decode, names)
        _decode_operands(node, decode, names, schedule, storage)

        # Only a narrower output needs an extra FP32 buffer. Scale an FP32 result in place.
        output = names["_c"]
        desc = sdfg.arrays[output]
        result = output
        if desc.dtype != dtypes.float32:
            result, _ = sdfg.add_transient("_product", desc.shape, dtypes.float32, storage=storage)
        product = sdfg.add_state_after(decode, "product")
        gemm = _gemm(node, gpu)
        product.add_node(gemm)
        for operand in ("_a", "_b"):
            decoded = operand + "_decoded"
            product.add_edge(product.add_read(decoded), None, gemm, operand, Memlet(decoded))
        product.add_edge(gemm, "_c", product.add_write(result), None, Memlet(result))

        last = product
        if output != result or not blas_helpers.is_literal_scale(node, "alpha", node.alpha, 1):
            alpha, inputs = blas_helpers.scale_term(node, "alpha", node.alpha)
            if not inputs:
                alpha = common.sym2cpp(node.alpha)
            inputs["__value"] = Memlet(f"{result}[__m, __n]")
            m, n = desc.shape
            last = sdfg.add_state_after(product, "epilogue")
            last.add_mapped_tasklet(
                "scale_and_cast",
                {"__m": f"0:{m}", "__n": f"0:{n}"},
                inputs,
                f"__out = static_cast<{desc.dtype.ctype}>(static_cast<float>({alpha}) * __value);",
                {"__out": Memlet(f"{output}[__m, __n]")},
                schedule=schedule,
                language=dtypes.Language.CPP,
                external_edges=True,
            )
        if output != "_c":
            download = sdfg.add_state_after(last, "download")
            download.add_nedge(download.add_read(output), download.add_write("_c"), Memlet(output))
        return sdfg

    @staticmethod
    def postprocessing(sdfg: SDFG, state: SDFGState, expansion: nodes.NestedSDFG) -> None:
        """Avoid shadowing the vendor GEMM tasklet's connectors in the nested SDFG."""
        from dace.sdfg.dealias import names_in_subtree  # Avoid the BLAS import during SDFG initialization.

        # The block node needs these names until expansion transfers its edges to the nested SDFG.
        nested = expansion.sdfg
        conflicts = [name for name in ("_a", "_b", "_c") if name in nested.arrays]
        if not conflicts:
            return
        taken = names_in_subtree(nested)
        taken.update(sdfg.arrays)
        renames = {name: find_new_name(name + "_matrix", taken) for name in conflicts}
        replace_datadesc_names(nested, renames)
        expansion.in_connectors = {renames.get(c, c): t for c, t in expansion.in_connectors.items()}
        expansion.out_connectors = {renames.get(c, c): t for c, t in expansion.out_connectors.items()}
        for edge in state.in_edges(expansion):
            edge.dst_conn = renames.get(edge.dst_conn, edge.dst_conn)
        for edge in state.out_edges(expansion):
            edge.src_conn = renames.get(edge.src_conn, edge.src_conn)
