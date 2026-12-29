# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Device staging and the native BLASLt call for block-scaled products."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dace import SDFG, Memlet, SDFGState, dtypes
from dace.codegen.common import sym2cpp
from dace.libraries import hip_dialect
from dace.libraries.blas import blas_helpers, environments
from dace.libraries.blas.block_formats import FORMATS
from dace.libraries.blas.block_scaled_layout import swap_nibbles, tile_scales

if TYPE_CHECKING:
    from dace.libraries.blas.nodes.block_scaled_matmul import BlockScaledMatMul


def device_operands(sdfg: SDFG, first: SDFGState, last: SDFGState) -> dict[str, str]:
    """Copy host matrices to and from the GPU. The host tasklet reads ``_alpha`` by value.

    :param sdfg: Connector graph before adding any internal arrays.
    :param first: First state that consumes device inputs.
    :param last: State that produces the result.
    :return: Array name to use for each connector in the computation.
    """
    names = {name: name for name in sdfg.arrays}
    upload = None
    for name in names:
        desc = sdfg.arrays[name]
        if name == "_alpha" or desc.storage == dtypes.StorageType.GPU_Global:
            continue
        blas_helpers.check_access(dtypes.ScheduleType.Default, desc)
        target = name + "_gpu"
        sdfg.add_transient(target, desc.shape, desc.dtype, storage=dtypes.StorageType.GPU_Global)
        names[name] = target
        memlet = Memlet.from_array(name, desc)
        if name == "_c":
            download = sdfg.add_state_after(last, "download")
            download.add_nedge(download.add_read(target), download.add_write(name), memlet)
        else:
            if upload is None:
                upload = sdfg.add_state_before(first, "upload", is_start_block=True)
            upload.add_nedge(upload.add_read(name), upload.add_write(target), memlet)
    return names


def blaslt_sdfg(node: BlockScaledMatMul, state: SDFGState, sdfg: SDFG, environment: type) -> SDFG:
    """Build the native product after backend-specific routing and validation.

    :param node: A product whose element format the backend supports directly.
    :param state: State containing the node.
    :param sdfg: Parent graph.
    :param environment: BLASLt environment selected by the expansion, independent of the build machine.
    :return: A graph with explicit device copies, packing maps and a host BLASLt tasklet.
    """
    fmt = FORMATS[node.preset]
    hip = environment is environments.hipBLASLt
    tile_plain = not hip and node.scale_layout == "plain"
    repack = fmt.bits == 4 and not node.fp4_low_nibble_first
    nested = blas_helpers.connector_sdfg(node, state, sdfg)
    if tile_plain or repack:
        pack = nested.add_state("pack")
        call = nested.add_state_after(pack, "product")
        names = device_operands(nested, pack, call)
        for operand in ("_a", "_b"):
            if tile_plain:
                scale = operand + "_scale"
                tiled = scale + "_tiled"
                tile_scales(nested, pack, names[scale], tiled)
                names[scale] = tiled
            if repack:
                packed = operand + "_packed"
                swap_nibbles(nested, pack, names[operand], packed)
                names[operand] = packed
    else:
        call = nested.add_state("product")
        names = device_operands(nested, call, call)

    output = nested.arrays["_c"]
    m, n = output.shape
    k = nested.arrays["_a"].shape[1] * fmt.packing
    input_type = {
        "float8_e4m3fn": "CUDA_R_8F_E4M3",
        "float8_e5m2": "CUDA_R_8F_E5M2",
        "float4_e2m1fn": "CUDA_R_4F_E2M1",
    }[fmt.element]
    output_type = "CUDA_R_16BF" if output.dtype == dtypes.bfloat16 else blas_helpers.dtype_to_cudadatatype(output.dtype)
    scale_mode = "VEC16_UE4M3" if fmt.block_size == 16 else "VEC32_UE8M0"
    if hip and fmt.bits == 4:
        # hipBLASLt declares the FP4 extension as an integer, not a hipDataType.
        input_type = f"static_cast<hipDataType>({input_type})"
    # Translate only generated names. User symbols in dimensions and alpha may themselves contain "cublas".
    product = f"""__state->__dace_cublaslt.matmul("{node.preset}", {{m}}, {{n}}, {{k}},
    __a, __a_scale, __b, __b_scale, __c, {input_type}, {output_type},
    CUBLASLT_MATMUL_MATRIX_SCALE_{scale_mode}, __alpha_value, {node.workspace_bytes}, __dace_current_stream);"""
    if hip:
        product = hip_dialect.to_hip(product, hip_dialect.BLASLT)
    alpha = "__alpha" if "_alpha" in node.in_connectors else sym2cpp(node.alpha)
    code = (
        environment.handle_setup_code(node)
        + f"\nconst float __alpha_value = static_cast<float>({alpha});\n"
        + product.format(m=sym2cpp(m), n=sym2cpp(n), k=sym2cpp(k))
    )

    # Even a one-element matrix must reach BLASLt as a device pointer.
    inputs = {}
    for connector in node.in_connectors:
        dtype = nested.arrays[names[connector]].dtype
        inputs["_" + connector] = dtype if connector == "_alpha" else dtypes.pointer(dtype)
    outputs = {"__c": dtypes.pointer(output.dtype)}
    tasklet = call.add_tasklet(node.label, inputs, outputs, code, language=dtypes.Language.CPP)
    for connector in node.in_connectors:
        name = names[connector]
        call.add_edge(call.add_read(name), None, tasklet, "_" + connector, Memlet(name))
    result = names["_c"]
    call.add_edge(tasklet, "__c", call.add_write(result), None, Memlet(result))
    return nested
