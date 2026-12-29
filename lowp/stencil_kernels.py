# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""One point per map iteration, with the same layout and launch geometry at every precision."""

import dace
from dace.transformation.passes import narrow_read_only_storage

TRIAD = "triad"
SEVEN = "seven_point"
ICON = "compute_contravariant_correction"
SIDE = 128
COEFFICIENTS = ("center", "west", "east", "south", "north", "below", "above")
METRICS = {TRIAD: (), SEVEN: COEFFICIENTS, ICON: ("ddxn_z_full", "ddxt_z_full")}
FIELDS = {TRIAD: ("x", "y"), SEVEN: ("u",), ICON: ("vn", "vt")}


def _expression(kernel: str, mixed: bool) -> tuple[dict[str, str], str]:
    """Describe the non-metric scalar reads and point arithmetic.

    :param kernel: Triad, seven-point stencil or ICON correction.
    :param mixed: Use ICON's working/variable precision split.
    :returns: Input connectors mapped to memlets, and a scalar C++ tasklet body.
    """
    if kernel == TRIAD:
        return {"_x": "x[i,j,k]", "_y": "y[i,j,k]"}, "result = _x + 3.0f * _y;"
    if kernel == SEVEN:
        # Only the state has a one-cell halo. Each output has its own seven coefficients.
        neighbors = (
            "i+1,j+1,k+1",
            "i+1,j+1,k",
            "i+1,j+1,k+2",
            "i+1,j,k+1",
            "i+1,j+2,k+1",
            "i,j+1,k+1",
            "i+2,j+1,k+1",
        )
        reads = {f"u_{name}": f"u[{index}]" for name, index in zip(COEFFICIENTS, neighbors, strict=True)}
        products = " + ".join(f"_{name} * u_{name}" for name in COEFFICIENTS)
        return reads, f"result = {products};"
    reads = {"_vn": "vn[i,j,k]", "_vt": "vt[i,j,k]"}
    if mixed:
        # icon4py widens the tangential product, not its factors.
        return reads, (
            "const float tangential = _vt * _ddxt_z_full;\n"
            "result = static_cast<float>(_vn * static_cast<double>(_ddxn_z_full) + static_cast<double>(tangential));"
        )
    return reads, "result = _vn * _ddxn_z_full + _vt * _ddxt_z_full;"


def build(kernel: str, size: int, precision: str, narrow: dace.typeclass | None, device: str) -> dace.SDFG:
    """Build the unoptimized typed reads, change storage, then place the whole map on the target.

    :param kernel: Name from ``METRICS``.
    :param size: Number of contiguous 128 by 128 output planes.
    :param precision: ``fp64``, ``fp32`` or ICON ``mixed``.
    :param narrow: Optional storage type for just the coefficients or static metrics.
    :param device: ``cpu``, ``cuda`` or ``hip``.
    :returns: Validated SDFG accepting resident input and output buffers.
    """
    suffix = "" if narrow is None else "_" + narrow.to_string()
    sdfg = dace.SDFG(f"lp_{kernel}_{precision}{suffix}_{device}_{size}")
    shape = (size, SIDE, SIDE)
    dtype = dace.float64 if precision == "fp64" else dace.float32
    inputs = (*FIELDS[kernel], *METRICS[kernel])
    for name in (*inputs, "out"):
        dimensions = tuple(n + 2 for n in shape) if name == "u" else shape
        field_type = dace.float64 if precision == "mixed" and name == "vn" else dtype
        sdfg.add_array(name, dimensions, field_type)

    state = sdfg.add_state()
    entry, exit_ = state.add_map("points", {"i": f"0:{size}", "j": f"0:{SIDE}", "k": f"0:{SIDE}"})
    expressions, body = _expression(kernel, precision == "mixed")
    reads = {key: dace.Memlet(expr) for key, expr in expressions.items()}
    connectors = {key: sdfg.arrays[read.data].dtype for key, read in reads.items()}
    connectors.update({f"_{name}": dtype for name in METRICS[kernel]})
    point = state.add_tasklet("evaluate", connectors, {"result": dtype}, body, language=dace.Language.CPP)
    for name in inputs:
        entry.add_in_connector(f"IN_{name}")
        entry.add_out_connector(f"OUT_{name}")
        state.add_edge(state.add_read(name), None, entry, f"IN_{name}", sdfg.make_array_memlet(name))
    for connector, read in reads.items():
        state.add_edge(entry, f"OUT_{read.data}", point, connector, read)
    for name in METRICS[kernel]:
        # Keep the array -> typed scalar copy visible to NarrowReadOnlyStorage inside the map.
        local = f"local_{name}"
        sdfg.add_scalar(local, dtype, transient=True)
        scalar = state.add_access(local)
        state.add_edge(entry, f"OUT_{name}", scalar, None, dace.Memlet(f"{name}[i,j,k]"))
        state.add_edge(scalar, None, point, f"_{name}", dace.Memlet(f"{local}[0]"))
    state.add_memlet_path(point, exit_, state.add_write("out"), src_conn="result", memlet=dace.Memlet("out[i,j,k]"))

    if narrow is not None:
        narrow_read_only_storage.NarrowReadOnlyStorage(METRICS[kernel], target_type=narrow).apply_pass(sdfg, {})
    if device != "cpu":
        for desc in sdfg.arrays.values():
            if not desc.transient:
                desc.storage = dace.StorageType.GPU_Global
        entry.map.gpu_block_size = [SIDE, 1, 1]
        # Grid x is exactly one block; padding x for chiplet distribution would leave most blocks idle.
        entry.map.allow_chiplet_threadblock_distribution = False
        sdfg.apply_gpu_transformations(simplify=False)
        if entry.map.schedule != dace.ScheduleType.GPU_Device or any(
            desc.transient and desc.total_size != 1 for desc in sdfg.arrays.values()
        ):
            raise RuntimeError("Expected one resident GPU map with only scalar temporaries")
    sdfg.validate()
    return sdfg
