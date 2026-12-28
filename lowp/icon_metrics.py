# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Stage the two rank-zero ICON4Py EXCLAIM Swiss regional grid v13 metric fields offline."""

import argparse
import hashlib
import sys
import tarfile
import zipfile
from math import prod
from pathlib import Path
from typing import BinaryIO

import numpy as np

SHAPE = (31584, 65)
DTYPE = np.dtype("<f8")
NBYTES = prod(SHAPE) * DTYPE.itemsize
SHA256 = {
    "ddxn_z_full": "266640f5b73c8c0f9a93d04a6389f9b6b26dd00c1f5a1077061611b4c092c9b2",
    "ddxt_z_full": "487f349b34ac87e7b1b1667b6ffcc0ff31fa2a0ab60d0073a92d009acc0c3bd5",
}
MEMBERS = {f"ser_data/icon_pydycore_rank0_{name}.dat": name for name in SHA256}


def _field(stream: BinaryIO, name: str, dtype: np.dtype = DTYPE, order: str = "F") -> np.ndarray:
    """Read exactly one field and verify its original little-endian, column-major byte sequence."""
    data = stream.read(NBYTES + 1)
    if len(data) != NBYTES:
        raise ValueError(f"Expected {NBYTES} bytes for {name}")
    array = np.frombuffer(data, dtype=dtype).reshape(SHAPE, order=order)
    canonical = np.asfortranarray(array, dtype=DTYPE)
    if hashlib.sha256(canonical.ravel(order="F")).hexdigest() != SHA256[name]:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return canonical


def _read_source(source: Path) -> dict[str, np.ndarray]:
    """Read just the pinned files, never extracting archive paths to the filesystem."""
    fields = {}
    if source.is_dir():
        for member, name in MEMBERS.items():
            path = source / member
            if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular file: {member}")
            with path.open("rb") as stream:
                fields[name] = _field(stream, name)
        return fields

    stdin = source == Path("-")
    with tarfile.open(
        name=None if stdin else source, fileobj=sys.stdin.buffer if stdin else None, mode="r|gz", bufsize=65536
    ) as archive:
        for member in archive:
            name = MEMBERS.get(member.name)
            if name is None:
                continue
            if name in fields or not member.isfile() or member.size != NBYTES:
                raise ValueError(f"Invalid or duplicate ICON member: {member.name}")
            with archive.extractfile(member) as stream:
                fields[name] = _field(stream, name)
    missing = SHA256.keys() - fields.keys()
    if missing:
        raise ValueError(f"Missing ICON fields: {', '.join(sorted(missing))}")
    return fields


def stage_verified_npz(source: Path, destination: Path) -> None:
    """Rebuild the Modal input from verified values only, never forwarding the caller's ZIP or NPY headers."""
    if source.suffix != ".npz" or source.is_symlink() or not source.is_file() or source.stat().st_size > 32 * 1024**2:
        raise ValueError("LOWP_METRICS must be a regular ICON .npz file of at most 32 MiB")
    fields = {}
    with zipfile.ZipFile(source) as archive:
        if sorted(archive.namelist()) != sorted(f"{name}.npy" for name in SHA256):
            raise ValueError("Expected exactly the two ICON metric arrays")
        for name in SHA256:
            info = archive.getinfo(f"{name}.npy")
            if info.file_size > NBYTES + 16384:
                raise ValueError(f"Oversized ICON array: {name}")
            # Check the NPY header before allocating: its shape is supplied by the caller.
            with archive.open(info) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError(f"Unsupported NPY version for {name}: {version}")
                if shape != SHAPE or dtype.kind != "f" or dtype.itemsize != DTYPE.itemsize:
                    raise ValueError(f"Expected a float64 array of shape {SHAPE} for {name}")
                fields[name] = _field(stream, name, dtype, "F" if fortran else "C")
    np.savez(destination, **fields)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Root containing ser_data, .tar.gz, or - for stdin")
    parser.add_argument("--output", type=Path, required=True, help="Output metrics.npz")
    args = parser.parse_args()
    fields = _read_source(args.source)
    with args.output.open("wb") as stream:
        np.savez(stream, **{name: fields[name] for name in SHA256})


if __name__ == "__main__":
    main()
