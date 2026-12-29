# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Run one command on a Modal B200, e.g. python lowp/modal_run.py -- python -m pytest -v -m gpu tests/library."""

import argparse
import importlib.metadata
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import modal


def _pack_sources(destination: Path) -> None:
    """Pack only checkout sources and build inputs into the tar file mounted for this run."""
    root = Path(__file__).resolve().parents[1]
    scripts = {".py", ".sh", ".cpp", ".cu", ".h", ".cuh", ".hpp"}
    sources = scripts | {".c", ".cc", ".cxx", ".inl", ".cmake"}
    excluded = {"__pycache__", "build", "dist", "_dacegraphs", "_dotgraphs", "results", "CMakeFiles"}
    with tarfile.open(destination, "w") as archive:
        for name in (
            "conftest.py",
            "pytest.ini",
            "pyproject.toml",
            "dace/config_schema.yml",
            "dace/codegen/CMakeLists.txt",
        ):
            path = root / name
            if path.resolve() != path or not path.is_file():
                raise ValueError(f"Expected a regular checkout file: {name}")
            archive.add(path, name, recursive=False)
        for tree in ("dace", "tests", "lowp"):
            base = root / tree
            if base.is_symlink():
                raise ValueError(f"Refusing to upload a linked directory: {tree}")
            suffixes = scripts if tree == "lowp" else sources
            for directory, dirs, files in os.walk(base):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d not in excluded]
                folder = Path(directory)
                for name in files:
                    path = folder / name
                    if name.startswith(".") or path.suffix not in suffixes:
                        continue
                    if not path.is_symlink() and path.is_file():
                        archive.add(path, path.relative_to(root), recursive=False)


app = modal.App("dace-lowp", include_source=False)
image = (
    modal.Image.from_registry("nvidia/cuda:13.1.1-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("g++", "make")
    .pip_install(
        "numpy==2.5.2",
        "ml_dtypes==0.6.0",
        "networkx>=2.5",
        "astunparse",
        "sympy>=1.9",
        "pyyaml",
        "ply",
        "dill",
        "packaging",
        "typing-extensions",
        "ordered-set>=4",
        "scikit-build",
        "cmake",
        "ninja",
        "click>=8",
        "pytest>=8",
        "scipy",
        "cupy-cuda13x",
        "matplotlib",
    )
    .workdir("/work")
    .env(
        {
            "PYTHONPATH": "/work",
            "PYTHONUNBUFFERED": "1",
            "DACE_compiler_cuda_backend": "cuda",
            "DACE_compiler_cuda_cuda_arch": "100",
            "OMP_NUM_THREADS": "2",
        }
    )
)

if modal.is_local():
    # Keep mounts explicit: neither Modal's source discovery nor the image build needs the checkout.
    staging = tempfile.TemporaryDirectory()
    if metrics := os.environ.get("LOWP_METRICS"):
        # Only the local client needs the ICON staging code, and only for runs with metrics.
        import icon_metrics

        verified = Path(staging.name) / "icon_metrics.npz"
        icon_metrics.stage_verified_npz(Path(metrics), verified)
        remote = "/work/icon_metrics.npz"
        image = image.env({"LOWP_METRICS": remote}).add_local_file(verified, remote)
    bundle = Path(staging.name) / "source.tar"
    _pack_sources(bundle)
    image = image.add_local_file(__file__, "/work/modal_run.py").add_local_file(bundle, "/tmp/source.tar")


def _results(root: Path) -> dict[str, bytes]:
    """Collect small regular files without following links or returning unbounded data.

    :param root: Remote results directory.
    :return: Relative file names and contents.
    """
    files = {}
    remaining = 8 * 1024 * 1024
    if not root.is_symlink():
        for path in root.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            if path.stat().st_size > remaining or len(files) >= 256:
                print(f"Skipping {path}: results limit (8 MiB, 256 files)")
                continue
            data = path.read_bytes()
            files[str(path.relative_to(root))] = data
            remaining -= len(data)
    return files


@app.function(
    image=image,
    gpu="B200",
    cpu=(4, 4),
    memory=(32768, 32768),
    max_containers=1,
    retries=0,
    timeout=1200,
    scaledown_window=2,
)
def run(command: list[str]) -> tuple[int, dict[str, bytes]]:
    """Execute a single command, leaving time to return results after a timeout.

    :param command: Executable and arguments, without shell interpolation.
    :return: Shell exit status and files written under /tmp/results.
    """
    results = Path("/tmp/results")
    results.mkdir(exist_ok=True)
    with tarfile.open("/tmp/source.tar") as archive:
        archive.extractall("/work", filter="data")
    print(sys.version, flush=True)
    for package in ("numpy", "ml_dtypes", "cupy-cuda13x", "pytest", "scipy", "cmake", "ninja", "matplotlib"):
        print(package, importlib.metadata.version(package), flush=True)
    for probe in (
        ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv"],
        ["nvcc", "--version"],
        ["dpkg-query", "-W", "libcublas*"],
    ):
        subprocess.run(probe, timeout=10, check=False)

    # Inherit the container's live output streams. Kill the whole compiler/test process group on timeout.
    try:
        with subprocess.Popen(command, cwd="/work", start_new_session=True) as process:
            try:
                status = process.wait(timeout=1100)
            except subprocess.TimeoutExpired:
                print("Command timed out after 1100 seconds", file=sys.stderr, flush=True)
                os.killpg(process.pid, signal.SIGKILL)
                status = 124
    except OSError as error:
        print(error, file=sys.stderr, flush=True)
        status = 127 if isinstance(error, FileNotFoundError) else 126
    return (status if status >= 0 else 128 - status), _results(results)


def main() -> int:
    """Save the returned files and propagate the remote command's exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("results"), help="Local copy of /tmp/results (default: %(default)s)"
    )
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Remote executable and arguments, preceded by --")
    args = parser.parse_args()
    if args.command[:1] != ["--"] or len(args.command) < 2:
        parser.error("expected -- followed by a command")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with staging, modal.enable_output(), app.run():
        status, files = run.remote(args.command[1:])
    for name, data in files.items():
        path = output / name
        if path.resolve() != path or not path.is_relative_to(output):
            raise ValueError(f"Unsafe result path: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"Saved {path}")
    return status


if __name__ == "__main__":
    sys.exit(main())
