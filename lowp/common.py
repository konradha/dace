# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Measure low-precision benchmarks, or capture machine metadata for one run."""

import argparse
import csv
import ctypes
import json
import math
import os
import platform
import re
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from types import ModuleType
from typing import Any

import numpy as np

_WARMUPS = 3
_CONFIG_KEYS = (
    "compiler.build_type",
    "compiler.cuda.backend",
    "compiler.cuda.cuda_arch",
    "compiler.cuda.hip_arch",
    "compiler.cuda.default_block_size",
    "compiler.cuda.chiplet_number",
    "compiler.cuda.gpu_stream_scheduler",
    "compiler.cuda.max_concurrent_streams",
    "compiler.cuda.synchronize_on_exit",
    "compiler.cuda.syncdebug",
    "library.blas.default_implementation",
    "library.blas.override",
)


def _cupy(device: str) -> ModuleType:
    """Load the GPU runtime only for GPU runs.

    :param device: Requested GPU backend.
    :return: CuPy built for that backend.
    """
    if device not in ("cuda", "hip"):
        raise ValueError(f"Expected cpu, cuda or hip, got {device!r}")
    import cupy as cp

    backend = "hip" if cp.cuda.runtime.is_hip else "cuda"
    if backend != device:
        raise RuntimeError(f"Requested {device}, but installed CuPy uses {backend}")
    return cp


class _Samples(list[float]):
    """Host milliseconds with optional, independently timed GPU stream samples."""

    event_ms: list[float] | None = None


def measure(call: Callable[[], None], device: str, repetitions: int, *, stream: Any = None) -> list[float]:
    """Time complete calls, including launch and completion but excluding warmups.

    :param call: Prepared operation, with compilation and input staging already done.
    :param device: ``cpu``, ``cuda`` or ``hip``.
    :param repetitions: Number of timed calls per timing method.
    :param stream: Optional CuPy stream known to order **all** work in ``call``.
        Enables a separate event pass so event instrumentation cannot affect host
        overhead comparisons. Omit for opaque or multi-stream DaCe calls.
    :return: Synchronized host milliseconds. Pass the original list to :func:`record`
        to retain event results as well.
    """
    if repetitions < 1:
        raise ValueError("At least one timed repetition is required")
    if device == "cpu" and stream is not None:
        raise ValueError("CPU timing does not use a GPU stream")
    cp = None if device == "cpu" else _cupy(device)
    # The current CuPy stream need not be the stream used by generated code.
    synchronize = cp.cuda.runtime.deviceSynchronize if cp is not None else None
    if synchronize is not None:
        synchronize()
    for _ in range(_WARMUPS):
        call()
        if synchronize is not None:
            synchronize()

    samples = _Samples()
    for _ in range(repetitions):
        start = perf_counter_ns()
        call()
        if synchronize is not None:
            synchronize()
        samples.append((perf_counter_ns() - start) / 1e6)

    if stream is not None:
        begin, end = cp.cuda.Event(), cp.cuda.Event()
        samples.event_ms = []
        for _ in range(repetitions):
            begin.record(stream)
            call()
            end.record(stream)
            end.synchronize()
            samples.event_ms.append(cp.cuda.get_elapsed_time(begin, end))
    return samples


def _append_csv(path: Path, fields: list[str], rows: Iterable[dict[str, object]]) -> None:
    """Append a case, atomically expanding the header only when new metrics appear.

    :param path: Suite results file.
    :param fields: Column names for the incoming case.
    :param rows: New observations, one dictionary per row.
    """
    with path.open("a+", newline="", encoding="utf-8") as file:
        file.seek(0)
        reader = csv.DictReader(file)
        existing = reader.fieldnames or []
        if not existing or all(key in existing for key in fields):
            file.seek(0, os.SEEK_END)
            writer = csv.DictWriter(file, existing or fields)
            if not existing:
                writer.writeheader()
            writer.writerows(rows)
            return

        columns = existing + [key for key in fields if key not in existing]
        tmp = tempfile.NamedTemporaryFile(mode="w", dir=path.parent, newline="", encoding="utf-8", delete=False)
        replacement = Path(tmp.name)
        try:
            with tmp as output:
                writer = csv.DictWriter(output, columns)
                writer.writeheader()
                writer.writerows(reader)
                writer.writerows(rows)
            replacement.replace(path)
        finally:
            replacement.unlink(missing_ok=True)


def _summary(samples: list[float], prefix: str = "") -> dict[str, float]:
    """Compute linearly interpolated quartiles, including for single-sample smoke runs.

    :param samples: Elapsed milliseconds.
    :param prefix: Timing method prefix for column names.
    :return: Quartiles and interquartile range in milliseconds.
    """
    if not samples or any(not math.isfinite(value) or value < 0 for value in samples):
        raise ValueError("Expected finite, nonnegative timing samples")
    q1, median, q3 = np.percentile(samples, (25, 50, 75))
    return {f"{prefix}median_ms": median, f"{prefix}q1_ms": q1, f"{prefix}q3_ms": q3, f"{prefix}iqr_ms": q3 - q1}


@contextmanager
def _output_lock(output: Path) -> Iterator[None]:
    """Serialize suite writers even when replacing a CSV changes its inode.

    :param output: Run directory on the Linux benchmark host.
    """
    import fcntl

    directory = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        yield
    finally:
        os.close(directory)


def record(output: Path, suite: str, samples: list[float], **metrics: object) -> None:
    """Append one case to the suite's raw and summary CSV files.

    :param output: Run directory.
    :param suite: Suite name, e.g. ``gemm``, ``stencil`` or ``block``.
    :param samples: Host times from :func:`measure` or an external benchmark, in ms.
    :param metrics: Case identifiers and measurements. Missing fields are left blank.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", suite):
        raise ValueError(f"Invalid suite name: {suite!r}")
    events = samples.event_ms if isinstance(samples, _Samples) else None
    stats = _summary(samples)
    raw_fields = ["sample", "time_ms", "event_ms"]
    reserved = set(raw_fields) | {"repetitions"} | set(stats) | {f"event_{key}" for key in stats}
    if events is not None:
        if len(events) != len(samples):
            raise ValueError("Host and event sample counts differ")
        stats.update(_summary(events, "event_"))
    if conflicts := reserved.intersection(metrics):
        raise ValueError(f"Reserved timing columns: {sorted(conflicts)}")
    output.mkdir(parents=True, exist_ok=True)
    rows = (
        {**metrics, "sample": i + 1, "time_ms": elapsed, "event_ms": events[i] if events is not None else None}
        for i, elapsed in enumerate(samples)
    )
    summary = {**metrics, "repetitions": len(samples), **stats}
    with _output_lock(output):
        _append_csv(output / f"{suite}.csv", [*metrics, *raw_fields], rows)
        _append_csv(output / f"{suite}_summary.csv", list(summary), [summary])


def _probe(pattern: str, *command: str) -> str | None:
    """Extract a version or numeric reading; never store command output or diagnostics.

    :param pattern: Regular expression with one capture group.
    :param command: Fixed local tool invocation.
    :return: Matched value, or ``None`` for unavailable tools or readings.
    """
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(pattern, result.stdout, re.MULTILINE) if result.returncode == 0 else None
    return match.group(1) if match else None


def _sysfs(path: Path) -> str | None:
    """Read an optional numeric Linux hardware property.

    :param path: Driver or sensor file.
    :return: Numeric value or dotted version, if exposed by this host.
    """
    try:
        value = path.read_text().strip()
    except OSError:
        return None
    return value if re.fullmatch(r"[0-9.]+", value) else None


def _blas_version(name: str) -> int | str | None:
    """Read the loaded BLAS library's version, not CuPy's build-time version.

    :param name: API prefix: cublas, cublasLt, hipblas, hipblasLt or rocblas.
    :return: Vendor's version, or ``None`` if unavailable.
    """
    soname = "hipblaslt" if name == "hipblasLt" else name
    try:
        library = ctypes.CDLL(f"lib{soname}.so")
        if name == "cublasLt":
            library.cublasLtGetVersion.restype = ctypes.c_size_t
            return library.cublasLtGetVersion()
        if name == "rocblas":
            size = ctypes.c_size_t()
            if library.rocblas_get_version_string_size(ctypes.byref(size)) != 0:
                return None
            buffer = ctypes.create_string_buffer(size.value)
            status = library.rocblas_get_version_string(buffer, size)
            return buffer.value.decode("ascii") if status == 0 else None

        suffix = "_v2" if name == "cublas" else ""
        create = getattr(library, f"{name}Create{suffix}")
        get_version = getattr(library, f"{name}GetVersion{suffix}")
        destroy = getattr(library, f"{name}Destroy{suffix}")
    except (OSError, AttributeError):
        return None

    handle = ctypes.c_void_p()
    if create(ctypes.byref(handle)) != 0:
        return None
    try:
        version = ctypes.c_int()
        status = get_version(handle, ctypes.byref(version))
        return version.value if status == 0 else None
    finally:
        destroy(handle)


def _gpu_metadata(device: str) -> dict[str, object]:
    """Describe the selected logical GPU, not necessarily physical GPU zero.

    :param device: Requested runtime backend.
    :return: Hardware, SDK, library, driver and clock fields.
    """
    cp = _cupy(device)
    runtime = cp.cuda.runtime
    index = runtime.getDevice()
    props = runtime.getDeviceProperties(index)
    bus = os.fsdecode(runtime.deviceGetPCIBusId(index)).lower()
    clocks = {}
    # CUDA 13 moved these fields out of cudaDeviceProp into device attributes.
    for kind, key, attr in (
        ("core", "clockRate", "cudaDevAttrClockRate"),
        ("memory", "memoryClockRate", "cudaDevAttrMemoryClockRate"),
    ):
        rate = props.get(key)
        if rate is None and hasattr(runtime, attr):
            try:
                rate = runtime.deviceGetAttribute(getattr(runtime, attr), index)
            except runtime.CUDARuntimeError:
                rate = None
        clocks[f"rated_{kind}_khz"] = rate
    if device == "cuda":
        arch = f"sm_{props['major']}{props['minor']}"
        sdk = _probe(r"\bV([0-9.]+)", "nvcc", "--version")
        libraries = {"cuBLAS": _blas_version("cublas"), "cuBLASLt": _blas_version("cublasLt")}
        reading = _probe(
            r"^([0-9.]+,[^,\r\n]*,[^,\r\n]*)$",
            "nvidia-smi",
            f"--id={bus}",
            "--query-gpu=driver_version,clocks.current.sm,clocks.current.memory",
            "--format=csv,noheader,nounits",
        )
        driver = None
        if reading:
            driver, core, memory = reading.split(",")
            if core.strip().isdigit():
                clocks["current_core_khz"] = int(core) * 1000
            if memory.strip().isdigit():
                clocks["current_memory_khz"] = int(memory) * 1000
    else:
        arch = os.fsdecode(props["gcnArchName"]).split(":", 1)[0]
        sdk = _probe(r"^\s*([0-9.]+)", "hipconfig", "--version")
        libraries = {
            "hipBLAS": _blas_version("hipblas"),
            "hipBLASLt": _blas_version("hipblasLt"),
            "rocBLAS": _blas_version("rocblas"),
        }
        driver = (
            _sysfs(Path("/sys/module/amdgpu/version"))
            or _probe(r"(?i)^\s*VERSION:\s*([0-9][0-9a-z.+_-]*)\s*$", "amd-smi", "static", "--gpu", bus, "--driver")
            or _probe(r"(?i)amdgpu version:\s*([0-9.]+)", "amd-smi", "version")
        )
        sensors = Path("/sys/bus/pci/devices") / bus / "hwmon"
        for sensor in sensors.glob("hwmon*"):
            for i, kind in enumerate(("core", "memory"), start=1):
                hz = _sysfs(sensor / f"freq{i}_input")
                if hz:
                    clocks[f"current_{kind}_khz"] = int(hz) // 1000
    return {
        "gpu": {
            "name": os.fsdecode(props["name"]),
            "arch": arch,
            "device_index": index,
            "pci_bus_id": bus,
            "memory_bytes": props["totalGlobalMem"],
            "multiprocessors": props["multiProcessorCount"],
        },
        "clocks": clocks,
        "driver": {"version": driver, "api_version": runtime.driverGetVersion()},
        "sdk": {"compiler_version": sdk, "runtime_version": runtime.runtimeGetVersion()},
        "libraries": libraries,
        "cupy": cp.__version__,
    }


def main() -> None:
    """Write the allowlisted run environment to ``--output/metadata.json``."""
    import ml_dtypes

    import dace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "hip"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = {
        "device": args.device,
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "name": platform.node(),
            "system": platform.system(),
            "kernel": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
        },
        "versions": {
            "python": platform.python_version(),
            "dace": dace.__version__,
            "numpy": np.__version__,
            "ml_dtypes": ml_dtypes.__version__,
            "checkout_head": _probe(r"^([0-9a-f]{40,64})$", "git", "rev-parse", "HEAD"),
        },
        "dace_config": {key: dace.Config.get(*key.split(".")) for key in _CONFIG_KEYS},
        "timing": {
            "warmups": _WARMUPS,
            "time_ms": "host perf_counter_ns through device-wide completion",
            "event_ms": "separate pass on a known launch stream; blank if not available",
        },
    }
    if args.device != "cpu":
        metadata.update(_gpu_metadata(args.device))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
