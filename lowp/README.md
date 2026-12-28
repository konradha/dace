<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->
# Low-precision hardware runs

Use the benchmark **integration checkout**, not a single feature branch. Run the commands below from its root. Keep the checkout, its revision (including the input revisions if assembled locally), the wheelhouse and the results together. Do not mix machines or reruns in one output directory.

| `MACHINE` | Device | Toolchain and block-scaled path |
| --- | --- | --- |
| `cpu` | Development host | C++20 with OpenMP. Smoke only; no CuPy. |
| `b200` | NVIDIA B200, `sm_100` | CUDA 13 development toolkit, `nvcc`, cuBLAS and cuBLASLt. |
| `gfx950` | AMD MI350X or MI355X | ROCm development toolkit with gfx950 support, `hipcc`, hipBLAS and block-capable hipBLASLt. |
| `mi300a` | Tuolumne MI300A, `gfx942` | ROCm, `hipcc`, hipBLAS. Block products use explicit `dequant`, not native block scaling. |

## Stage on a connected build host

Use Linux, Bash, GNU coreutils, CPython 3.11–3.14 (3.12 recommended) with `pip` and `venv`, and a C++20/OpenMP compiler. Match the destination's Python minor version, CPU architecture, system ABI and accelerator toolkit. Include the populated `dace/external/moodycamel` and `dace/external/cub` submodules when copying the checkout; a superproject archive alone omits them. Keep the tests, root pytest files, `pyproject.toml` and `lowp/` sources. Only **`--stage`** uses the package index. Each invocation needs a fresh destination.

```bash
# Run only the commands for the target(s) being prepared.
bash lowp/build.sh --stage cpu offline/cpu
bash lowp/build.sh --stage b200 offline/b200
```

On AMD, load the matching ROCm development environment before staging. The script [builds CuPy for HIP from source](https://docs.cupy.dev/en/stable/install.html#building-cupy-for-rocm-from-source), targeting `gfx942` or `gfx950` separately. The build host needs the ROCm math, FFT, sparse, random, collective and tracing development libraries required by CuPy. Use a build host, **not** a Tuolumne login node. For a standard ROCm installation with `hipcc` in its `bin/`, set the following on both build and runtime hosts after loading the toolkit:

```bash
export ROCM_PATH=${ROCM_PATH:-$(dirname "$(dirname "$(command -v hipcc)")")}
export ROCM_HOME="$ROCM_PATH"
export CMAKE_PREFIX_PATH="$ROCM_PATH${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# On the connected build host only:
bash lowp/build.sh --stage mi300a offline/mi300a
bash lowp/build.sh --stage gfx950 offline/gfx950
```

Transfer the checkout and the complete target wheelhouse (including `MACHINE.sha256`) to a shared filesystem visible to the job. The compiler, drivers, toolkit headers, shared libraries and local development tools are system prerequisites, not supplied by this wheelhouse.

## Offline build and local smoke

`bash lowp/build.sh MACHINE VENV WHEELHOUSE` verifies the wheel checksums and creates a **new** environment from local wheels only. Activate it before running or submitting a job. DaCe itself runs from the checkout; generated programs and direct baselines compile on the target outside the timed regions. Use a writable checkout and a shared, executable filesystem for the environment. Nothing needs to fetch packages or submodules on a compute node.

```bash
bash lowp/build.sh cpu .venvs/cpu offline/cpu
source .venvs/cpu/bin/activate
bash lowp/run.sh cpu results/cpu-smoke
```

CPU mode always selects small inputs and a short run. It is not hardware evidence. The runner also works in a pre-provisioned Python environment with the same dependencies.

## Run on one GPU

`bash lowp/run.sh MACHINE OUTPUT [all|gemm|stencil|block] [--smoke]` runs in the current allocation. `OUTPUT` must be empty or new. Use `all` (the default) for the first conformance and measurement run on each machine. `--smoke` reduces the benchmarks, **not** the GPU checks. Reserve one GPU and leave the scheduler's device visibility in place. For example, on an allocated B200:

```bash
bash lowp/build.sh b200 .venvs/b200 offline/b200
source .venvs/b200/bin/activate
bash lowp/run.sh b200 results/b200-smoke all --smoke
bash lowp/run.sh b200 results/b200
```

For **Tuolumne**, submit from the shared checkout root with the ROCm environment above active. The [Flux batch job](https://hpc.llnl.gov/documentation/user-guides/using-el-capitan-systems/introduction-and-quickstart/flux) requests one exclusive node in `pbatch`, then launches one task with one GPU. Do not run `run.sh` on the login node.

```bash
bash lowp/build.sh mi300a .venvs/mi300a offline/mi300a
source .venvs/mi300a/bin/activate
flux batch lowp/batch.sh mi300a results/tuolumne
```

On **Slurm**, use the matching target environment and GPU partition. `batch.sh` requests one task and one GPU; pass account, partition, GPU constraints or a longer wall time as scheduler options before the script name if required. The same script accepts a single suite and `--smoke`.

```bash
# On a gfx950 cluster:
bash lowp/build.sh gfx950 .venvs/gfx950 offline/gfx950
source .venvs/gfx950/bin/activate
sbatch lowp/batch.sh gfx950 results/gfx950
# On a B200 cluster with the B200 environment active:
sbatch lowp/batch.sh b200 results/b200-block block
```

The runner captures `metadata.json` first, checks the GPU model and architecture and sets `DACE_LOWP_REQUIRE_GPU=1`. Before any timing, `pytest -x -m gpu` runs dtype conformance plus the selected suites' BF16 GEMM, storage narrowing, or block dequantization and Lt tests. Only MI300A omits Lt. A failure, skip or missing test module stops the job; inspect `conformance.xml` and the job log. Do not time a failed route or substitute a different implementation. An unsupported optional probe is not a measured result.

Full runs use the suite defaults (sizes 4096, 8192 and 16384; at least 30 repetitions after warmup). For ICON, optionally export `LOWP_METRICS` as the path to a local `.npz` containing `ddxn_z_full` and `ddxt_z_full`; otherwise treat the inputs as synthetic. Respect the stencil's accuracy and MI300A speedup stop conditions; a partial run is not a complete comparison.

## Reproduce the report

Each suite writes raw synchronized host samples to `gemm.csv`, `stencil.csv` or `block.csv`, plus `*_summary.csv` with medians, quartiles and IQR. `event_ms` is a separate stream-event measurement where available, not host latency. Preserve the metadata, conformance output and job log alongside the CSVs. Review unavailable clock, driver or library readings before publishing. Regenerate the report from a successful full run without rerunning the GPU work:

```bash
PYTHONPATH="$PWD" python lowp/report.py --output results/tuolumne
```

Compare the **actual** route, including widening, scale conversion or dequantization, not just the requested preset. Vendor kernels provide the GEMM throughput; DaCe exposes them to the same program. ICON measurements describe one stencil with two static metric fields, not an application-wide speedup.
