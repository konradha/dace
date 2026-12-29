#!/usr/bin/env bash
# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
set -euo pipefail

usage() {
    echo 'Usage: run.sh cpu|b200|gfx950|mi300a OUTPUT [all|gemm|stencil|block] [--smoke]' >&2
    exit 2
}

[[ $# -ge 2 && -n $2 ]] || usage
machine=$1
output=$(realpath -m -- "$2")
shift 2
suite=all
if [[ $# -gt 0 && $1 != --smoke ]]; then
    suite=$1
    shift
fi
case $suite in
    all) suites=(gemm stencil block) ;;
    gemm|stencil|block) suites=("$suite") ;;
    *) usage ;;
esac
[[ $# == 0 || ( $# == 1 && $1 == --smoke ) ]] || usage

case $machine in
    cpu) device=cpu ;;
    b200)
        device=cuda
        export DACE_compiler_cuda_cuda_arch=100
        ;;
    gfx950|mi300a)
        device=hip
        export DACE_compiler_cuda_hip_arch=gfx950
        if [[ $machine == mi300a ]]; then export DACE_compiler_cuda_hip_arch=gfx942; fi
        ;;
    *) usage ;;
esac
if [[ $device != cpu ]]; then
    export DACE_compiler_cuda_backend=$device DACE_LOWP_REQUIRE_GPU=1
fi

mkdir -p -- "$output"
shopt -s dotglob nullglob
existing=("$output"/*)
if (( ${#existing[@]} )); then
    echo "Refusing to mix runs: $output is not empty" >&2
    exit 1
fi
stencil_args=()
if [[ ( $suite == all || $suite == stencil ) && -n ${LOWP_METRICS:-} ]]; then
    stencil_args=(--metrics "$(realpath -e -- "$LOWP_METRICS")")
fi
cd -- "$(dirname -- "$0")/.."
export PYTHONPATH=$PWD PYTHONUNBUFFERED=1 DACE_cache=unique DACE_compiler_use_cache=0
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
args=(--device "$device" --output "$output")
python lowp/common.py "${args[@]}"

block_args=()
if [[ $device != cpu ]]; then
    python - "$machine" "$output/metadata.json" <<'PY'
import json
from pathlib import Path
import re
import sys

machine, metadata = sys.argv[1:]
gpu = json.loads(Path(metadata).read_text())['gpu']
arch, model = {
    'b200': ('sm_100', r'\bB200\b'),
    'gfx950': ('gfx950', r'\bMI35[05]X\b'),
    'mi300a': ('gfx942', r'\bMI300A\b'),
}[machine]
if gpu['arch'] != arch or not re.search(model, gpu['name'], re.IGNORECASE):
    sys.exit(f"Expected {machine} ({arch}), got {gpu['name']} ({gpu['arch']})")
PY
    tests=(tests/fp8_bf16_dtypes_test.py)
    for selected in "${suites[@]}"; do
        case $selected in
            gemm) tests+=(tests/library/blas/bf16_gemm_test.py) ;;
            stencil) tests+=(tests/passes/narrow_read_only_storage_test.py) ;;
            block)
                block_args=(--machine "$machine")
                tests+=(tests/library/blas/block_scaled_dequant_test.py)
                if [[ $machine != mi300a ]]; then
                    tests+=(tests/library/blas/block_scaled_matmul_cudatest.py)
                fi
                ;;
        esac
    done
    # A missing capability must not turn a required hardware case into a successful skipped test.
    python -m pytest -x -v -rs -m gpu --junitxml="$output/conformance.xml" "${tests[@]}"
    python - "$output/conformance.xml" "${tests[@]}" <<'PY'
from pathlib import Path
import sys
from xml.etree import ElementTree

report = ElementTree.parse(sys.argv[1])
if report.find('.//skipped') is not None:
    sys.exit('Required GPU conformance case skipped; see conformance.xml')
# The GPU marker can deselect an entire module without reporting a skip.
modules = {part for case in report.iter('testcase') for part in case.get('classname', '').split('.')}
for path in sys.argv[2:]:
    if Path(path).stem not in modules:
        sys.exit(f'No GPU conformance cases ran in {path}')
PY
fi

if [[ $device == cpu || $# == 1 ]]; then args+=(--smoke); fi
for selected in "${suites[@]}"; do
    case $selected in
        gemm) python lowp/gemm.py "${args[@]}" ;;
        stencil) python lowp/stencil.py "${args[@]}" "${stencil_args[@]}" ;;
        block) python lowp/block.py "${args[@]}" "${block_args[@]}" ;;
    esac
done
