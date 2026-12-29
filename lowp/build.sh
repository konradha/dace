#!/usr/bin/env bash
# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
set -euo pipefail

usage() {
    echo 'Usage: build.sh --stage MACHINE WHEELHOUSE | build.sh MACHINE VENV WHEELHOUSE' >&2
    exit 2
}

[[ $# == 3 ]] || usage
if [[ $1 == --stage ]]; then
    machine=$2
else
    machine=$1
    venv=$2
fi
wheels=$(realpath -m -- "$3")
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
if [[ ! -f $root/dace/external/moodycamel/blockingconcurrentqueue.h ]]; then
    echo 'Stage the dace/external/moodycamel submodule with the checkout before building.' >&2
    exit 1
fi

# Install DaCe's dependencies, not DaCe itself. The tests and generated code use the checkout's headers.
deps=$(python3 - "$root/pyproject.toml" <<'PY'
import sys
import tomllib

with open(sys.argv[1], 'rb') as project:
    print(*tomllib.load(project)['project']['dependencies'], sep='\n')
PY
)
mapfile -t requirements <<< "$deps"
requirements+=("numpy==2.4.6; python_version == '3.11'" "numpy==2.5.2; python_version >= '3.12'"
               'ml_dtypes==0.6.0' 'pytest>=8' scipy matplotlib)
case $machine in
    cpu) ;;
    b200) requirements+=(cupy-cuda13x) ;;
    gfx950|mi300a) requirements+=(cupy) ;;
    *) usage ;;
esac

# Only the explicit staging mode may use a package index. Never reuse a CuPy wheel built for another ISA.
if [[ $1 == --stage ]]; then
    options=()
    if [[ $machine == gfx950 || $machine == mi300a ]]; then
        export ROCM_HOME=${ROCM_HOME:-${ROCM_PATH:?Set ROCM_PATH to the ROCm toolkit root}}
        export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx950
        if [[ $machine == mi300a ]]; then export HCC_AMDGPU_TARGET=gfx942; fi
        options+=(--no-binary=cupy)
    fi
    mkdir -p -- "$(dirname -- "$wheels")"
    mkdir -- "$wheels"
    python3 -m pip wheel --no-cache-dir --wheel-dir "$wheels" "${options[@]}" "${requirements[@]}"
    (cd -- "$wheels" && sha256sum -- *.whl > "$machine.sha256")
    exit 0
fi

(cd -- "$wheels" && sha256sum --check "$machine.sha256")
mkdir -p -- "$(dirname -- "$venv")"
mkdir -- "$venv"
python3 -m venv "$venv"
export PIP_CONFIG_FILE=/dev/null
"$venv/bin/python" -m pip --isolated --disable-pip-version-check install --no-index --no-cache-dir \
    --only-binary=:all: --find-links "$wheels" "${requirements[@]}"
"$venv/bin/python" -m pip --isolated --disable-pip-version-check check
