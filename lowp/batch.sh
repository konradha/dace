#!/usr/bin/env bash
# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
#flux: --job-name=dace-lowp -N 1 -x -q pbatch -t 2h
#SBATCH --job-name=dace-lowp
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --gpus-per-task=1
#SBATCH --time=02:00:00
set -euo pipefail

# Both schedulers spool the script. Submit from the shared checkout root, not from lowp/.
case ${1:-} in
    mi300a) exec flux run -N 1 -n 1 -c 8 -g 1 bash lowp/run.sh "$@" ;;
    b200|gfx950) exec srun --ntasks=1 --cpus-per-task=8 --gpus-per-task=1 bash lowp/run.sh "$@" ;;
    *) echo 'Usage: batch.sh mi300a|b200|gfx950 OUTPUT [all|gemm|stencil|block] [--smoke]' >&2; exit 2 ;;
esac
