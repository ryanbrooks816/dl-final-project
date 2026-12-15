#!/bin/bash -l
#SBATCH --job-name=viewexp
#SBATCH --account=default
#SBATCH --partition=gpu
#SBATCH --constraint=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=oscar-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load "${OSCAR_PYTHON_MODULE:-python/3.9.23s-gwnt}"
module load "${OSCAR_CUDA_MODULE:-cuda/11.8.0-kuhf}"
python="${VIEWEXP_ENV:-$HOME/.venvs/transparent-view-py39}/bin/python"
export PYTHONPATH="$PWD/src:$PWD:$PWD/rabbit-rctrans-v1"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MPLBACKEND=Agg

"$python" -u -m "$@"
