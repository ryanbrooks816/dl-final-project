#!/bin/bash -l
#SBATCH --job-name=viewexp-setup
#SBATCH --account=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=oscar-setup-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[[ -n ${SLURM_JOB_ID:-} ]] || { echo "Submit this launcher with sbatch."; exit 1; }
module load "${OSCAR_PYTHON_MODULE:-python/3.9.23s-gwnt}"
module load "${OSCAR_CUDA_MODULE:-cuda/11.8.0-kuhf}"
env_dir=${VIEWEXP_ENV:-$HOME/.venvs/transparent-view-py39}
if [[ ! -x "$env_dir/bin/python" ]]; then
    python3 -m venv "$env_dir"
fi
py="$env_dir/bin/python"
"$py" -c 'import sys; assert sys.version_info[:2] == (3, 9), sys.version'
"$py" -m pip install pip==25.2 setuptools==75.8.0 wheel==0.45.1
"$py" -m pip install numpy==1.26.4
"$py" -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
"$py" -m pip install kaolin==0.15.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.0.1_cu118.html
"$py" -m pip install -r src/runner/slurm/gpu-requirements.txt
"$py" -m pip check
mkdir -p results/environment
"$py" -m pip freeze > results/environment/oscar-pip-freeze.txt
