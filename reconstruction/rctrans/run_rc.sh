#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x_%j.log
source ~/.bashrc
conda activate rctrans
cd ~/csci2470/RCTrans/TransRecon
python init_shape.py --case $1 || exit 1
python optim_transparent.py --case $1 --conf $2 --val_error