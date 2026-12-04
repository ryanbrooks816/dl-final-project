#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%j.log
source ~/.bashrc
conda activate csci2470
cd ~/csci2470/NaturalTransRecon
if [ $2 -le 1 ]; then python exp_runner.py --case $1 || exit 1; fi
if [ $2 -le 2 ]; then python export_mask.py --case $1 || exit 1; fi
if [ $2 -le 3 ]; then python export_texture.py --case $1 || exit 1; fi
if [ $2 -le 4 ]; then python init_shape.py --case $1 || exit 1; fi
python optim_transparent.py --case $1 --val_error