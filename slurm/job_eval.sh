#!/bin/bash
#SBATCH --job-name=eval_unet
#SBATCH --output=eval_unet-%j.out
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --gres=gpu:1

set -e
PYTHON=${PYTHON:-python}

$PYTHON evaluation/segmentation/evaluation_unet.py
