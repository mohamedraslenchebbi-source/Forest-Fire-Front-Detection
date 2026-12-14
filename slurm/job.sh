#!/bin/bash
#SBATCH --job-name=wildfire_unet
#SBATCH --output=wildfire_unet-%j.out
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1

set -e
PYTHON=${PYTHON:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

$PYTHON segmentation/unet/entainement_unet.py
