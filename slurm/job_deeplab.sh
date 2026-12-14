#!/bin/bash
#SBATCH --job-name=deeplab
#SBATCH --output=deeplab-%j.out
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --partition=besteffort
#SBATCH --gres=gpu:1

set -e
PYTHON=${PYTHON:-python}

$PYTHON segmentation/deeplab/entainement_deeplab.py
