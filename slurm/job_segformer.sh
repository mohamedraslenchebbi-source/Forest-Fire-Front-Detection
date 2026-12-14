#!/bin/bash
#SBATCH --job-name=segformer
#SBATCH --output=segformer-%j.out
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --gres=gpu:1

set -e
PYTHON=${PYTHON:-python}

$PYTHON segmentation/segformer/entainement_segformer.py
