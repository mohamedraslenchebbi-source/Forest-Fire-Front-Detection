#!/bin/bash
#SBATCH --job-name=eval_deeplab
#SBATCH --output=eval_deeplab-%j.out
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --gres=gpu:1

set -e
PYTHON=${PYTHON:-python}

$PYTHON evaluation/segmentation/evaluation_deeplab.py
