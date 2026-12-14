#!/bin/bash
#SBATCH --job-name=gen_dataset
#SBATCH --output=gen_dataset-%j.out
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

set -e
PYTHON=${PYTHON:-python}

$PYTHON dataset_generation/generation_dataset.py
