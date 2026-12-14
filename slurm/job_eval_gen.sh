#!/bin/bash
#SBATCH --job-name=eval_gen
#SBATCH --output=eval_gen-%j.out
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --gres=gpu:1

set -e
PYTHON=${PYTHON:-python}

$PYTHON evaluation/generation/eval_generation.py
