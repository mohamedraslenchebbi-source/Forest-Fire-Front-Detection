#!/bin/bash
#SBATCH --job-name=gen_round2
#SBATCH --output=gen_round2-%j.out
#SBATCH --time=08:00:00
#SBATCH --mem=16G
#SBATCH --partition=besteffort
#SBATCH --gres=gpu:1

set -e
PYTHON=${PYTHON:-python}

$PYTHON dataset_generation/generation_dataset_round2.py
