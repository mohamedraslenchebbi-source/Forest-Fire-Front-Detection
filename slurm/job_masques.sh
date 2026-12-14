#!/bin/bash
#SBATCH --job-name=masques
#SBATCH --output=masques-%j.out
#SBATCH --time=01:00:00
#SBATCH --mem=8G

set -e
PYTHON=${PYTHON:-python}

$PYTHON dataset_generation/generation_masques.py
