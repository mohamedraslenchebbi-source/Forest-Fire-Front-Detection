#!/bin/bash
#SBATCH --job-name=filtrage_ciel
#SBATCH --output=filtrage_ciel-%j.out
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --gres=gpu:1

set -e
PYTHON=${PYTHON:-python}

$PYTHON dataset_generation/filtrage_ciel.py
