#!/bin/bash
#SBATCH --job-name=fid_score
#SBATCH --output=fid_score-%j.out
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --gres=gpu:1

set -e
PYTHON=${PYTHON:-python}
REAL_DIR=${FIRE_FID_REAL:-data/real_images}
GENERATED_DIR=${FIRE_FID_GENERATED:-data/generated/04_img2img}

$PYTHON -m pytorch_fid "$REAL_DIR" "$GENERATED_DIR" --device cuda
