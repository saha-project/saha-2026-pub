#!/bin/bash
#SBATCH --job-name=bench_09_save_predictions
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source $(conda info --base)/etc/profile.d/conda.sh
conda activate saha
python $SLURM_SUBMIT_DIR/09_save_predictions.py
