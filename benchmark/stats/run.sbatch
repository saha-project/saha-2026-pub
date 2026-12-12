#!/bin/bash
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# usage: sbatch --job-name=r2_t1 run.sbatch 01_t1_stats.py
set -euo pipefail
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ${ENV:-saha}
python $SLURM_SUBMIT_DIR/$1
