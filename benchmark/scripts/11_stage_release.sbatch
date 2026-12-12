#!/bin/bash
#SBATCH --job-name=bench_11_stage_release
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source $(conda info --base)/etc/profile.d/conda.sh
conda activate saha
python $SLURM_SUBMIT_DIR/11_stage_release.py
