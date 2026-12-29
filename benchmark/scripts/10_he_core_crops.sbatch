#!/bin/bash
#SBATCH --job-name=bench_10_he_crops
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source $(conda info --base)/etc/profile.d/conda.sh
conda activate saha
python $SLURM_SUBMIT_DIR/10_he_core_crops.py A3:A3_gc07 A2:A2_20
