#!/bin/bash
#SBATCH --job-name=s4qcall
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source $(conda info --base)/etc/profile.d/conda.sh
conda activate cosmx-spatial
python $SLURM_SUBMIT_DIR/extract_all.py
