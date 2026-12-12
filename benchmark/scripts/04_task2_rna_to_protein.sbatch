#!/bin/bash
#SBATCH --job-name=bench_t2
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source $(conda info --base)/etc/profile.d/conda.sh
conda activate saha
python $SLURM_SUBMIT_DIR/04_task2_rna_to_protein.py
