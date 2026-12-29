#!/bin/bash
#SBATCH --job-name=N_nuclei
#SBATCH --partition=scu-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source $(conda info --base)/etc/profile.d/conda.sh
O=$SAHA_DATA_DIR/analysis/N_optional/out
[ -f $O/cells.csv.gz ] || python $SLURM_SUBMIT_DIR/B0_crops.py
conda activate cellpose3
python $SLURM_SUBMIT_DIR/B1_nuclei.py ${ARGS:-}
