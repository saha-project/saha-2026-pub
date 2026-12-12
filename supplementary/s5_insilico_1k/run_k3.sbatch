#!/bin/bash
#SBATCH --job-name=k3
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -eo pipefail
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ${ENV:-saha}
cd $SAHA_DATA_DIR/analysis/K_quick
python -u $SLURM_SUBMIT_DIR/03_insilico_validation.py $1
