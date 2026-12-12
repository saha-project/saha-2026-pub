#!/bin/bash
#SBATCH --job-name=C_gc_egress
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source $(conda info --base)/etc/profile.d/conda.sh
conda activate spatialdata
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
W=$SAHA_DATA_DIR/analysis/C_gc
python $SLURM_SUBMIT_DIR/02_gi_egress_isotype_cayuga.py $W/out
