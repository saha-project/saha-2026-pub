#!/bin/bash
#SBATCH --job-name=H_maxfuse_extract
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source $(conda info --base)/etc/profile.d/conda.sh
conda activate spatialdata
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
python $SLURM_SUBMIT_DIR/01_extract_cayuga.py $SLURM_SUBMIT_DIR/protein_gene_conversion.csv
