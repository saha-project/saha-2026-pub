#!/bin/bash
#SBATCH --job-name=dplat_shared
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source $(conda info --base)/etc/profile.d/conda.sh; conda activate cosmx-spatial
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
D=$SAHA_DATA_DIR/analysis/D_platform/shared_gene_hist
python $SLURM_SUBMIT_DIR/01_shared_counts.py $D/stores.tsv $D/1_shared_genes_1K_377.csv $D
