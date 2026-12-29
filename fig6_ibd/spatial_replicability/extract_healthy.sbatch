#!/bin/bash
#SBATCH --job-name=sprep_extract
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-34
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
source $(conda info --base)/etc/profile.d/conda.sh; conda activate cosmx-spatial
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
D=$SAHA_DATA_DIR/analysis/D_platform
python $SLURM_SUBMIT_DIR/00_extract_healthy_cayuga.py $D/store_list.tsv $D/1_shared_genes_1K_377.csv $D/spatial_replicability/out $SLURM_ARRAY_TASK_ID
