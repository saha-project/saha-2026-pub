#!/bin/bash
#SBATCH --job-name=umap3way_seeds
#SBATCH --partition=scu-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
D=$SAHA_DATA_DIR/analysis/B_ibd_umap_seeds
source $(conda info --base)/etc/profile.d/conda.sh
conda activate g4x-fatescape   # saha env's torch is CPU-only; same scvi 1.3.3 here, CUDA 12.8
python $SLURM_SUBMIT_DIR/run_seed.py $D/input/adata_fullscale_preprocessed.h5ad $D/out $SLURM_ARRAY_TASK_ID
