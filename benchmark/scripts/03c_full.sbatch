#!/bin/bash
#SBATCH --job-name=bench_embed_full
#SBATCH --partition=scu-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source $(conda info --base)/etc/profile.d/conda.sh
conda activate trident
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python $SLURM_SUBMIT_DIR/03c_embed.py 
