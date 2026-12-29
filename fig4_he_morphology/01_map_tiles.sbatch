#!/bin/bash
#SBATCH --job-name=G_conch_map
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
W=$SAHA_DATA_DIR/analysis/G_conch
python $SLURM_SUBMIT_DIR/01_map_tiles_cayuga.py $W/tiles.pq $W/slide_affines.json $W/mapped
