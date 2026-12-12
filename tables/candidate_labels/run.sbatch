#!/bin/bash
#SBATCH --partition=scu-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# usage: sbatch --job-name=NAME run.sbatch script.py [args]
set -eo pipefail
P=$SAHA_DATA_DIR/analysis/M_reannot
cd $P/refs; [ -s TS_Large_Intestine.h5ad ] || curl -sfL -o TS_Large_Intestine.h5ad https://datasets.cellxgene.cziscience.com/81781bd2-7a71-43a8-ab31-2a9009c1aea6.h5ad
source $(conda info --base)/etc/profile.d/conda.sh; conda activate cosmx-spatial; export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
cd $P; python -u $SLURM_SUBMIT_DIR/"$@"
