#!/bin/bash

#SBATCH --job-name=balltree_proxy_03_01
#SBATCH --account=lyang4_projection_effects_0004
#SBATCH --time=2:00:00
#SBATCH --mem=32G
#SBATCH --output=balltree_proxy_%A_%a.txt
#SBATCH --partition=htc
#SBATCH --cpus-per-task=1
#SBATCH --mail-type=all
#SBATCH --mail-user=smritir@smu.edu

module purge
module load miniforge
conda activate mamba_env

export OMP_NUM_THREAD=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

srun python3 balltree_proxy_03_01.py