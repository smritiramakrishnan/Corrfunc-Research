#!/bin/bash

#SBATCH --job-name=wp_cluster_top_richness
#SBATCH --account=lyang4_projection_effects_0004
#SBATCH --array=0-3
#SBATCH --partition=standard-s
#SBATCH --output=wp-cluster-top-richness%A_%a.txt
#SBATCH --time=1-00:00:00
#SBATCH --mem=330GB
#SBATCH --cpus-per-task=32
#SBATCH --chdir=/users/smritir/Corrfunc-Research/jobs
#SBATCH --mail-type=all
#SBATCH --mail-user=smritir@smu.edu

module purge
module load miniforge
conda activate mamba_env

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

srun python3 wp_cluster_richness.py $SLURM_ARRAY_TASK_ID