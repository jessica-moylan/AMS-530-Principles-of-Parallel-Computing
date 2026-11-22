#!/usr/bin/env bash

#SBATCH --job-name=project4_taskA
#SBATCH --partition=short-40core-shared
#SBATCH --output=output_taskB_vertical.txt
#SBATCH --ntasks-per-node=36
#SBATCH --nodes=1
#SBATCH --time=45:00

module load mpi4py/latest

mpirun --bind-to none -np 36 python -u /gpfs/scratch/jmoylan/AMS-530-Principles-of-Parallel-Computing/project4/heart_curve.py
