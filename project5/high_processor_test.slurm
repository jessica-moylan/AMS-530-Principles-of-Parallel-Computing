#!/usr/bin/env bash
#SBATCH --job-name=wave3d_512
#SBATCH --partition=short-96core-shared
#SBATCH --output=wave3d_512_%j.out
#SBATCH --nodes=6
#SBATCH --ntasks=512
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=256M
#SBATCH --time=00:10:00

set -euo pipefail
module load mpi4py/latest

SCRIPT="/gpfs/scratch/jmoylan/AMS-530-Principles-of-Parallel-Computing/project5/wave_equation.py"

echo "=== p=512 | pencils (32 x 16 x 1) | periodic=False ==="
mpirun -np 512 python -u "$SCRIPT" 32 16 1
echo ""

echo "=== p=512 | cubes (8 x 8 x 8) | periodic=False ==="
mpirun -np 512 python -u "$SCRIPT" 8 8 8
echo ""
