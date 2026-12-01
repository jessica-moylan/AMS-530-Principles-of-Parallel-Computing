#!/usr/bin/env bash
#SBATCH --job-name=wave3d_1_to_64
#SBATCH --partition=short-96core-shared
#SBATCH --output=wave3d_small_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --time=00:20:00

set -euo pipefail
module load mpi4py/latest

SCRIPT="/gpfs/scratch/jmoylan/AMS-530-Principles-of-Parallel-Computing/project5/wave_equation.py"

run_case() {
    local p="$1" label="$2" px="$3" py="$4" pz="$5" flag="$6"
    local args=("$px" "$py" "$pz")
    if [[ -n "$flag" ]]; then
        args+=("$flag")
    fi

    echo "=== p=$p | $label ($px x $py x $pz) | periodic=${flag:-False} ==="
    mpirun --bind-to core:overload-allowed -np "$p" python -u "$SCRIPT" "${args[@]}"
    echo ""
}

run_case 1  "serial"           1  1 1 ""
run_case 8  "slabs"            8  1 1 ""
run_case 8  "pencils"          4  2 1 ""
run_case 8  "cubes"            2  2 2 ""
run_case 64 "slabs"            64 1 1 ""
run_case 64 "pencils"          8  8 1 ""
run_case 64 "cubes"            4  4 4 ""
run_case 1  "serial-periodic"  1  1 1 "--periodic"
run_case 64 "slabs-periodic"   64 1 1 "--periodic"
run_case 64 "pencils-periodic" 8  8 1 "--periodic"
run_case 64 "cubes-periodic"   4  4 4 "--periodic"
