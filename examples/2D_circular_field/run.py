#!/bin/bash
# Example 2D, circularly polarized classical field: whole workflow (bash run.sh, from any directory).
#   EXE              directory of QuantumND_imag and QuantumND_real (default: root of the repository)
#   NP               MPI ranks (NR=2048 along the first direction must be divisible by NP)
#   OMP_NUM_THREADS  threads per rank
set -e
cd "$(dirname "$0")"
EXE=$(cd "${EXE:-../..}" && pwd)
NP=${NP:-8}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

python3 run_imag.py
mpirun -np "$NP" "$EXE/QuantumND_imag" params.imag > imag.log 2>&1
python3 run_real.py
mpirun -np "$NP" "$EXE/QuantumND_real" params.real > output.log 2>&1
echo "Done: PMD.real (read_PMD.m: momentum, energy and angular distributions), observables.real (norm, energy, dipole_r, Lz)"
