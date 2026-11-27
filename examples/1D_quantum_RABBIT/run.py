#!/bin/bash
# Example 1D, quantum RABBIT: whole workflow (bash run.sh, from any directory).
#   EXE              directory of QuantumND_imag and QuantumND_real (default: root of the repository)
#   NP               MPI ranks per run (in 1D, NR=16384 must be divisible by NP^2: 1, 2, 4, 8, ...)
#   OMP_NUM_THREADS  threads per rank
# The runs of the phase scan are independent: on a cluster, run them in parallel (as in job_rabbit_scan.sh).
set -e
cd "$(dirname "$0")"
EXE=$(cd "${EXE:-../..}" && pwd)
NP=${NP:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

python3 run_imag.py
mpirun -np "$NP" "$EXE/QuantumND_imag" params.imag > imag.log 2>&1
python3 run_real.py
for dir in data/params_0_*/; do
    echo "Running $dir"
    (cd "$dir" && mpirun -np "$NP" "$EXE/QuantumND_real" params.real > output.log 2>&1)
done
echo "Done: sidebands with Build_single_file_PED.m, RABBIT trace with delay_RABBIT_trace.m (data in ./data)"
