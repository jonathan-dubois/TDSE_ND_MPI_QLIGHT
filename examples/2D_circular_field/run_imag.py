"""Example 2D, circularly polarized classical field -- imaginary-time stage (run once).

Ground state of the 2D soft-Coulomb hydrogen V(r) = -1/sqrt(r^2+0.7396) (E_0 = -0.477 a.u., converged for DR=0.5).
Writes params.imag.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))  # quantumnd.py and generate_quantum_light.py (or PYTHONPATH after make install)
os.chdir(HERE)                                              # files written next to this script
from quantumnd import Run, System, Imag

run = Run(
    system=System(dimension=2, potential="H_2D", dr=0.5),
    imag=Imag(output="output.imag", nr=128, n_states=1, integrator="BM4", dt=0.1, t_integration=200.),
)
run.write_imag()
