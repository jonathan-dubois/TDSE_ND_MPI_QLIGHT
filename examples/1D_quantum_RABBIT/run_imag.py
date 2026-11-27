"""Example 1D, quantum RABBIT -- imaginary-time stage (run once).

Ground state of the 1D soft-Coulomb hydrogen V(x) = -1/sqrt(x^2+2) (E_0 = -0.5 a.u.). Writes params.imag.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))  # quantumnd.py and generate_quantum_light.py (or PYTHONPATH after make install)
os.chdir(HERE)                                              # files written next to this script
from quantumnd import Run, System, Imag

run = Run(
    system=System(dimension=1, potential="H_1D", dr=0.2),
    imag=Imag(output="output.imag", nr=512, n_states=1, integrator="BM4", dt=0.1, t_integration=200.),
)
run.write_imag()
