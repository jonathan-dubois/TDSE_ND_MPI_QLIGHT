"""Example 2D, circularly polarized classical field -- real-time stage: attoclock-like strong-field ionization.

2D soft-Coulomb hydrogen (Ip = 0.477 a.u.) ionized by a circularly polarized few-cycle pulse at 800 nm (classical mode only).
With ELLIPTICITY 1, the vector potential rotates counterclockwise,
    A(t) = (F0/w) f(t) [cos(w t + CEP), sin(w t + CEP)],   E(t) = -dA/dt,
where INTENSITY gives the amplitude F0 of each component: |E| = F0 f(t), i.e. a cycle-averaged intensity of 2 x INTENSITY
(ELLIPTICITY -1 reverses the helicity). The cos4 envelope lasts 4 optical cycles (intensity FWHM of about one cycle).
With CEP 0, the field is maximal at t = DURATION/2, where A = (F0/w, 0): in the strong-field approximation, the electrons
released there end with p = -A = (-F0/w, 0), with F0/w = 0.94 a.u. at 1e14 W/cm^2. The PMD is a crescent around
|p| = 0.94 a.u., whose maximum is rotated away from -p_x by the attoclock offset angle (Coulomb attraction).
The ground state is isotropic, so a change of CEP rotates the whole PMD by the same angle (a simple check).
The time-dependent Lz gives the angular momentum transferred by the circular field.

Needs output.imag (run_imag.py, then QuantumND_imag): see run.sh for the whole workflow.
"""
import math
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))  # quantumnd.py and generate_quantum_light.py (or PYTHONPATH after make install)
os.chdir(HERE)                                              # files written next to this script
from quantumnd import Run, Real, ClassicalMode

# Parameters ------------------------------------------------------------------------------------------------------
W0 = 45.5637639947958/800.        # angular frequency (a.u.), 800 nm
T0 = 2*math.pi/W0                 # optical period (a.u.)
DURATION = 4*T0                   # cos4 envelope (a.u.)

run = Run(
    real=Real(nr=2048, states=[1], coeffs=[1.], cap=[0.1, 20.], gauge="velocity",  # box of 1024 a.u. in each direction
              integrator="BM4", dt=0.1, t_integration=DURATION + 100.,               # electrons with |p| < 1 a.u. stay away from the CAP
              classical=[ClassicalMode(intensity=1e14, wavelength=800., ellipticity=1., cep=0., envelope="cos4", duration=DURATION)],
              observables=["norm", "energy", "dipole_r", "Lz", "PMD", "PED"],
              dt_save=1., p_max=1.5, r_mask=[30., 40.], de=0.005, ne=200),
    imag_output="output.imag",
)
run.write_real()

# Scan of the CEP (one directory per run), e.g. to check the rotation of the PMD:
# for j, cep in enumerate([0., math.pi/2, math.pi]):
#     run.real.classical[0].cep = cep
#     run.imag_output = "../output.imag"           # output.imag seen from the run directory
#     run.write_real(f"cep_{j}/params.real")
