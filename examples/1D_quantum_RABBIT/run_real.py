"""Example 1D, quantum RABBIT -- real-time stage: scan of the phase of the quantized infrared mode.

Three quantized modes (velocity gauge, linear polarization): infrared (800 nm, mode 0), H19 (mode a) and H21 (mode e),
with the same cos2 envelope, in the state
    |psi> = [sqrt(1-p)|0> + sqrt(p)|2>]_0  x  [|0>_a|1>_e + |1>_a|0>_e]/sqrt(2),   p = (1-sqrt(2/3))/2,
i.e. a squeezed infrared (p maximizes |<a_0^2>| - <a_0^dagger a_0> in this family of states) and one photon shared by
the two harmonics (entangled harmonics). All the mean fields vanish, <a_0> = <a_a> = <a_e> = 0, so that a semiclassical RABBIT
gives no oscillation, whereas here the correlator <a_e^dagger a_a a_0^2> = sqrt(p(1-p)/2) is nonzero: the sideband SB20
oscillates as cos(2 phi + theta) with the infrared phase phi, with a contrast (about 0.7 in TDPT) above the classical
ceiling (1+X_Q^2)^(-1/2) (about 0.5).

One run per infrared phase phi_j = 2 pi j/N_PHASE, in data/params_0_j/ (params.real and initial_state.bin), listed in
data/grid_values.dat: the layout read by Build_single_file_PED.m and delay_RABBIT_trace.m.
Needs output.imag (run_imag.py, then QuantumND_imag): see run.sh for the whole workflow.
"""
import math
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))  # quantumnd.py and generate_quantum_light.py (or PYTHONPATH after make install)
os.chdir(HERE)                                              # files written next to this script
from quantumnd import Run, Real, QuantumMode, Light
from generate_quantum_light import fock_state, coherent_state, product_state

# Parameters ------------------------------------------------------------------------------------------------------
W0 = 45.5637639947958/800.        # infrared angular frequency (a.u.), 800 nm
T0 = 2*math.pi/W0                 # infrared period (a.u.)
DURATION = 10*T0                  # cos2 envelope of all the modes (a.u.)
N_PHASE = 16                      # infrared phases phi_j = 2 pi j/N_PHASE

# State of the light (modes 0, a, e; C order: the last mode varies fastest) ----------------------------------------
p = (1 - math.sqrt(2/3))/2
ir = math.sqrt(1 - p)*fock_state(0, 4) + math.sqrt(p)*fock_state(2, 4)
harmonics = (product_state(fock_state(0, 3), fock_state(1, 3)) + product_state(fock_state(1, 3), fock_state(0, 3)))/math.sqrt(2)
# Classical reference (product of coherent states, nonzero mean fields):
# ir = coherent_state(math.sqrt(2*p), 4)
# harmonics = product_state(coherent_state(0.3, 3), coherent_state(0.3, 3))


def mode(fock_dim, q, intensity_per_photon):
    """Quantized mode of frequency q*W0, linearly polarized, with the common envelope."""
    return QuantumMode(fock_dim=fock_dim, frequency=q*W0, intensity_per_photon=intensity_per_photon, polarization=[1.],
                       envelope="cos2", duration=DURATION)


run = Run(
    real=Real(nr=16384, states=[1], coeffs=[1.], cap=[0.1, 20.], gauge="velocity",
              integrator="BM4", dt=0.1, t_integration=DURATION + 100.,  # the fastest electrons stay away from the CAP
              observables=["norm", "photon_number", "PMD", "PED"],
              dt_save=1., p_max=2., r_mask=[20., 30.], de=0.005, ne=200),
    light=Light(modes=[mode(4, 1, 1e9),      # infrared: room for one emitted photon above |2>
                       mode(3, 19, 1e7),     # H19 (absorption path)
                       mode(3, 21, 1e7)],    # H21 (emission path)
                state=product_state(ir, harmonics)),
    imag_output="../../output.imag",  # output.imag seen from data/params_0_j/
)

# One directory per infrared phase, and the list of the runs ------------------------------------------------------
os.makedirs("data", exist_ok=True)
with open(os.path.join("data", "grid_values.dat"), "w") as f:
    f.write("# i j state phase_IR\n")
    for j in range(N_PHASE):
        phi = 2*math.pi*j/N_PHASE
        run.light.modes[0].phase = phi
        run.write_real(f"data/params_0_{j}/params.real")
        f.write(f"0 {j} squeezed_entangled {phi:.10f}\n")
print(f"Wrote data/grid_values.dat ({N_PHASE} runs)")
