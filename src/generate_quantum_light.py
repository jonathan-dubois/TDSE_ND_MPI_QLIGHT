"""
Generator of the quantized modes for QuantumND_real (file format version 3).
All the properties of the quantized modes are defined here (none in params.real).

Layout of the binary file (native byte order, no padding), read by Read_quantum_light in parameters.c:
    char[8]     b"QLIGHTv3"                format tag
    int32       n_modes                    number of quantized modes
    int32       dim                        number of components of the polarization vectors (= DIMENSION)
    int32       fock_dims[n_modes]         Fock-space dimension of each mode (photon numbers 0..d-1)
    float64     frequencies[n_modes]       angular frequency of each mode (a.u.)
    float64     f0[n_modes]                vacuum electric-field amplitude of each mode (a.u.)
    float64     phase[n_modes]             carrier phase of each mode
    float64     duration[n_modes]          duration of the envelope of each mode (a.u.)
    float64     delay[n_modes]             delay of the envelope of each mode (a.u.)
    char[16]    envelope[n_modes]          envelope name of each mode (null-padded ASCII)
    complex128  polarization[n_modes,dim]  polarization vector of each mode (mode-major)
    complex128  psi[prod(fock_dims)]       state vector, C order: the LAST mode varies fastest

Convention (interaction picture), identical to the classical modes for a coherent state |alpha>, alpha real:
    A_k(t) = (f0_k/w_k) f_k(t-delay_k) [eps_k a_k exp(-i(w_k (t-delay_k)+phase_k)) + h.c.],   E_k = -dA_k/dt
    -> <A_k> = (F0/w_k) f_k cos(w_k (t-delay_k)+phase_k) with F0 = 2 f0_k alpha
"""
import math
import numpy as np

MAGIC = b"QLIGHTv3"
ENVELOPE_BYTES = 16                               # width of an envelope name in the file
MAX_ENVELOPE_CHAR = 10                            # must match MAX_ENVELOPE_CHAR in parameters.h (names of at most 9 characters)
KNOWN_ENVELOPES = ("constant", "trapz", "cos2", "cos4")


# --- Single-mode states (truncated Fock basis) ---------------------------------
def fock_state(n, d):
    """Fock state |n> in a space of dimension d."""
    if not 0 <= n < d:
        raise ValueError(f"photon number {n} outside the truncated space (dimension {d})")
    psi = np.zeros(d, dtype=np.complex128)
    psi[n] = 1.0
    return psi


def coherent_state(alpha, d):
    """Coherent state |alpha>, truncated to d Fock states and renormalized."""
    n = np.arange(d)
    psi = np.array([alpha**k / math.sqrt(math.factorial(k)) for k in n], dtype=np.complex128)
    psi *= np.exp(-abs(alpha)**2 / 2)
    lost = 1.0 - np.vdot(psi, psi).real
    if lost > 1e-6:
        print(f"WARNING: truncation to {d} Fock states loses a weight {lost:.2e} of |alpha={alpha}>")
    return psi / np.linalg.norm(psi)


def product_state(*states):
    """Tensor product of single-mode states; np.kron gives the C order (last mode fastest)."""
    psi = np.array([1.0], dtype=np.complex128)
    for s in states:
        psi = np.kron(psi, s)
    return psi


# --- Writer ----------------------------------------------------------------------
def write_quantum_light(filename, fock_dims, frequencies, f0, phase, duration, delay, envelope, polarization, psi):
    fock_dims = np.asarray(fock_dims, dtype=np.int32)
    n_modes = fock_dims.size
    frequencies = np.asarray(frequencies, dtype=np.float64)
    f0 = np.asarray(f0, dtype=np.float64)
    phase = np.asarray(phase, dtype=np.float64)
    duration = np.asarray(duration, dtype=np.float64)
    delay = np.asarray(delay, dtype=np.float64)
    envelope = list(envelope)
    polarization = np.atleast_2d(np.asarray(polarization, dtype=np.complex128))
    psi = np.asarray(psi, dtype=np.complex128).ravel()  # C order
    dim = polarization.shape[1]

    # Consistency checks (the C code checks again)
    for name, arr in (("frequencies", frequencies), ("f0", f0), ("phase", phase), ("duration", duration), ("delay", delay)):
        if arr.size != n_modes:
            raise ValueError(f"{name} has {arr.size} values, but there are {n_modes} modes")
    if len(envelope) != n_modes or polarization.shape[0] != n_modes:
        raise ValueError(f"envelope and polarization must have {n_modes} entries")
    if psi.size != np.prod(fock_dims):
        raise ValueError(f"psi has {psi.size} components, expected prod(fock_dims) = {np.prod(fock_dims)}")
    for k, env in enumerate(envelope):
        if env not in KNOWN_ENVELOPES:
            raise ValueError(f"unknown envelope '{env}' for mode {k} (use {', '.join(KNOWN_ENVELOPES)})")
    if np.any(frequencies <= 0) or np.any(duration <= 0) or np.any(delay < 0):
        raise ValueError("frequencies and durations must be > 0, delays >= 0")

    # Unit polarization vectors and normalized state
    polarization = polarization / np.linalg.norm(polarization, axis=1, keepdims=True)
    psi = psi / np.linalg.norm(psi)

    with open(filename, "wb") as f:
        f.write(MAGIC)
        np.array([n_modes, dim], dtype=np.int32).tofile(f)
        fock_dims.tofile(f)
        for arr in (frequencies, f0, phase, duration, delay):
            arr.tofile(f)
        for env in envelope:
            f.write(env.encode("ascii").ljust(ENVELOPE_BYTES, b"\0"))
        polarization.tofile(f)  # row-major: polarization[k, j]
        psi.tofile(f)
    print(f"Wrote {filename}: {n_modes} modes, dim={dim}, Fock dims {fock_dims.tolist()}, total dimension {psi.size}")


# --- Example ---------------------------------------------------------------------
if __name__ == "__main__":
    dim = 2                                   # must equal DIMENSION of the TDSE run
    fock_dims = [5, 5, 5]
    frequencies = [1.2, 1.5, 0.9]             # a.u.
    f0 = [0.05, 0.055, 0.045]                 # a.u.
    phase = [0.0, 0.0, 0.0]
    duration = [100.0, 100.0, 150.0]          # a.u.
    delay = [0.0, 20.0, 0.0]                  # a.u.
    envelope = ["cos4", "cos4", "cos2"]
    polarization = [[1.0, 0.0],               # mode 0: linear along x
                    [0.0, 1.0],               # mode 1: linear along y
                    [1.0, 1.0j]]              # mode 2: circular in the (x,y) plane (normalized by the writer)

    # Ground state |0,0,0> (other examples: product_state(fock_state(1,5), coherent_state(0.5,5), fock_state(0,5)))
    psi = product_state(fock_state(0, 5), fock_state(0, 5), fock_state(0, 5))

    write_quantum_light("initial_state.bin", fock_dims, frequencies, f0, phase, duration, delay, envelope, polarization, psi)
