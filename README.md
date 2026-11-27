# QuantumND: Parallel Attosecond Quantum Dynamics Solver

README.md
Version: v1.0 
Author: Jonathan DUBOIS

Copyright (C) 2025 Jonathan Dubois
 
Paris, December 11, 2025.
 
Contact information:
Jonathan DUBOIS
Laboratoire de Chimie Physique-Matière et Rayonnement (LCPMR) UMR7614
Sorbonne Université
4 place Jussieu
75252 Paris, France
E-mail: jonathan.dubois@cnrs.fr

This project is open-source. Feel free to submit pull requests or open issues on GitHub.
This project benefited from collaborative development and debugging sessions with Google Gemini 2.5 Flash, and from code review, development of the quantum-light extension and debugging sessions with Claude (Anthropic).

## Project Overview ====================================

QuantumND is a highly efficient, parallel C program designed to solve the time-dependent Schrödinger equation (TDSE) for a quantum system in N spatial dimensions (ND) subject to external fields (e.g., perturbative electric fields, strong laser pulses).
The field can be classical (c-number laser pulses), quantized (few-photon modes in a truncated Fock basis), or both at the same time, e.g. a classical IR pulse together with quantized harmonic modes.
The code leverages MPI (Message Passing Interface) for distributing the computational grid and FFTW (Fastest Fourier Transform in the West) for efficient propagation in both position and momentum spaces. It also utilizes shared-memory parallelism via OpenMP for optimizing local computations.

The computation is done in two stages:
1) QuantumND_imag computes the initial states as eigenstates of the Hamiltonian by imaginary-time propagation. It is run once.
2) QuantumND_real propagates a superposition of these eigenstates in the field. The output of stage 1 can be reused by as many real-time runs as needed.

## Features ============================================

- Parallel Execution: Hybrid parallelization using MPI (domain decomposition) and OpenMP (local threading).
- Multi-Dimensional: Supports N-dimensional grids.
- High-order symplectic integrators (Verlet, BM4, BM6, RKN4)
- Arbitrary potential (Ne_2D, H_1D, H_2D, H_3D,...)
- Multiple eigenstates via Gram-Schmidt orthonormalization
- Multi-Mode Fields: Handles arbitrary configurations of multiple classical laser modes, each with independent parameters (Intensity, Wavelength, Phase, etc.).
- Quantized Light: Few-photon quantized modes (truncated Fock basis), with arbitrary initial states (Fock, coherent, entangled multimode states, ...), envelopes and polarizations, alone or together with classical modes (velocity or length gauge).
- Exact quantized-mode coupling: In both gauges, the light-matter coupling of the quantized modes is applied exactly in the eigenbasis of their quadratures (truncated a_k + a_k^dagger), which preserves the order of the split-operator integrators.
- Observables per subsystem: Electron observables are traced over the light, and light observables (photon number of each mode) are traced over the electron.
- Robust I/O: Uses high-speed binary file format for wavefunction output (PMD) and complex ASCII/binary structures for configuration.
- Flexible Configuration: Parameters can be set via input files (params.imag, params.real), checked at reading time, and overridden via command-line arguments. An optional Python front end generates and checks the input files.

## Compilation and Setup ===============================

Prerequisites:
- C Compiler (e.g., GCC/Clang), C99 or later (the Makefile uses -std=gnu11)
- MPI Library (e.g., Open MPI, MPICH)
- FFTW Library (Parallel MPI-enabled version required)
- OpenMP (usually bundled with the compiler)
- Python 3 with numpy (only to generate the quantum-light file and to use the optional Python front end)

### Example compilation command 

Adjust flags and paths as necessary for your system in the Makefile:

```
CFLAGS = -Wall -O3 -march=native -ffast-math -std=gnu11 -fopenmp -c 
LDFLAGS = -fopenmp -lfftw3_mpi -lfftw3 -lfftw3_threads -lpthread -lm
MPI_INC = -I/opt/homebrew/opt/fftw/include
MPI_LIB = -L/opt/homebrew/opt/fftw/lib
```

These are the typical flags and paths on macOS for FFTW installed with homebrew.

On a cluster where FFTW is installed by hand (e.g., in /home/user/fftw), set MPI_INC = -I/home/user/fftw/include and MPI_LIB = -L/home/user/fftw/lib. If the executable cannot find the FFTW shared libraries at run time, add -Wl,-rpath,/home/user/fftw/lib to LDFLAGS (or add this directory to LD_LIBRARY_PATH).

For debugging, compile with -g -O0 -fsanitize=address -fsanitize=undefined -fno-omit-frame-pointer (in CFLAGS and LDFLAGS) instead of the optimization flags.

Then run:

>> make 

### Execution
The program is designed to be executed using mpirun to manage the distributed ranks and OMP_NUM_THREADS to manage local threads.

1) Basic Execution (Using Default Parameters)
Execute the program using the parameters defined entirely within the configuration files (params.imag and params.real).

>> OMP_NUM_THREADS=2 mpirun -np 4 ./QuantumND_imag params.imag
>> OMP_NUM_THREADS=2 mpirun -np 4 ./QuantumND_real params.real

The number of MPI ranks should divide NR along the first dimension.

2) Parameter Overrides (Recommended for Sweeps)
Individual parameters can be overridden directly from the command line. This is crucial for running automated parameter sweeps (e.g., via cluster job scripts).

Syntax: KEY VALUE [KEY VALUE]...

Keys that can be overridden:
- QuantumND_imag: DT, TINTEGRATION, OUTPUT_IMAG
- QuantumND_real: DT, TINTEGRATION, NE, DE, OUTPUT_QUAN_LIGHT, and INTENSITY, ELLIPTICITY, LAMBDA or FREQUENCY (the one used in params.real), CEP, DELAY, DURATION of the first classical mode (mode 0)

An unknown key, or a key without a value, stops the program with an error message.

Example: Run with 8 MPI ranks, 2 OpenMP threads, overriding the CEP and Intensity of the first mode (only mode 0 can be overridden).

>> OMP_NUM_THREADS=2 mpirun -np 8 ./QuantumND_real params.real CEP 0.5 INTENSITY 1.0e14

## Configuration file ==================================
The input files define the grid structure, time integration, field and observables. Each line contains a key followed by its value(s).
The files are checked when they are read: an unknown key, a wrong number of values, or an invalid value (e.g., NR not a power of 2, unknown GAUGE, ENVELOPE or POTENTIAL, J_STATES outside the computed states, negative DELAY) stops the program with an explicit error message.

### Parameters of the imaginary-time propagation (params.imag):

All the parameters have default values, except the dimension (DIMENSION). It must be specified in params.imag and passed at the execution.

```
Parameter       Type            Required count  Example         Default values  Description
OUTPUT_IMAG     String          1               output.imag     output.imag     % specifies the name of the output file in which the results are saved (at most 29 characters)
DIMENSION       Integer         1               2               [NO DEFAULT]    % dimension of the configuration space (1D, 2D, ...). The dimension should be compatible with the number of NR and DR.
N_STATES        Integer         1               4               1               % number of states to compute in the imaginary-time propagation
POTENTIAL       String          1               Ne_2D           H_3D            % name of the potential used. Already some are implemented (H_1D, H_2D, H_3D, Ne_2D, Ne_short_2D, Ar_2D, Kr_2D, Xe_2D)
DR              Double          DIMENSION       0.2     0.2     0.1             % step size in all directions (as many numbers as the value of DIMENSION). Also used by the real-time propagation
NR              Long Integer    DIMENSION       512     512     256             % number of grid points in all directions (powers of 2, as many numbers as the value of DIMENSION)
INTEGRATOR      String          1               BM4             BM4             % integrator for the imaginary-time propagation. Already some are implemented (Verlet, BM4, BM6, RKN4)
DT              Double          1               0.1             0.1             % step size of the imaginary-time propagation
TINTEGRATION    Double          1               1.0e2           100.0           % integration time of the imaginary-time propagation
```

### Parameters of the real-time propagation (params.real):

All the parameters have default values, except the output file of the imaginary-time propagation (OUTPUT_IMAG). The dimension, the grid step DR and the potential are read from OUTPUT_IMAG.
The sizes N_STATES, N_MODES_CLASSICAL and N_OBSERVABLES are optional: they are inferred from the number of values of J_STATES/COEFFS_STATES, of the classical-mode keys (INTENSITY, LAMBDA or FREQUENCY, ...) and of OBSERVABLES. If they are given, they must agree with these lists. The lists of the classical modes that are given must all have the same length; the missing ones take their default values.
The carriers of the classical modes are given either by their wavelengths (LAMBDA, in nm) or by their angular frequencies (FREQUENCY, in a.u.), not both.
Note that by default there is no observable and no classical mode. Without classical mode and without quantum light, the propagation is field-free (a warning is printed).

```
Parameter          Type            Required count     Example                 Default values  Description
OUTPUT_IMAG        String          1                  output.imag             [NO DEFAULT]    % specifies the name of the output file of the imaginary-time propagation to read (at most 29 characters)
OUTPUT_QUAN_LIGHT  String          1                  initial_state.bin       none            % binary file of the quantized modes (see "Quantum light"); none: no quantized mode
NR                 Long Integer    DIMENSION          4096    4096            256             % number of grid points in all directions (powers of 2, as many numbers as the value of DIMENSION and larger than NR of the imaginary-time propagation)
N_STATES           Integer         1                  2                       1               % (optional) number of states to consider in the superposition for the initial wave function
J_STATES           Integer         N_STATES           2       3               1               % indices of the states to consider from the states of the imaginary-time propagation (1 to N_STATES of OUTPUT_IMAG)
COEFFS_STATES      Double Complex  N_STATES           1.0     1.0j            1.0             % coefficients of the states (in the form a+bj, a+bi, bj, a; e.g. 1e+3-2j); they are normalized by the code
CAP                Double          2                  0.1     20.0            0.0     0.0     % strength a and width R of the complex absorbing potential -I*a*(|x_j|-L_j)^2 for |x_j|>L_j, with L_j=NR_j*DR_j/2-R in each direction
GAUGE              String          1                  length                  velocity        % gauge in which the calculations are performed (length or velocity; velocity recommended with quantized modes)
N_MODES_CLASSICAL  Integer         1                  2                       0               % (optional) number of classical field modes (N_MODES has been renamed N_MODES_CLASSICAL)
INTENSITY          Double          N_MODES_CLASSICAL  1.0e14  1.0e13          1.0e14          % intensity of the laser electric field (W/cm^2)
LAMBDA             Double          N_MODES_CLASSICAL  800.0   400.0           800.0           % wavelength of the laser electric field (nm), or give FREQUENCY
FREQUENCY          Double          N_MODES_CLASSICAL  0.057   1.0817          (from LAMBDA)   % angular frequency of the laser electric field (a.u.), or give LAMBDA
ELLIPTICITY        Double          N_MODES_CLASSICAL  1.0     0.0             1.0             % ellipticity of the laser electric field
CEP                Double          N_MODES_CLASSICAL  0.0     0.0             0.0             % carrier-envelope phase of the laser electric field
DELAY              Double          N_MODES_CLASSICAL  0.0     100.0           0.0             % delay of the laser electric field (must be positive)
ENVELOPE           String          N_MODES_CLASSICAL  cos4    cos4            cos4            % envelope of the laser electric field (constant, trapz, cos2, cos4)
DURATION           Double          N_MODES_CLASSICAL  100.0   150.0           220.638         % duration of the laser electric field (a.u.)
INTEGRATOR         String          1                  BM4                     BM4             % integrator for the real-time propagation (Verlet, BM4, BM6, RKN4)
DT                 Double          1                  0.1                     0.1             % step size of the real-time propagation
TINTEGRATION       Double          1                  200.0                   220.638         % integration time of the real-time propagation (at least DT)
DT_SAVE            Double          1                  0.1                     1.0             % time step at which the time-dependent observables are computed
N_OBSERVABLES      Integer         1                  2                       0               % (optional) number of observables
OBSERVABLES        String          N_OBSERVABLES      PED     PMD             (none)          % observables (norm, energy, dipole_r, dipole_v, Lz, photon_number, PMD, PED, wavefunction)
P_MAX              Double          DIMENSION          2.0     2.0             1.0             % maximum momentum in the calculation of the PED and PMD
R_MASK             Double          2                  20.0    30.0            20.0    30.0    % start and end radii of the mask function for the calculation of the PMD (Rmin and Rmax)
DE                 Double          1                  0.01                    0.01            % energy step for the energy grid in the PED (also the width of its Gaussian smoothing)
NE                 Integer         1                  100                     100             % number of points in the energy grid
```

Observables:
- Time-dependent (observables.real, every DT_SAVE): norm, energy (electron Hamiltonian), dipole_r, dipole_v, Lz (2D and more) are traced over the light: <O>=sum_n <Psi_n|O|Psi_n>. They are not normalized (they include the losses due to the CAP).
- photon_number (quantized modes only): mean <n_k> and variance <n_k^2>-<n_k>^2 of the photon number of each mode k, traced over the electron and normalized by the norm remaining on the grid.
- At the end of the propagation: PMD and PED (summed over the photon states) and wavefunction.

## Quantum light =======================================

### Model

The quantized modes k are described in the interaction picture with respect to sum_k w_k a_k^dagger a_k, in a truncated Fock basis (photon numbers 0 to FOCK_DIM_k-1). Each mode has its own frequency w_k, vacuum field amplitude f0_k, polarization vector eps_k, envelope f_k(t), duration, delay and phase phi_k (w_k and f0_k in a.u. in the file; the Python front end also accepts a wavelength in nm and an intensity per photon in W/cm^2):

```
A_k(t) = (f0_k/w_k) f_k(t-delay_k) [eps_k a_k exp(-i(w_k (t-delay_k)+phi_k)) + h.c.]
E_k(t) = -dA_k/dt
```

This is the same convention as for the classical modes: a coherent state |alpha> (alpha real) of a linearly polarized mode gives <A_k> = (F0/w_k) f_k cos(w_k (t-delay_k)+phi_k) and <E_k> = -d<A_k>/dt, with F0 = 2 f0_k alpha.

Velocity gauge (recommended for the quantized modes, GAUGE velocity): the Hamiltonian is (p + A_c(t) + A_q(t))^2/2 + V(r), with A_q(t) = sum_k eps_k [Aq_k(t) a_k + h.c.]. For real (linear) polarizations, the components of A_q commute with each other and with p, so the kinetic factor exp[-i tau (p + A_c + A_q)^2/2] is applied exactly at each substep: the index of each mode is transformed to the eigenbasis of the quadrature Aq_k a_k + h.c. (eigenvectors of the truncated a_k + a_k^dagger, computed once at initialization), where each photon component sees the classical vector potential A_c + sum_k eps_k |Aq_k| x_kj, and transformed back. This includes A_q.p and A_q^2/2 without splitting error. The coupling A_q.p stays small far from the core, so small Fock spaces are enough. Complex (elliptical) polarizations of the quantized modes are rejected in this gauge.

Length gauge (GAUGE length): the coupling is r.E_k(t) + sum_k f0_k^2 f_k(t)^2/w_k |eps_k.r|^2. The second term, a c-number for the light that comes from the commutator [a_k, a_k^dagger] in the gauge transformation, is required for the equivalence with the velocity gauge (without it, the vacuum fluctuations of the modes act on the electron like an inverted parabola). In this gauge the photon state of an electron at distance r is displaced by |eps_k.r| f0_k f_k/w_k, so the Fock spaces must be large when the electron goes far from the core: prefer the velocity gauge. At each grid point r, the coupling c_k(r) a_k + h.c. of mode k, with c_k(r) = (eps_k.r) Eq_k(t), is a quadrature of the mode: at each position-space substep, the index of each mode is transformed to the eigenbasis of the truncated a_k + a_k^dagger (the same as in the velocity gauge) after the phase rotation c_k(r)/|c_k(r)|. The modes commute with each other and with the potential, the classical field, the c-number term and the CAP, so the whole position-space factor is diagonal in this basis, where each photon component sees the additional potential sum_k |c_k(r)| x_kj, and is applied exactly (no splitting error, the order of the integrator is preserved) before transforming back. Complex (elliptical) polarizations are allowed in this gauge (the phase rotation then depends on r).

The wave function is Psi_tot[n][i], where n is the index of the Fock state of the light (C order over the modes: the last mode varies fastest) and i the grid index. Its size is prod_k(FOCK_DIM_k) times the size of the grid. The initial state is the product of the electron state (J_STATES, COEFFS_STATES) and of the state of the light given in the quantum-light file.

The quantized modes are implemented in both gauges (velocity: real polarizations only). At most 16 modes, each with FOCK_DIM at most 256. In the velocity gauge, the velocity-dependent observables (dipole_v, Lz) use the classical vector potential only.

### Quantum-light file (OUTPUT_QUAN_LIGHT)

All the properties of the quantized modes are in this binary file (none in params.real), so that their number always matches. It is generated with generate_quantum_light.py (format version 3):

```
char[8]     "QLIGHTv3"                 format tag
int32       n_modes                    number of quantized modes
int32       dim                        number of components of the polarization vectors (must equal DIMENSION)
int32       fock_dims[n_modes]         Fock-space dimension of each mode
float64     frequencies[n_modes]       angular frequency of each mode (a.u.)
float64     f0[n_modes]                vacuum electric-field amplitude of each mode (a.u.)
float64     phase[n_modes]             carrier phase of each mode
float64     duration[n_modes]          duration of the envelope of each mode (a.u.)
float64     delay[n_modes]             delay of the envelope of each mode (a.u.)
char[16]    envelope[n_modes]          envelope of each mode (constant, trapz, cos2, cos4)
complex128  polarization[n_modes*dim]  polarization vector of each mode
complex128  psi[prod(fock_dims)]       initial state of the light (C order: the last mode varies fastest)
```

The file is checked when it is read (format tag, dimensions, file size, frequencies, envelopes, delays). The polarization vectors and the state are normalized (with a warning if they were not).

generate_quantum_light.py provides fock_state(n, d), coherent_state(alpha, d) (with a warning on the truncation loss), product_state(...) (np.kron, in the C order of the code) and write_quantum_light(...).

## Python front end (optional) =========================

The input files can also be generated from Python run files, with src/quantumnd.py and src/generate_quantum_light.py. The C code is unchanged and still checks the files it reads.

```
ND Q-Light/
├── Makefile
├── QuantumND_imag, QuantumND_real     (executables)
├── run_imag.py                        (run file of the imaginary-time stage)
├── run_rabbit.py                      (run file of a real-time stage)
├── examples/
│   ├── 1D_quantum_RABBIT/             (run_imag.py, run_real.py, run.sh)
│   └── 2D_circular_field/             (run_imag.py, run_real.py, run.sh)
└── src/
    ├── *.c, *.h                       (C sources)
    ├── quantumnd.py                   (front end: parameter classes, checks, writing)
    └── generate_quantum_light.py      (Fock states and quantum-light writer)
```

Each section of parameters is a typed class (System, Imag, Real, ClassicalMode, QuantumMode, Light), so that editors complete the parameter names and show their allowed values, and typos are detected before running.
The classical and quantized modes accept the same units, with the conversion constants of parameters.c (w[a.u.] = 45.5637639947958/lambda[nm], F0[a.u.] = 5.33803e-9 sqrt(I[W/cm^2])):
- carrier: wavelength (nm) or frequency (a.u.), one of them (ClassicalMode: 800 nm if none is given);
- strength: ClassicalMode intensity (W/cm^2) or amplitude (a.u.) (1e14 W/cm^2 if none is given); QuantumMode f0 (a.u.) or intensity_per_photon (W/cm^2), the intensity of a coherent state with <n>=1, i.e. F0 = 2 f0.



```
from quantumnd import Run, System, Imag, Real, QuantumMode, Light

Run(system=System(dimension=1, potential="H_1D", dr=0.2),
    imag=Imag(nr=2048, n_states=3, t_integration=200.)).write_imag()             # params.imag (once)

Run(real=Real(nr=16384, states=[1], cap=[0.1, 20.], t_integration=1000., observables=["norm", "photon_number", "PED"]),
    light=Light(modes=[QuantumMode(fock_dim=4, frequency=0.0569, intensity_per_photon=1e12, polarization=[1.]), ...], state=psi),
    imag_output="output.imag").write_real()                                         # params.real (as many as needed)
```

- python3 src/quantumnd.py lists every parameter with its default and allowed values (also help(Real) in Python or Real? in Jupyter).
- python3 src/quantumnd.py --template [imag|real] > my_run.py writes a fully commented run file to start from.
- All the errors are reported at once, and nothing is written if there is one. The real-time stage is checked against the header of the existing OUTPUT_IMAG (dimension, DR, NR, number of states, potential), which is not repeated in the real-time run file.
- write_real("dir/params.real") writes a run in its own directory (with its quantum-light file), e.g. for a scan; imag_output is then the path seen from that directory (e.g. ../output.imag).

Workflow:

>> python3 run_imag.py
>> OMP_NUM_THREADS=2 mpirun -np 4 ./QuantumND_imag params.imag
>> python3 run_rabbit.py
>> OMP_NUM_THREADS=2 mpirun -np 4 ./QuantumND_real params.real

### Examples

Each example has its run files (run_imag.py, run_real.py) and run.sh, which runs the whole workflow (bash run.sh; EXE: directory of the executables, default the root of the repository; NP: MPI ranks; OMP_NUM_THREADS):
- examples/1D_quantum_RABBIT: RABBIT with three quantized modes (infrared, H19, H21, velocity gauge) in a squeezed infrared and entangled harmonics, for which all the mean fields vanish but the sideband oscillates. Scan of the infrared phase, one run per phase in data/params_0_j (listed in data/grid_values.dat), the layout read by Build_single_file_PED.m and delay_RABBIT_trace.m.
- examples/2D_circular_field: attoclock-like ionization of the 2D hydrogen by a circularly polarized few-cycle pulse at 800 nm (classical mode, ELLIPTICITY 1): PMD, PED and Lz.

## Output Files ========================================

The programs generates highly efficient binary output files for the wavefunctions and photoelectron momentum distribution (PMD). The headers can be read by humans.

### Output file for the imaginary-time propagation:

output.imag: Contains the essential parameters of the imaginary-time propagation, the potential, the energies of the converged states and the error on the energy.

### Output file for the real-time propagation:

electric_field.real: Contains the classical electric field as a function of time used for the calculation.
vector_potential.real: Contains the classical vector potential as a function of time used for the calculation.
quantum_field.real: If quantized modes are present. Contains, as a function of time, the coefficients of A_k(t) and E_k(t) of each quantized mode (real and imaginary parts).
observables.real: Contains the time-dependent observables and time. The first line labels each column (e.g., time norm dipole_r n_mean[0] n_var[0] ...).
PMD.real: If "PMD" is an observable. Momentum density summed over the photon states; the phase column is the phase of the wave function without quantized modes, and 0 with them.
PED.real: If "PED" is an observable. Summed over the photon states.
wavefunction.real: If "wavefunction" is an observable. With quantized modes, all the photon components are written one after the other, and the header contains the line N_PHOTON_STATES.

### Read the output files from Matlab codes:
Matlab codes are also available in order to read the eigenstates ("read_data_imag.m"), the wavefunction ("read_wavefunction.m") and the PMD ("read_PMD.m").
With quantized modes, read_wavefunction.m must account for the N_PHOTON_STATES line and the photon components.
