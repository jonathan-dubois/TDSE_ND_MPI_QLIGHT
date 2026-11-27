#ifndef PARAMETERS_H
#define PARAMETERS_H

#include <stddef.h>     // For ptrdiff_t
#include <complex.h>    // For double complex
#include <mpi.h>        // For MPI_Comm
#include <stdbool.h>    // For booleans
#include <stdio.h>      // For fopen, fscanf, fprintf, printf, perror, snprintf

/* Constant definitions */
/** Related to the parameters **/
#define MAX_INTEGRATOR_CHAR     10 // Maximum number of characters in the integrator's name
#define MAX_POTENTIAL_CHAR      20 // Maximum number of characters in the potential's name
#define MAX_OUTPUT_FILES_CHAR   30 // Maximum number of characters in the output file's name
#define MAX_OBSERVABLE_CHAR     32 // Maximum number of characters in the observables's name

/** Related to the laser electric field **/
#define MAX_GAUGE_CHAR          10 // Maximum number of characters in the gauge's name
#define MAX_ENVELOPE_CHAR       10 // Maximum number of characters in the envelope's name

/** Reasonable max length for parameter names to be read **/
#define MAX_PARAM_NAME_LEN      128

/** Related to the quantized modes **/
#define MAX_FOCK_DIM            256 // Maximum Fock-space dimension of a quantized mode

/* Data structures used by all files */
typedef struct { // Parameters of the system read out from the file
    /** Parameters related to the global system **/
    int dim; // Dimension of the configuration space
    ptrdiff_t *Nr_global; // Number of grid points along each direction (array of size dim)
    double *dr; // Step size of the grid along each direction (array of size dim)

    /** Initial conditions **/
    int N_states; // Number of states to compute (imaginary time) or to be superposed in the initial condition (real time)
    int *j_states; // Which states from the imaginary-time propagation to superpose in the initial wavefunction (1-indexed)
    double complex *coeffs_states; // Coefficients in the superposition of the initial state

    /** Time-integration parameters **/
    double dt; // Time step of the integration
    double Tintegration; // Duration of the integration
    char integrator[MAX_INTEGRATOR_CHAR]; // Name of the integrator

    /** Output files to be read or written **/
    char output_imag[MAX_OUTPUT_FILES_CHAR]; // Name of the file of the imaginary-time propagation output

    /** Potential energy **/
    char potential[MAX_POTENTIAL_CHAR]; // Name of the potential
    double cap[2]; // Complex absorbing potential: cap[0] strength, cap[1] length

    /** Parameters computed from the options **/
    double *time; // Vector saving the values of time
    ptrdiff_t N_time; // Length of the time vector, i.e. number of integration steps

    /** Parameters for the observables **/
    double dt_save; // The time step at which the observables must be computed
    int N_observables; // Number of observables to compute
    char** observables; // Array of string pointers (char*) for the name of the observables

    /** Parameters related to the calculation of the PMD & PED **/
    double *pr_max; // Maximum momentum coordinates to use and save (array of size dim)
    double R_mask[2]; // Mask for removing the bound states (R_mask[0]=Rmin & R_mask[1]=Rmax)
    int Ne; // Number of energy steps for the PED
    double de; // Energy step for the PED
} Parameters;

typedef struct { // Classical laser modes (c-number fields)
    int N_modes_classical; // Number of classical modes (may be 0)

    /** Parameters read from the file **/
    double *intensity; // Intensity of each pulse (W/cm^2)
    double *lambda; // Wavelength of each pulse (nm), given by LAMBDA or computed from FREQUENCY
    int frequency_given; // 1 if the carriers are given by FREQUENCY (a.u.), 0 if by LAMBDA (nm)
    double *cep; // Carrier-envelope phase of each pulse
    double *ellipticity; // Ellipticity of each pulse
    double *duration; // Duration of each pulse (a.u.)
    double *delay; // Delay of each pulse (a.u.)
    char **envelope; // Envelope of each pulse

    /** Parameters computed from the options **/
    double *frequency; // Angular frequency of each pulse (a.u.), given by FREQUENCY or computed from LAMBDA
    double *amplitude; // Electric-field amplitude of each pulse (a.u.)
} ClassicalField;

typedef struct { // Quantized modes of light (truncated Fock basis), all read from the quantum-light file
    char output_quan_light[MAX_OUTPUT_FILES_CHAR]; // Name of the quantum-light binary file ("none" if not used)
    int N_modes_quantum; // Number of quantized modes (0 if no quantum light)
    int *fock_dims; // Fock-space dimension of each mode (photon numbers 0..fock_dims[k]-1)
    double *frequencies; // Angular frequency of each mode (a.u.)
    double *f0; // Vacuum electric-field amplitude of each mode (a.u.)
    double *phase; // Carrier phase of each mode
    double *duration; // Duration of the envelope of each mode (a.u.)
    double *delay; // Delay of the envelope of each mode (a.u.)
    char **envelope; // Envelope of each mode (same names as for the classical modes)
    double complex *polarization; // Unit polarization vector of each mode: polarization[k*dim+j], j-th component of mode k
    long total_dim; // Total dimension of the Fock space (product of fock_dims)
    double complex *psi; // Initial state of the light (C order: the last mode varies fastest)

    /** Operators and propagator of the photon-space coupling (computed at initialization) **/
    int d_max; // Largest Fock dimension
    double *sqrt_n; // sqrt(n), n=0..d_max-1: matrix elements <n-1|a|n> common to all modes
    long *stride; // Stride of each mode in the flattened Fock space (last mode fastest)
    double complex *er; // Projection eps_k.r on the local grid: er[k*dim_HS+i] (set by Initialize_quantum_coupling in integrators.c)
    double *xq; // Eigenvalues of the truncated a_k+a_k^dagger, xq[k*d_max+j] (both gauges, set by Initialize_quantum_coupling)
    double *Vq; // Its eigenvectors (real orthogonal), Vq[(k*d_max+n)*d_max+j]=<n|x_kj> (both gauges, set by Initialize_quantum_coupling)
    
    /** Pre-calculated coefficients (interaction picture): A_k(t)=Aq_k(t) eps_k a_k + h.c. and E_k(t)=Eq_k(t) eps_k a_k + h.c. **/
    double complex *Aq; // Coefficients of the vector potential (size N_time*s_integrator*N_modes_quantum)
    double complex *Eq; // Coefficients of the electric field (size N_time*s_integrator*N_modes_quantum)
} QuantumLight;

typedef struct { // Light: classical and/or quantized modes
    char gauge[MAX_GAUGE_CHAR]; // Gauge of the light-matter coupling ("length" or "velocity")
    ClassicalField cl; // Classical modes
    QuantumLight q; // Quantized modes

    /** Pre-calculated classical field arrays (sum over the classical modes) **/
    double *E; // Values of the classical electric field used throughout the propagation
    double *A; // Values of the classical vector potential used throughout the propagation
} Field;

/* Function prototype */
/** Utility functions **/
double complex parse_complex(const char* str);
int Expected_arguments(FILE *file_ptr, const char *parameter_name, int expected_number, const char *KnownKeys[], MPI_Comm comm);
int Find_dimension_in_file_MPI(const char* filename, MPI_Comm comm);
void Allocate_dim_arrays(Parameters* P, int dim, MPI_Comm comm);
bool Is_known_key(const char *token, const char **key_list);

/** General parameters read from files **/
void Initialize_parameters_imag(const char* filename, Parameters* P, int argc, char *argv[], MPI_Comm comm);
void Initialize_parameters_real(const char* filename, Parameters* P, Parameters* P_imag, Field* F, int argc, char *argv[], MPI_Comm comm); // Also reads the quantum light if OUTPUT_QUAN_LIGHT is not "none"
void Finalize_parameters(Parameters* P);

/** Laser electric field and vector potential **/
void Field_vectors(const Parameters* P, const Field* F, const double t, double* A, double *E, MPI_Comm comm); // Classical modes
void Quantum_field_coefficients(const Field* F, const double t, double complex *Aq, double complex *Eq, MPI_Comm comm); // Quantized modes
void Finalize_field_vectors(Field* F);

#endif /* PARAMETERS_H */
