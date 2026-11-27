#ifndef INTEGRATORS_H
#define INTEGRATORS_H

#include <stddef.h>         // For ptrdiff_t (used in function prototypes).
#include <complex.h>        // For double complex (used in function prototypes).
#include <mpi.h>            // For MPI_Comm
#include "parameters.h"     // For the Parameters, Field and QuantumLight structs.
#include "meshgrid.h"       // For the MeshGrid struct.

/* Constant definitions */
#define MAX_EXP_ARG             700.    // Largest argument that can be given in the argument of exp() functions
#define MAX_INTEGRATOR_STEPS    10      // Maximum number of integration steps in the integrator
#define MAX_INTEGRATOR_CHAR     10      // Maximum number of characters in the integrator's name
#define PHOTON_CHUNK            1024    // Number of grid points treated together in the photon-space basis changes (scratch arrays stay in cache)

/* Data structures used by all files */
typedef struct { // Parameters of the integrator
    int s_integrator; // Integrator steps (the number of coefficients is 2*s_integrator)
    double as[2*MAX_INTEGRATOR_STEPS]; // Coefficients of the integrator
    double as_scaled[2*MAX_INTEGRATOR_STEPS]; // Coefficients of the integrator
} Integrator;

/* Layout of the wave function with quantized modes (nt=F->q.total_dim, nt=1 without quantized modes):
   Psi_tot[n][i] stored contiguously, Psi+n*grid->dim_HS is the grid array of the photon component n (C order over the modes) */

/* Function prototype */
/** Initialization **/
void Initialize_integrator(const char* integrator_name, double dt, Integrator* Int, MPI_Comm comm);
void Initialize_field_vectors(const Parameters* P, Field* F, const Integrator* Int, MPI_Comm comm); // Classical E, A and quantum Aq, Eq at the substep times of the integrator
void Initialize_quantum_coupling(Field* F, const int dim, const MeshGrid *grid, MPI_Comm comm); // eps_k.r on the local grid (after Initialize_meshgrid)

/** Integration steps **/
void Integration_step_imag(double complex *Psi, const MeshGrid *grid, const Integrator* Int);
void Integration_step_length(double complex *Psi, const double *Et, const double complex *Aq_t, const double complex *Eq_t, const int dim, const MeshGrid *grid, const Integrator* Int, const QuantumLight *Q);
void Integration_step_velocity(double complex *Psi, const double *At, const double complex *Aq_t, const int dim, const MeshGrid *grid, const Integrator* Int, const QuantumLight *Q);

/** Change of representation of all the photon components (single transform normalized by sqrt(fft_scaling)) **/
void To_momentum_representation(double complex *Psi, const long nt, const MeshGrid *grid);
void To_position_representation(double complex *Psi, const long nt, const MeshGrid *grid);

/** Finalization **/
void Finalize_integrator(Integrator* Int);

#endif /* INTEGRATORS_H */
