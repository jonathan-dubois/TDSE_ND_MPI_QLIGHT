#include "integrators.h"    // To confirm prototypes match definitions
#include <complex.h>        // For cexp, conj
#include <fftw3-mpi.h>      // For fftw_execute, fftw_malloc, fftw_plan, and fftw_complex types
#include <stdlib.h>         // For malloc, free, exit
#include <stdio.h>          // For fprintf, perror
#include <string.h>         // To use strncpy
#include <math.h>           // For exp, sqrt

/*######################################*/
// INITIALIZATION
/*######################################*/
/* Initialize the integrator structure */
void Initialize_integrator(const char* integrator_name, double dt, Integrator* Int, MPI_Comm comm){ // dt step size of the integration
    int j;

    /* Initialization of the integrator coefficients */
    for (j=0;j<2*MAX_INTEGRATOR_STEPS;j++){
        Int->as[j]=0.;
        Int->as_scaled[j]=0.;
    }

    if (strcmp(integrator_name,"Verlet")==0){
        Int->s_integrator=1;
        Int->as[0]=.5;
    }
    else if (strcmp(integrator_name,"BM4")==0){
        Int->s_integrator=6;
        Int->as[0]=.0792036964311957;
        Int->as[1]=.1303114101821663;
        Int->as[2]=.2228614958676077;
        Int->as[3]=-.3667132690474257;
        Int->as[4]=.3246481886897062;
        Int->as[5]=.1096884778767498;
    }
    else if (strcmp(integrator_name,"BM6")==0){
        Int->s_integrator=10;
        Int->as[0]=.050262764400392;
        Int->as[1]=.098553683500650;
        Int->as[2]=.314960616927694;
        Int->as[3]=-.447346482695478;
        Int->as[4]=.492426372489876;
        Int->as[5]=-.425118767797691;
        Int->as[6]=.237063913978122;
        Int->as[7]=.195602488600053;
        Int->as[8]=.346358189850727;
        Int->as[9]=-.362762779254345;
    }
    else if (strcmp(integrator_name,"RKN4")==0){
        Int->s_integrator=6;
        Int->as[0]=.082984406417405;
        Int->as[1]=.162314550766866;
        Int->as[2]=.233995250731502;
        Int->as[3]=.370877414979578;
        Int->as[4]=-.409933719901926;
        Int->as[5]=.059762097006575;
    }
    else{
        printf("\nUnknown integrator: %s\n",integrator_name);
        perror("Error with the integrator name");
        MPI_Abort(comm,1);
    }

    for (j=0;j<Int->s_integrator;j++){Int->as[Int->s_integrator+j]=Int->as[Int->s_integrator-(j+1)];}
    for (j=0;j<2*Int->s_integrator;j++){Int->as_scaled[j]=Int->as[j]*dt;}
    if (Int->s_integrator>MAX_INTEGRATOR_STEPS){
        printf("\nThe integrator steps is too large compared with the limit\n");
        printf("\nChange the value of MAX_INTEGRATOR_STEPS in integrators.c\n");
        perror("Error with the integrator.");
        MPI_Abort(comm,1);
    }
}

/* Initialization of the field vectors at the substep times of the integrator:
       classical modes: F->E[(i*s+j)*dim+k], F->A[(i*s+j)*dim+k]   (time step i, substep j, component k)
       quantized modes: F->q.Eq[(i*s+j)*nq+k], F->q.Aq[(i*s+j)*nq+k] (time step i, substep j, mode k) */
void Initialize_field_vectors(const Parameters* P, Field* F, const Integrator* Int, MPI_Comm comm){
    ptrdiff_t i,ind;
    int j,k,rank;
    double t;
    int s=Int->s_integrator;
    int nq=F->q.N_modes_quantum;
    MPI_Comm_rank(comm,&rank);

    /* Vector potential and electric field of the classical modes */
    F->E=(double*) malloc(P->dim*P->N_time*s*sizeof(double)); // Size N_time*s_integrator because it is accessed at each substep
    F->A=(double*) malloc(P->dim*P->N_time*s*sizeof(double));
    if (F->E==NULL || F->A==NULL){
        if (F->E) free(F->E);
        if (F->A) free(F->A);
        fprintf(stderr, "ERROR: memory allocation failed for F->E or F->A in Initialize_field_vectors.\n");
        perror("malloc");
        MPI_Abort(comm,1);
    }
    for (i=0;i<P->dim*P->N_time*s;i++){
        F->E[i]=0.;
        F->A[i]=0.;
    }
    for (i=0;i<P->N_time;i++){
        t=P->time[i]+Int->as_scaled[0];
        ind=i*P->dim*s;
        for (j=0;j<s;j++){
            Field_vectors(P,F,t,&F->A[ind+j*P->dim],&F->E[ind+j*P->dim],comm); // Initialization of the vectors
            if (j<s-1){t+=Int->as_scaled[2*j+1]+Int->as_scaled[2*j+2];}
        }
    }

    /* Coefficients of the quantized modes at the same times */
    if (nq>0){
        if (F->q.Aq) {free(F->q.Aq); F->q.Aq=NULL;}
        if (F->q.Eq) {free(F->q.Eq); F->q.Eq=NULL;}
        F->q.Aq=(double complex*) malloc((size_t)nq*P->N_time*s*sizeof(double complex));
        F->q.Eq=(double complex*) malloc((size_t)nq*P->N_time*s*sizeof(double complex));
        if (!F->q.Aq || !F->q.Eq){
            fprintf(stderr,"Rank %d ERROR: memory allocation failed for the coefficients of the quantized modes.\n",rank);
            MPI_Abort(comm,1);
        }
        for (i=0;i<P->N_time;i++){
            t=P->time[i]+Int->as_scaled[0];
            ind=i*s*nq;
            for (j=0;j<s;j++){
                Quantum_field_coefficients(F,t,&F->q.Aq[ind+j*nq],&F->q.Eq[ind+j*nq],comm);
                if (j<s-1){t+=Int->as_scaled[2*j+1]+Int->as_scaled[2*j+2];}
            }
        }
    }

    /* Save the fields (rank 0 only) */
    if (rank==0){
        FILE *file_Et=fopen("electric_field.real","w");
        FILE *file_At=fopen("vector_potential.real","w");
        if (!file_Et || !file_At){
            perror("Error opening the files of the vector potential and the laser electric field.");
            MPI_Abort(comm,1);
        }
        for (i=0;i<P->N_time;i++){
            t=P->time[i]+Int->as_scaled[0];
            ind=i*P->dim*s;
            for (j=0;j<s;j++){
                fprintf(file_Et,"%16.15f ",t);
                fprintf(file_At,"%16.15f ",t);
                for (k=0;k<P->dim;k++){
                    fprintf(file_Et,"%16.15f ",F->E[ind+j*P->dim+k]);
                    fprintf(file_At,"%16.15f ",F->A[ind+j*P->dim+k]);
                }
                fprintf(file_Et,"\n");
                fprintf(file_At,"\n");
                if (j<s-1){t+=Int->as_scaled[2*j+1]+Int->as_scaled[2*j+2];}
            }
        }
        fclose(file_Et);
        fclose(file_At);

        /** Quantized modes: t, then Re(Aq_k) Im(Aq_k) Re(Eq_k) Im(Eq_k) for each mode **/
        if (nq>0){
            FILE *file_q=fopen("quantum_field.real","w");
            if (!file_q){
                perror("Error opening the file of the coefficients of the quantized modes.");
                MPI_Abort(comm,1);
            }
            for (i=0;i<P->N_time;i++){
                t=P->time[i]+Int->as_scaled[0];
                ind=i*s*nq;
                for (j=0;j<s;j++){
                    fprintf(file_q,"%16.15f",t);
                    for (k=0;k<nq;k++){
                        double complex a=F->q.Aq[ind+j*nq+k],e=F->q.Eq[ind+j*nq+k];
                        fprintf(file_q," %16.15f %16.15f %16.15f %16.15f",creal(a),cimag(a),creal(e),cimag(e));
                    }
                    fprintf(file_q,"\n");
                    if (j<s-1){t+=Int->as_scaled[2*j+1]+Int->as_scaled[2*j+2];}
                }
            }
            fclose(file_q);
        }
    }
}

/* Eigenvalues w[j] and eigenvectors V[n*d+j] (columns) of the real symmetric matrix A[n*d+m] of size d (A is destroyed),
   by cyclic Jacobi rotations. Returns 0 if converged. Used once per mode at initialization (d <= MAX_FOCK_DIM). */
static int Jacobi_eigen(double *A, const int d, double *w, double *V){
    int converged=0;
    double norm2=0.;
    for (int n=0;n<d;n++){for (int m=0;m<d;m++){V[n*d+m]=(n==m)?1.:0.; norm2+=A[n*d+m]*A[n*d+m];}}
    for (int sweep=0;sweep<100 && !converged;sweep++){
        double off=0.;
        for (int p=0;p<d;p++){for (int q=p+1;q<d;q++){off+=A[p*d+q]*A[p*d+q];}}
        if (off<=1.e-30*norm2){converged=1; break;}
        for (int p=0;p<d-1;p++){
            for (int q=p+1;q<d;q++){
                double apq=A[p*d+q];
                if (apq==0.){continue;}
                double theta=(A[q*d+q]-A[p*d+p])/(2.*apq); // Rotation J (J_pp=J_qq=c, J_pq=s, J_qp=-s) such that (J^T A J)_pq=0
                double t=((theta>=0.)?1.:-1.)/(fabs(theta)+sqrt(theta*theta+1.));
                double c=1./sqrt(t*t+1.),s=t*c;
                for (int r=0;r<d;r++){ // A <- A J
                    double arp=A[r*d+p],arq=A[r*d+q];
                    A[r*d+p]=c*arp-s*arq;
                    A[r*d+q]=s*arp+c*arq;
                }
                for (int r=0;r<d;r++){ // A <- J^T A
                    double apr=A[p*d+r],aqr=A[q*d+r];
                    A[p*d+r]=c*apr-s*aqr;
                    A[q*d+r]=s*apr+c*aqr;
                }
                for (int r=0;r<d;r++){ // V <- V J
                    double vrp=V[r*d+p],vrq=V[r*d+q];
                    V[r*d+p]=c*vrp-s*vrq;
                    V[r*d+q]=s*vrp+c*vrq;
                }
            }
        }
    }
    for (int j=0;j<d;j++){w[j]=A[j*d+j];}
    return !converged;
}

/* Quantized modes on the local grid:
       projection eps_k.r of the polarization of each mode, F->q.er[k*dim_HS+i] (length gauge)
       eigenbasis of the truncated quadrature a_k+a_k^dagger of each mode, F->q.xq and F->q.Vq (both gauges) */
void Initialize_quantum_coupling(Field* F, const int dim, const MeshGrid *grid, MPI_Comm comm){
    QuantumLight *Q=&F->q;
    int nq=Q->N_modes_quantum;
    int rank;
    MPI_Comm_rank(comm,&rank);
    if (nq==0){return;}
    if (Q->er) {free(Q->er); Q->er=NULL;}
    Q->er=(double complex*) malloc((size_t)nq*grid->dim_HS*sizeof(double complex));
    if (!Q->er){
        fprintf(stderr,"Rank %d ERROR: memory allocation failed for the coupling of the quantized modes.\n",rank);
        MPI_Abort(comm,1);
    }
    for (int k=0;k<nq;k++){
        for (ptrdiff_t i=0;i<grid->dim_HS;i++){
            double complex er=0.;
            for (int j=0;j<dim;j++){er+=grid->r[grid->index[j*grid->dim_HS+i]]*Q->polarization[k*dim+j];}
            Q->er[k*grid->dim_HS+i]=er;
        }
    }

    /* Eigenbasis of a_k+a_k^dagger: zero diagonal, <n|.|n+1>=<n+1|.|n>=sqrt(n+1); eigenvalues = roots of the Hermite polynomial H_d(x/sqrt(2)) */
    int dm=Q->d_max;
    if (Q->xq) {free(Q->xq); Q->xq=NULL;}
    if (Q->Vq) {free(Q->Vq); Q->Vq=NULL;}
    Q->xq=(double*) calloc((size_t)nq*dm,sizeof(double));
    Q->Vq=(double*) calloc((size_t)nq*dm*dm,sizeof(double));
    double *M=(double*) malloc((size_t)dm*dm*sizeof(double));
    double *U=(double*) malloc((size_t)dm*dm*sizeof(double));
    double *w=(double*) malloc((size_t)dm*sizeof(double));
    if (!Q->xq || !Q->Vq || !M || !U || !w){
        fprintf(stderr,"Rank %d ERROR: memory allocation failed for the eigenbasis of the quantized modes.\n",rank);
        MPI_Abort(comm,1);
    }
    for (int k=0;k<nq;k++){
        int d=Q->fock_dims[k];
        for (int n=0;n<d*d;n++){M[n]=0.;}
        for (int n=0;n<d-1;n++){M[n*d+n+1]=M[(n+1)*d+n]=Q->sqrt_n[n+1];}
        if (Jacobi_eigen(M,d,w,U)){
            if (rank==0){fprintf(stderr,"ERROR: no convergence of the eigenbasis of a+a^dagger for the quantized mode %d.\n",k);}
            MPI_Abort(comm,1);
        }
        for (int j=0;j<d;j++){
            Q->xq[k*dm+j]=w[j];
            for (int n=0;n<d;n++){Q->Vq[((size_t)k*dm+n)*dm+j]=U[n*d+j];}
        }
    }
    free(M);
    free(U);
    free(w);
}

/*######################################*/
// CHANGE OF REPRESENTATION
/*######################################*/
/* Position -> momentum representation of all the photon components */
void To_momentum_representation(double complex *Psi, const long nt, const MeshGrid *grid){
    double scaling=sqrt(grid->fft_scaling);
    for (long n=0;n<nt;n++){
        double complex *Psi_n=Psi+n*grid->dim_HS;
        for (ptrdiff_t i=0;i<grid->dim_HS;i++){grid->in[i]=Psi_n[i];}
        fftw_execute(grid->plan_forward);
        for (ptrdiff_t i=0;i<grid->dim_HS;i++){Psi_n[i]=grid->out[i]*scaling;}
    }
}

/* Momentum -> position representation of all the photon components */
void To_position_representation(double complex *Psi, const long nt, const MeshGrid *grid){
    double scaling=sqrt(grid->fft_scaling);
    for (long n=0;n<nt;n++){
        double complex *Psi_n=Psi+n*grid->dim_HS;
        for (ptrdiff_t i=0;i<grid->dim_HS;i++){grid->in[i]=Psi_n[i];}
        fftw_execute(grid->plan_backward);
        for (ptrdiff_t i=0;i<grid->dim_HS;i++){Psi_n[i]=grid->out[i]*scaling;}
    }
}

/*######################################*/
// IMAGINARY-TIME PROP
/*######################################*/
void Integration_step_imag(double complex *Psi, const MeshGrid *grid, const Integrator* Int){ // One integration step of imaginary-time step
    ptrdiff_t i;
    int ia;
    double Arg;

    /* Propagation through the split-operator method */
    for (ia=0;ia<Int->s_integrator;ia++){ // chi & chi star applied at each step of the integrator
        // Potential energy
        for(i=0;i<grid->dim_HS;i++){
            Arg=-Int->as_scaled[2*ia]*grid->Vpot[i];
            if (Arg>MAX_EXP_ARG){Arg=MAX_EXP_ARG;}
            grid->in[i]=exp(Arg)*Psi[i];
        }
        fftw_execute(grid->plan_forward);
        // Kinetic energy & Incrementation of time *time+=Int->as_scaled[2*ia]+Int->as_scaled[2*ia+1];
        for(i=0;i<grid->dim_HS;i++){
            Arg=-(Int->as_scaled[2*ia]+Int->as_scaled[2*ia+1])*grid->Kin[i];
            if (Arg>MAX_EXP_ARG){Arg=MAX_EXP_ARG;}
            grid->in[i]=exp(Arg)*grid->out[i];
        }
        fftw_execute(grid->plan_backward);
        // Potential energy
        for(i=0;i<grid->dim_HS;i++){
            Arg=-Int->as_scaled[2*ia+1]*grid->Vpot[i];
            if (Arg>MAX_EXP_ARG){Arg=MAX_EXP_ARG;}
            Psi[i]=exp(Arg)*grid->out[i]*grid->fft_scaling;
        }
    }
}

/*######################################*/
// PHOTON-SPACE BASIS CHANGE (BOTH GAUGES)
/*######################################*/
/* Change of basis of the index of mode k, between the Fock basis and the eigenbasis of the quadrature
       X_k = alpha a_k + alpha^* a_k^dagger = |alpha| R (a_k+a_k^dagger) R^dagger,   R = exp(i theta a^dagger a),   alpha = |alpha| u,  u = e^{-i theta}
   forward  (Fock -> eigenbasis): c_j   = sum_n V_k[n][j] u^n psi_n
   backward (eigenbasis -> Fock): psi_n = u^{-n} sum_j V_k[n][j] c_j
   The phase is the same at all the grid points (er=NULL: u, velocity gauge), or depends on the grid point (u_i = u er_i/|er_i|,
   length gauge with alpha_i = (eps_k.r_i) Eq_k, er_i = eps_k.r_i possibly complex for elliptical polarizations).
   Applied to all the fibers of mode k (photon indices base+n*stride), by chunks of PHOTON_CHUNK grid points
   (X: scratch of 2*d_max*PHOTON_CHUNK, the second half holds the powers of the phase on the chunk) */
static void Photon_basis_change(double complex *Psi, const QuantumLight *Q, const int k, const double complex u, const double complex *er, const int forward, const ptrdiff_t dim_HS, double complex *X){
    int d=Q->fock_dims[k],dm=Q->d_max;
    long s=Q->stride[k],block=s*d;
    const double *V=Q->Vq+(size_t)k*dm*dm; // V[n*dm+j]
    double complex *PH=X+(size_t)dm*PHOTON_CHUNK; // PH[n*PHOTON_CHUNK+ii]: u_i^n (forward) or u_i^{-n} (backward)
    double complex uc=forward?u:conj(u);
    for (ptrdiff_t i0=0;i0<dim_HS;i0+=PHOTON_CHUNK){
        int len=(dim_HS-i0<PHOTON_CHUNK)?(int)(dim_HS-i0):PHOTON_CHUNK;
        for (int ii=0;ii<len;ii++){ // Powers of the phase at each grid point of the chunk (shared by all the fibers)
            double complex ui=uc;
            if (er){
                double complex e=er[i0+ii];
                double ae=cabs(e);
                if (ae>0.){ui*=(forward?e:conj(e))/ae;}
            }
            PH[ii]=1.;
            for (int n=1;n<d;n++){PH[n*PHOTON_CHUNK+ii]=PH[(n-1)*PHOTON_CHUNK+ii]*ui;}
        }
        for (long b0=0;b0<Q->total_dim;b0+=block){
            for (long j0=0;j0<s;j0++){
                long base=b0+j0;
                for (int n=0;n<d;n++){ // Copy of the fiber (times u_i^n in the forward direction)
                    const double complex *v=Psi+(base+n*s)*dim_HS+i0;
                    const double complex *ph=PH+n*PHOTON_CHUNK;
                    double complex *x=X+n*PHOTON_CHUNK;
                    if (forward){for (int ii=0;ii<len;ii++){x[ii]=ph[ii]*v[ii];}}
                    else {for (int ii=0;ii<len;ii++){x[ii]=v[ii];}}
                }
                for (int m=0;m<d;m++){ // Component m of the result
                    double complex *v=Psi+(base+m*s)*dim_HS+i0;
                    for (int ii=0;ii<len;ii++){v[ii]=0.;}
                    for (int n=0;n<d;n++){
                        double w=forward?V[n*dm+m]:V[m*dm+n];
                        const double complex *x=X+n*PHOTON_CHUNK;
                        for (int ii=0;ii<len;ii++){v[ii]+=w*x[ii];}
                    }
                    if (!forward){
                        const double complex *ph=PH+m*PHOTON_CHUNK;
                        for (int ii=0;ii<len;ii++){v[ii]*=ph[ii];}
                    }
                }
            }
        }
    }
}

/*######################################*/
// REAL-TIME PROP - LENGTH GAUGE
/*######################################*/
// One integration step of time step h in length gauge. Psi is in the p-representation (all the photon components).
// Et: classical field at the substeps (Et[ia*dim+j]); Aq_t, Eq_t: coefficients of the quantized modes at the substeps (Aq_t[ia*nq+k], Eq_t[ia*nq+k], unused if nq=0)
// Dimension of the configuration space: dim
// With quantized modes, the position-space factor is applied exactly: at grid point i, the coupling of mode k
//     c_k(i) a_k + c_k(i)^* a_k^dagger,   c_k(i) = (eps_k.r_i) Eq_k(t),
// is a quadrature of the mode, diagonal in the eigenbasis of the truncated a_k+a_k^dagger (eigenvalues |c_k(i)| x_kj) after the phase
// rotation c_k(i)/|c_k(i)|. The modes commute with each other and with the potential, the classical field, the c-number term
// (i/2)[r.A,r.E] and the CAP, so that the whole factor is diagonal in this basis (no splitting error): each
// photon component sees the potential V + r.E_c + sum_k w_k |Aq_k|^2 |eps_k.r|^2 + sum_k |c_k| x_kj.
void Integration_step_length(double complex *Psi, const double *Et, const double complex *Aq_t, const double complex *Eq_t, const int dim, const MeshGrid *grid, const Integrator* Int, const QuantumLight *Q){
    ptrdiff_t i;
    int ia,j,k;
    long n;
    long nt=Q->total_dim;
    int nq=Q->N_modes_quantum;
    double Dq[(nq>0)?nq:1]; // Coefficients w_k |Aq_k(t)|^2 = f0_k^2 f_k(t)^2/w_k of the length-gauge term (i/2)[r.A,r.E]
    double Eamp[(nq>0)?nq:1]; // |Eq_k(t)| of the modes switched on (0 otherwise)
    double xa[(nq>0)?nq:1]; // |Eq_k(t)| x_kj of the current photon component
    double complex *X=NULL; // Scratch of the basis changes
    double *ae=NULL; // |eps_k.r_i| of each mode on the local grid

    if (nq>0){
        X=malloc((size_t)2*Q->d_max*PHOTON_CHUNK*sizeof(double complex));
        ae=malloc((size_t)nq*grid->dim_HS*sizeof(double));
        if (!X || !ae){
            fprintf(stderr,"ERROR: memory allocation failed in Integration_step_length.\n");
            MPI_Abort(MPI_COMM_WORLD,1);
        }
        for (k=0;k<nq;k++){for (i=0;i<grid->dim_HS;i++){ae[k*grid->dim_HS+i]=cabs(Q->er[k*grid->dim_HS+i]);}}
    }

    /* Propagation through the split-operator method */
    for (ia=0;ia<Int->s_integrator;ia++){ // chi & chi star applied at each step of the integrator
        double tau=Int->as_scaled[2*ia]+Int->as_scaled[2*ia+1]; // Duration of the position-space substep

        // Kinetic energy & Incrementation of time *time+=Int->as_scaled[2*ia]; and back to the r-representation
        for (n=0;n<nt;n++){
            double complex *Psi_n=Psi+n*grid->dim_HS;
            for (i=0;i<grid->dim_HS;i++){grid->in[i]=cexp(-I*Int->as_scaled[2*ia]*grid->Kin[i])*Psi_n[i];}
            fftw_execute(grid->plan_backward);
            for (i=0;i<grid->dim_HS;i++){Psi_n[i]=grid->out[i];}
        }

        // Potential energy, classical field, c-number term of the quantized modes and CAP (the same for all the photon components; grid->in used as buffer)
        for (k=0;k<nq;k++){Dq[k]=Q->frequencies[k]*creal(Aq_t[ia*nq+k]*conj(Aq_t[ia*nq+k]));}
        for (i=0;i<grid->dim_HS;i++){
            double Wt=0.;
            for(j=0;j<dim;j++){
                ptrdiff_t absolute_index=grid->index[j*grid->dim_HS+i];
                Wt+=grid->r[absolute_index]*Et[ia*dim+j];
            }
            for (k=0;k<nq;k++){Wt+=Dq[k]*ae[k*grid->dim_HS+i]*ae[k*grid->dim_HS+i];} // (i/2)[r.A,r.E] = sum_k f0_k^2 f_k(t)^2/w_k |eps_k.r|^2 (c-number, from [a,a^dagger]=1)
            double Arg=-tau*grid->Vcap[i];
            if (Arg>MAX_EXP_ARG){Arg=MAX_EXP_ARG;}
            grid->in[i]=cexp(Arg-I*tau*(grid->Vpot[i]+Wt));
        }

        // To the eigenbasis of the quadratures (modes switched on)
        int n_active=0;
        for (k=0;k<nq;k++){
            Eamp[k]=(Q->fock_dims[k]>1)?cabs(Eq_t[ia*nq+k]):0.;
            if (Eamp[k]>0.){
                n_active++;
                Photon_basis_change(Psi,Q,k,Eq_t[ia*nq+k]/Eamp[k],Q->er+(size_t)k*grid->dim_HS,1,grid->dim_HS,X);
            }
        }

        // Diagonal factor of each photon component, including the coupling sum_k |c_k(i)| x_kj
        for (n=0;n<nt;n++){
            double complex *Psi_n=Psi+n*grid->dim_HS;
            if (n_active==0){
                for (i=0;i<grid->dim_HS;i++){Psi_n[i]*=grid->in[i];}
                continue;
            }
            for (k=0;k<nq;k++){xa[k]=(Eamp[k]>0.)?Eamp[k]*Q->xq[k*Q->d_max+(n/Q->stride[k])%Q->fock_dims[k]]:0.;}
            for (i=0;i<grid->dim_HS;i++){
                double Wq=0.;
                for (k=0;k<nq;k++){Wq+=xa[k]*ae[k*grid->dim_HS+i];}
                Psi_n[i]*=grid->in[i]*cexp(-I*tau*Wq);
            }
        }

        // Back to the Fock basis
        for (k=nq-1;k>=0;k--){
            if (Eamp[k]>0.){Photon_basis_change(Psi,Q,k,Eq_t[ia*nq+k]/Eamp[k],Q->er+(size_t)k*grid->dim_HS,0,grid->dim_HS,X);}
        }

        // Back to the p-representation & Kinetic energy & Incrementation of time *time+=Int->as_scaled[2*ia+1];
        for (n=0;n<nt;n++){
            double complex *Psi_n=Psi+n*grid->dim_HS;
            for (i=0;i<grid->dim_HS;i++){grid->in[i]=Psi_n[i];}
            fftw_execute(grid->plan_forward);
            for (i=0;i<grid->dim_HS;i++){Psi_n[i]=cexp(-I*Int->as_scaled[2*ia+1]*grid->Kin[i])*grid->out[i]*grid->fft_scaling;}
        }
    }
    free(X);
    free(ae);
}

/*######################################*/
// REAL-TIME PROP - VELOCITY GAUGE
/*######################################*/
// One integration step of time step h in velocity gauge. Psi is in the r-representation (all the photon components).
// At: classical vector potential at the substeps (At[ia*dim+j]); Aq_t: coefficients of the quantized modes at the substeps (Aq_t[ia*nq+k], unused if nq=0)
// Dimension of the configuration space: dim
// With quantized modes, the kinetic factor exp[-i tau (p+A_c+A_q)^2/2] is applied exactly: with real polarizations, the components of
// A_q=sum_k eps_k X_k commute with each other and with p, so it is diagonal in the eigenbasis of the quadratures X_k (eigenvalues
// |alpha_k| x_kj), where each photon component sees the classical vector potential A_c+sum_k eps_k |alpha_k| x_kj. This includes
// A_q.(p+A_c) and A_q^2/2 without splitting error.
void Integration_step_velocity(double complex *Psi, const double *At, const double complex *Aq_t, const int dim, const MeshGrid *grid, const Integrator* Int, const QuantumLight *Q){
    ptrdiff_t i;
    int ia,j;
    double Arg;
    long nt=Q->total_dim;
    int nq=Q->N_modes_quantum;

    if (nq>0){ // Quantized modes: all the photon components together
        double *B=malloc((size_t)nt*dim*sizeof(double)); // Vector potential seen by each photon component of the eigenbasis
        double complex *X=malloc((size_t)2*Q->d_max*PHOTON_CHUNK*sizeof(double complex));
        int active[nq];
        if (!B || !X){
            fprintf(stderr,"ERROR: memory allocation failed in Integration_step_velocity.\n");
            MPI_Abort(MPI_COMM_WORLD,1);
        }
        for (ia=0;ia<Int->s_integrator;ia++){ // chi & chi star applied at each step of the integrator
            double tau=Int->as_scaled[2*ia]+Int->as_scaled[2*ia+1];

            // Potential energy & Incrementation of time *time+=Int->as_scaled[2*ia]; and to the p-representation (not normalized)
            for (long n=0;n<nt;n++){
                double complex *Psi_n=Psi+n*grid->dim_HS;
                for(i=0;i<grid->dim_HS;i++){
                    Arg=-Int->as_scaled[2*ia]*grid->Vcap[i];
                    if (Arg>MAX_EXP_ARG){Arg=MAX_EXP_ARG;}
                    grid->in[i]=cexp(Arg-I*Int->as_scaled[2*ia]*grid->Vpot[i])*Psi_n[i];
                }
                fftw_execute(grid->plan_forward);
                for (i=0;i<grid->dim_HS;i++){Psi_n[i]=grid->out[i];}
            }

            // To the eigenbasis of the quadratures (modes switched on), and vector potential of each photon component
            for (long n=0;n<nt;n++){for (j=0;j<dim;j++){B[n*dim+j]=At[ia*dim+j];}}
            for (int k=0;k<nq;k++){
                double amp=cabs(Aq_t[ia*nq+k]);
                active[k]=(Q->fock_dims[k]>1 && amp>0.);
                if (!active[k]){continue;}
                Photon_basis_change(Psi,Q,k,Aq_t[ia*nq+k]/amp,NULL,1,grid->dim_HS,X);
                for (long n=0;n<nt;n++){
                    double xa=amp*Q->xq[k*Q->d_max+(n/Q->stride[k])%Q->fock_dims[k]];
                    for (j=0;j<dim;j++){B[n*dim+j]+=creal(Q->polarization[k*dim+j])*xa;}
                }
            }

            // Kinetic energy (p+B_n)^2/2 of each photon component
            for (long n=0;n<nt;n++){
                double complex *Psi_n=Psi+n*grid->dim_HS;
                const double *Bn=B+n*dim;
                for(i=0;i<grid->dim_HS;i++){
                    double Wt=0.;
                    for(j=0;j<dim;j++){
                        ptrdiff_t absolute_index=grid->index[j*grid->dim_HS+i];
                        Wt+=(grid->pr[absolute_index]+.5*Bn[j])*Bn[j];
                    }
                    Psi_n[i]*=cexp(-I*tau*(grid->Kin[i]+Wt));
                }
            }

            // Back to the Fock basis
            for (int k=nq-1;k>=0;k--){
                if (active[k]){Photon_basis_change(Psi,Q,k,Aq_t[ia*nq+k]/cabs(Aq_t[ia*nq+k]),NULL,0,grid->dim_HS,X);}
            }

            // Back to the r-representation & Potential energy & Incrementation of time *time+=Int->as_scaled[2*ia+1];
            for (long n=0;n<nt;n++){
                double complex *Psi_n=Psi+n*grid->dim_HS;
                for (i=0;i<grid->dim_HS;i++){grid->in[i]=Psi_n[i];}
                fftw_execute(grid->plan_backward);
                for(i=0;i<grid->dim_HS;i++){
                    Arg=-Int->as_scaled[2*ia+1]*grid->Vcap[i];
                    if (Arg>MAX_EXP_ARG){Arg=MAX_EXP_ARG;}
                    Psi_n[i]=cexp(Arg-I*Int->as_scaled[2*ia+1]*grid->Vpot[i])*grid->out[i]*grid->fft_scaling;
                }
            }
        }
        free(B);
        free(X);
        return;
    }

    for (long n=0;n<nt;n++){ // Classical modes only: the photon components (nt=1) are propagated independently
        double complex *Psi_n=Psi+n*grid->dim_HS;

        /* Propagation through the split-operator method */
        for (ia=0;ia<Int->s_integrator;ia++){ // chi & chi star applied at each step of the integrator
            // Potential energy & Incrementation of time *time+=Int->as_scaled[2*ia];
            for(i=0;i<grid->dim_HS;i++){
                Arg=-Int->as_scaled[2*ia]*grid->Vcap[i];
                if (Arg>MAX_EXP_ARG){Arg=MAX_EXP_ARG;}
                grid->in[i]=cexp(Arg-I*Int->as_scaled[2*ia]*grid->Vpot[i])*Psi_n[i];
            }
            fftw_execute(grid->plan_forward);
            // Kinetic energy
            for(i=0;i<grid->dim_HS;i++){
                double Wt=0.;
                for(j=0;j<dim;j++){
                    ptrdiff_t absolute_index=grid->index[j*grid->dim_HS+i];
                    Wt+=(grid->pr[absolute_index]+.5*At[ia*dim+j])*At[ia*dim+j];
                }
                grid->in[i]=cexp(-I*(Int->as_scaled[2*ia]+Int->as_scaled[2*ia+1])*(grid->Kin[i]+Wt))*grid->out[i];
            }
            fftw_execute(grid->plan_backward);
            // Potential energy & Incrementation of time *time+=Int->as_scaled[2*ia+1];
            for(i=0;i<grid->dim_HS;i++){
                Arg=-Int->as_scaled[2*ia+1]*grid->Vcap[i];
                if (Arg>MAX_EXP_ARG){Arg=MAX_EXP_ARG;}
                Psi_n[i]=cexp(Arg-I*Int->as_scaled[2*ia+1]*grid->Vpot[i])*grid->out[i]*grid->fft_scaling;
            }
        }
    }
}

/*######################################*/
// FINALIZATION
/*######################################*/
void Finalize_integrator(Integrator* Int){
    if (Int==NULL) {return;} // Check if Int is allocated
}
