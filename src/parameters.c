#include "parameters.h"     // To confirm prototypes match definitions
#include <complex.h>        // For cabs, creal, cimag
#include <stdlib.h>         // For malloc, calloc, free, atof, atoi, strtod
#include <string.h>         // For strcmp, strncpy, memset, memcmp
#include <math.h>           // For sqrt, fabs, sin, cos, pow, M_PI, isfinite
#include <stdint.h>         // For int32_t (fixed-width types of the quantum-light binary file)
#include <limits.h>         // For INT_MAX

#define MAX_QUANTUM_MODES 16 // Maximum number of quantized modes accepted in the quantum-light file
#define QL_ENVELOPE_BYTES 16 // Width of an envelope name in the quantum-light file (null-padded ASCII)

/*######################################*/
// 1. LIST OF AVAILABLE PARAMETERS
/*######################################*/
/* Known keys of params.imag */
static const char *KnownKeys_imag[]={
    "OUTPUT_IMAG",
    "DIMENSION",
    "DR","NR",
    "N_STATES",
    "POTENTIAL",
    "INTEGRATOR","DT","TINTEGRATION",
    NULL};

/* Known keys of params.real ("N_MODES" is kept only to report that it was renamed N_MODES_CLASSICAL).
   N_STATES, N_OBSERVABLES and N_MODES_CLASSICAL are optional: they are inferred from J_STATES/COEFFS_STATES, OBSERVABLES and
   INTENSITY/LAMBDA/... (if given, they must agree with the lists). The carrier of the classical modes is given either by
   LAMBDA (nm) or by FREQUENCY (a.u.), not both. */
static const char *KnownKeys_real[]={
    "OUTPUT_IMAG","OUTPUT_QUAN_LIGHT","NR",
    "N_STATES","J_STATES","COEFFS_STATES",
    "CAP",
    "GAUGE","N_MODES_CLASSICAL","INTENSITY","LAMBDA","FREQUENCY","ELLIPTICITY","CEP","ENVELOPE","DURATION","DELAY",
    "INTEGRATOR","DT","TINTEGRATION",
    "DT_SAVE","N_OBSERVABLES","OBSERVABLES","P_MAX","R_MASK","DE","NE",
    "N_MODES",
    NULL};

/* Keys of params.real with one value per classical mode (their common length gives N_MODES_CLASSICAL) */
static const char *ClassicalModeKeys[]={"INTENSITY","LAMBDA","FREQUENCY","ELLIPTICITY","CEP","ENVELOPE","DURATION","DELAY",NULL};

/* Conversions to atomic units */
#define AU_FREQUENCY_NM 45.5637639947958 // Angular frequency (a.u.) times wavelength (nm)
#define AU_FIELD 5.33803e-9 // Electric field (a.u.) per sqrt(intensity in W/cm^2)

/* Known envelopes (classical and quantized modes) */
static const char *KnownEnvelopes[]={"constant","trapz","cos2","cos4",NULL};

/*######################################*/
// 2. PRIVATE PROTOTYPES (static functions defined at the end of the file)
/*######################################*/
static void Parse_real_config_Phase1(const char *filename, Parameters *P, Field *F, MPI_Comm comm);
static void Read_imaginary_output(const char *filename, Parameters *P_imag, Parameters *P, MPI_Comm comm);
static void Parse_real_config_Phase2(const char *filename, Parameters *P, Field *F, int argc, char *argv[], MPI_Comm comm);
static void Validate_real_parameters(const Parameters *P, const Parameters *P_imag, const Field *F, MPI_Comm comm);
static void Normalize_initial_state(Parameters *P, MPI_Comm comm);
static void Initialize_classical_field(ClassicalField *C);
static void Build_time_vector(Parameters *P, MPI_Comm comm);
static void Read_quantum_light(const char *filename, int dim, QuantumLight *Q, MPI_Comm comm);
static void Initialize_quantum_operators(QuantumLight *Q, MPI_Comm comm);
static void Print_real_parameters_summary(const Parameters *P, const Parameters *P_imag, const Field *F);
static int Envelope(const char *name, const double t_shift, const double tau, const double w, double *f, double *df);

/*######################################*/
// 3. FILE-READING HELPERS
/*######################################*/
/* The readers return 0 on success and 1 on failure */
static int Read_word(FILE *f, char *w, int width){ // One word of at most width-1 characters
    char fmt[20];
    snprintf(fmt,sizeof(fmt),"%%%ds",width-1);
    return fscanf(f,fmt,w)!=1;
}
static int Read_words(FILE *f, int n, char **w, int width){ // n words
    for (int i=0;i<n;i++){if (Read_word(f,w[i],width)){return 1;}}
    return 0;
}
static int Read_doubles(FILE *f, int n, double *x){ // n doubles
    for (int i=0;i<n;i++){if (fscanf(f,"%lf",&x[i])!=1){return 1;}}
    return 0;
}
static int Read_ints(FILE *f, int n, int *x){ // n integers
    for (int i=0;i<n;i++){if (fscanf(f,"%d",&x[i])!=1){return 1;}}
    return 0;
}

/* Number of values following the current key, up to the next known key or the end of the file (the file position is restored) */
static int Count_arguments(FILE *file, const char *KnownKeys[]){
    char buffer[MAX_PARAM_NAME_LEN];
    int count=0;
    long position=ftell(file);
    while (fscanf(file,"%127s",buffer)==1 && !Is_known_key(buffer,KnownKeys)){count++;}
    fseek(file,position,SEEK_SET);
    return count;
}

/* Size of a list: its number of values, or the explicit N_ key if the list is absent (both must agree if both are given), or the default */
static int Resolve_count(const char *n_name, const int n_key, const int n_list, const char *list_name, const int n_default, int *n){
    if (n_key!=INT_MIN && n_list>=0 && n_key!=n_list){
        fprintf(stderr,"ERROR: %s is %d but %s has %d value(s).\n",n_name,n_key,list_name,n_list);
        return 1;
    }
    *n=(n_list>=0)?n_list:(n_key!=INT_MIN)?n_key:n_default;
    return 0;
}

/* calloc that never asks for 0 bytes (an array of size 0 is allowed, e.g. N_MODES_CLASSICAL=0) */
static void *Calloc_n(int n, size_t size){return calloc((n>0)?(size_t)n:1,size);}

/* Check that the current key is followed by exactly n values (needs 'file', 'key' and 'comm' in scope) */
#define NARGS(keys,n) do{ if (Expected_arguments(file,key,(n),keys,comm)!=0){MPI_Abort(comm,1);} }while(0)

/*######################################*/
// 4. INITIALIZATION OF THE PARAMETERS
/*######################################*/
/* Initialization of the parameters in the imaginary-time propagation */
void Initialize_parameters_imag(const char* filename, Parameters* P, int argc, char *argv[], MPI_Comm comm){
    int rank,j,local_error=0;
    char key[32],tok[64];
    MPI_Comm_rank(comm,&rank);

    /* Default parameters (only the dimension MUST be specified) */
    snprintf(P->output_imag,MAX_OUTPUT_FILES_CHAR,"output.imag");
    snprintf(P->potential,MAX_POTENTIAL_CHAR,"H_3D");
    snprintf(P->integrator,MAX_INTEGRATOR_CHAR,"BM4");
    P->N_states=1;
    P->dt=.1;
    P->Tintegration=100.;

    /* Dimension and dimension-dependent memory allocations */
    int dim=Find_dimension_in_file_MPI(filename,comm);
    Allocate_dim_arrays(P,dim,comm);

    /* Reading of the file (only on rank 0) */
    if (rank==0){
        FILE *file=fopen(filename,"r");
        if (!file){
            perror("Error opening parameter file");
            local_error=1;
        }
        else{
            while (!local_error && fscanf(file,"%31s",key)!=EOF){
                if (strcmp(key,"DIMENSION")==0){ // Already read by Find_dimension_in_file_MPI
                    NARGS(KnownKeys_imag,1);
                    if (fscanf(file,"%63s",tok)!=1){local_error=1;}
                }
                else if (strcmp(key,"NR")==0){
                    NARGS(KnownKeys_imag,P->dim);
                    for (j=0;j<P->dim;j++){
                        if (fscanf(file,"%td",&P->Nr_global[j])!=1){local_error=1; break;}
                        if (P->Nr_global[j]<=0 || (P->Nr_global[j] & (P->Nr_global[j]-1))!=0){
                            fprintf(stderr,"ERROR: NR[%d] must be a power of 2.\n",j);
                            local_error=1;
                        }
                    }
                }
                else if (strcmp(key,"DR")==0){NARGS(KnownKeys_imag,P->dim); local_error|=Read_doubles(file,P->dim,P->dr);}
                else if (strcmp(key,"N_STATES")==0){NARGS(KnownKeys_imag,1); local_error|=Read_ints(file,1,&P->N_states);}
                else if (strcmp(key,"DT")==0){NARGS(KnownKeys_imag,1); local_error|=Read_doubles(file,1,&P->dt);}
                else if (strcmp(key,"TINTEGRATION")==0){NARGS(KnownKeys_imag,1); local_error|=Read_doubles(file,1,&P->Tintegration);}
                else if (strcmp(key,"POTENTIAL")==0){NARGS(KnownKeys_imag,1); local_error|=Read_word(file,P->potential,MAX_POTENTIAL_CHAR);}
                else if (strcmp(key,"INTEGRATOR")==0){NARGS(KnownKeys_imag,1); local_error|=Read_word(file,P->integrator,MAX_INTEGRATOR_CHAR);}
                else if (strcmp(key,"OUTPUT_IMAG")==0){NARGS(KnownKeys_imag,1); local_error|=Read_word(file,P->output_imag,MAX_OUTPUT_FILES_CHAR);}
                else{
                    fprintf(stderr,"ERROR: Unknown parameter '%s' in %s.\n",key,filename);
                    local_error=1;
                }
                if (local_error){fprintf(stderr,"ERROR: could not read the value(s) of '%s' in %s.\n",key,filename);}
            }
            fclose(file);

            /** Final check on the parameters **/
            if (!local_error && (P->N_states<=0 || P->dt<=0. || P->Tintegration<=0.)){
                fprintf(stderr,"ERROR: N_STATES, DT and TINTEGRATION must be > 0.\n");
                local_error=1;
            }
        }
    }

    /* Error check on all ranks */
    int global_error=0;
    MPI_Allreduce(&local_error,&global_error,1,MPI_INT,MPI_SUM,comm);
    if (global_error>0){
        if (rank==0){fprintf(stderr,"\n--- FATAL ERROR: Parameter file processing failed. Aborting job. ---\n");}
        MPI_Abort(comm,1);
    }

    /* Command-line overrides, starting at index 2 */
    for (j=2;j<argc;j+=2){
        if (j+1>=argc){
            if (rank==0){fprintf(stderr,"ERROR: parameter key '%s' found without a corresponding value.\n",argv[j]);}
            MPI_Abort(comm,1);
        }
        const char *k=argv[j],*v=argv[j+1];
        if      (strcmp(k,"DT")==0){P->dt=atof(v);}
        else if (strcmp(k,"TINTEGRATION")==0){P->Tintegration=atof(v);}
        else if (strcmp(k,"OUTPUT_IMAG")==0){
            strncpy(P->output_imag,v,MAX_OUTPUT_FILES_CHAR-1);
            P->output_imag[MAX_OUTPUT_FILES_CHAR-1]='\0';
        }
        else{
            if (rank==0){fprintf(stderr,"ERROR: unrecognized parameter key '%s'. Check spelling.\n",k);}
            MPI_Abort(comm,1);
        }
    }

    /* Broadcast all data (All ranks) */
    MPI_Bcast(P->Nr_global,P->dim,MPI_LONG_LONG_INT,0,comm);
    MPI_Bcast(P->dr,P->dim,MPI_DOUBLE,0,comm);
    MPI_Bcast(&(P->N_states),1,MPI_INT,0,comm);
    MPI_Bcast(&(P->dt),1,MPI_DOUBLE,0,comm);
    MPI_Bcast(&(P->Tintegration),1,MPI_DOUBLE,0,comm);
    MPI_Bcast(P->potential,MAX_POTENTIAL_CHAR,MPI_CHAR,0,comm);
    MPI_Bcast(P->integrator,MAX_INTEGRATOR_CHAR,MPI_CHAR,0,comm);
    MPI_Bcast(P->output_imag,MAX_OUTPUT_FILES_CHAR,MPI_CHAR,0,comm);

    /* Display */
    if (rank==0){
        printf("  DIMENSION\t\t%d\n",P->dim);
        printf("  NR\t\t");
        for (j=0;j<P->dim;j++){printf("\t%td",P->Nr_global[j]);}
        printf("\n");
        printf("  DR\t\t");
        for (j=0;j<P->dim;j++){printf("\t%16.15f",P->dr[j]);}
        printf("\n");
        printf("  N_STATES\t\t%d\n",P->N_states);
        printf("  POTENTIAL\t\t%s\n",P->potential);
        printf("  INTEGRATOR\t\t%s\n",P->integrator);
        printf("  DT\t\t\t%16.15f\n",P->dt);
        printf("  TINTEGRATION\t\t%16.15f\n",P->Tintegration);
        printf("  OUTPUT_IMAG\t\t%s\n",P->output_imag);
        fflush(stdout); // Force the output buffer to be written immediately
    }
}

/* Initialization of the parameters in the real-time propagation (classical modes, and quantized modes if OUTPUT_QUAN_LIGHT is not "none") */
void Initialize_parameters_real(const char *filename, Parameters *P, Parameters *P_imag, Field *F, int argc, char *argv[], MPI_Comm comm){
    int rank;
    MPI_Comm_rank(comm,&rank);

    Parse_real_config_Phase1(filename,P,F,comm); // First pass: read sizes, allocate the arrays, set defaults
    int dim=Find_dimension_in_file_MPI(P->output_imag,comm); // Spatial dimension of the imaginary-time data
    Allocate_dim_arrays(P,dim,comm);
    Allocate_dim_arrays(P_imag,dim,comm);
    Read_imaginary_output(P->output_imag,P_imag,P,comm); // Grid and states of the imaginary-time propagation
    Parse_real_config_Phase2(filename,P,F,argc,argv,comm); // Second pass: read all the parameters, command-line overrides, broadcast
    Validate_real_parameters(P,P_imag,F,comm); // Check the values (must come before anything that divides by DT, etc.)
    Normalize_initial_state(P,comm); // Normalize the coefficients of the initial superposition
    Initialize_classical_field(&F->cl); // Amplitudes and frequencies of the classical modes
    Build_time_vector(P,comm); // Time vector of the integration
    if (strcmp(F->q.output_quan_light,"none")!=0){ // Quantized modes
        Read_quantum_light(F->q.output_quan_light,P->dim,&F->q,comm);
        Initialize_quantum_operators(&F->q,comm);
        if (strcmp(F->gauge,"velocity")==0){ // Exact velocity-gauge step: the components of A_q must commute, i.e. real (linear) polarizations
            for (int k=0;k<F->q.N_modes_quantum;k++){
                for (int j=0;j<P->dim;j++){
                    if (fabs(cimag(F->q.polarization[k*P->dim+j]))>1.e-14){
                        if (rank==0){fprintf(stderr,"ERROR: in the velocity gauge, the polarization of the quantized modes must be real (linear); mode %d is not.\n",k);}
                        MPI_Abort(comm,1);
                    }
                }
            }
        }
    }
    if (rank==0){
        Print_real_parameters_summary(P,P_imag,F); // Display
        if (F->cl.N_modes_classical==0 && F->q.N_modes_quantum==0){
            fprintf(stderr,"WARNING: no classical and no quantized mode: the propagation is field-free.\n");
        }
    }
}

/*######################################*/
// 5. LASER FIELD
/*######################################*/
/* Envelope f(t_shift) and its derivative df/dt of duration tau (w: angular frequency, used by "trapz"). Returns 1 if the name is unknown. */
static int Envelope(const char *name, const double t_shift, const double tau, const double w, double *f, double *df){
    if (strcmp(name,"constant")==0){
        *f=1.;
        *df=0.;
    }
    else if (strcmp(name,"trapz")==0){
        double trud=2.*2.*M_PI/w; // Ramp-up & ramp-down durations
        *f=pow(sin(.5*M_PI*t_shift/(double)trud),4) * (t_shift>=0. && t_shift<=trud) + (t_shift>trud && t_shift<(tau-trud)) + pow(sin(.5*M_PI*(t_shift-tau)/(double)trud),4) * (t_shift>=tau-trud && t_shift<=tau);
        *df=M_PI/(double)trud*(pow(sin(.5*M_PI*t_shift/(double)trud),2)*sin(M_PI*t_shift/(double)trud) * (t_shift>=0. && t_shift<=trud) + pow(sin(.5*M_PI*(t_shift-tau)/(double)trud),2)*sin(M_PI*(t_shift-tau)/(double)trud) * (t_shift>=tau-trud && t_shift<=tau));
    }
    else if (strcmp(name,"cos2")==0){
        *f=pow(sin(M_PI*t_shift/(double)tau),2) * (t_shift>=0. && t_shift<=tau);
        *df=M_PI*sin(2.*M_PI*t_shift/(double)tau)/(double)tau  * (t_shift>=0. && t_shift<=tau);
    }
    else if (strcmp(name,"cos4")==0){
        *f=pow(sin(M_PI*t_shift/(double)tau),4) * (t_shift>=0. && t_shift<=tau);
        *df=4.*M_PI*cos(M_PI*t_shift/(double)tau)*pow(sin(M_PI*t_shift/(double)tau),3)/(double)tau * (t_shift>=0. && t_shift<=tau);
    }
    else {return 1;}
    return 0;
}

/* Classical field vectors (sum over the classical modes): electric field E(t)=(E0[t],E1[t],...) and vector potential A(t)=(A0[t],A1[t],...) at time t */
void Field_vectors(const Parameters* P, const Field* F, const double t, double* A, double *E, MPI_Comm comm){
    const ClassicalField *C=&F->cl;
    double f=0.,df=0.;

    /* Initialization */
    for (int j=0;j<P->dim;j++){
        E[j]=0.;
        A[j]=0.;
    }

    /* Summing all the classical modes */
    for (int j=0;j<C->N_modes_classical;j++){
        double w=C->frequency[j];
        double F0=C->amplitude[j];
        double xi=C->ellipticity[j];
        double tau=C->duration[j];
        double phase=C->cep[j];
        double t_shift=t-C->delay[j];

        /** Laser envelope **/
        if (Envelope(C->envelope[j],t_shift,tau,w,&f,&df)){
            fprintf(stderr,"ERROR: Unknown envelope '%s'.\n",C->envelope[j]);
            MPI_Abort(comm,1);
        }

        /** Laser electric field **/
        E[0]+=-F0*(df*cos(w*t_shift+phase)-f*w*sin(w*t_shift+phase))/(double)w; // Fx
        if (P->dim>=2){E[1]+=-F0*xi*(df*sin(w*t_shift+phase)+f*w*cos(w*t_shift+phase))/(double)w;} // Fy

        /** Laser vector potential **/
        A[0]+=F0*f*cos(w*t_shift+phase)/(double)w; // Ax
        if (P->dim>=2){A[1]+=F0*xi*f*sin(w*t_shift+phase)/(double)w;} // Ay
    }
}

/* Coefficients of the quantized modes at time t (interaction picture with respect to sum_k w_k a_k^dagger a_k):
       A_k(t)=Aq[k] eps_k a_k + h.c.   with Aq[k]=(f0_k/w_k) f_k(t-delay_k) exp(-i(w_k (t-delay_k)+phase_k))
       E_k(t)=Eq[k] eps_k a_k + h.c.   with Eq[k]=f0_k (i f_k - f_k'/w_k) exp(-i(w_k (t-delay_k)+phase_k)),   E_k=-dA_k/dt
   Same convention as the classical modes: a coherent state |alpha> (alpha real) of a linearly polarized mode gives
   <A_k>=(F0/w) f cos(w t_shift+phase) and <E_k>=-dA_k/dt with F0=2 f0_k alpha. */
void Quantum_field_coefficients(const Field* F, const double t, double complex *Aq, double complex *Eq, MPI_Comm comm){
    const QuantumLight *Q=&F->q;
    double f=0.,df=0.;

    for (int k=0;k<Q->N_modes_quantum;k++){
        double w=Q->frequencies[k];
        double t_shift=t-Q->delay[k];
        if (Envelope(Q->envelope[k],t_shift,Q->duration[k],w,&f,&df)){
            fprintf(stderr,"ERROR: Unknown envelope '%s' for quantized mode %d.\n",Q->envelope[k],k);
            MPI_Abort(comm,1);
        }
        double complex carrier=cexp(-I*(w*t_shift+Q->phase[k]));
        Aq[k]=Q->f0[k]/w*f*carrier;
        Eq[k]=Q->f0[k]*(I*f-df/w)*carrier;
    }
}

/*######################################*/
// 6. FINALIZATION
/*######################################*/
/* Finalization of the parameters */
void Finalize_parameters(Parameters* P){
    if (P==NULL) {return;} // Check if P is allocated
    if (P->Nr_global!=NULL) {free(P->Nr_global); P->Nr_global=NULL;}
    if (P->dr!=NULL) {free(P->dr); P->dr=NULL;}
    if (P->pr_max!=NULL) {free(P->pr_max); P->pr_max=NULL;}
    if (P->time!=NULL) {free(P->time); P->time=NULL;}
    if (P->j_states!=NULL) {free(P->j_states); P->j_states=NULL;}
    if (P->coeffs_states!=NULL) {free(P->coeffs_states); P->coeffs_states=NULL;}
    if (P->observables!=NULL) {
        for (int j=0;j<P->N_observables;j++) {
            if (P->observables[j]!=NULL) {free(P->observables[j]); P->observables[j]=NULL;}
        }
    }
    free(P->observables);
    P->observables=NULL;
}

/* Finalization of the classical and quantized modes */
void Finalize_field_vectors(Field *F){
    if (F==NULL) {return;} // Check if F is allocated

    /* Classical modes */
    ClassicalField *C=&F->cl;
    if (C->intensity) {free(C->intensity); C->intensity=NULL;}
    if (C->lambda) {free(C->lambda); C->lambda=NULL;}
    if (C->cep) {free(C->cep); C->cep=NULL;}
    if (C->ellipticity) {free(C->ellipticity); C->ellipticity=NULL;}
    if (C->duration) {free(C->duration); C->duration=NULL;}
    if (C->delay) {free(C->delay); C->delay=NULL;}
    if (C->frequency) {free(C->frequency); C->frequency=NULL;}
    if (C->amplitude) {free(C->amplitude); C->amplitude=NULL;}
    if (C->envelope){
        for (int j=0;j<C->N_modes_classical;j++){if (C->envelope[j]) {free(C->envelope[j]);}}
        free(C->envelope);
        C->envelope=NULL;
    }

    /* Quantized modes */
    QuantumLight *Q=&F->q;
    if (Q->fock_dims) {free(Q->fock_dims); Q->fock_dims=NULL;}
    if (Q->frequencies) {free(Q->frequencies); Q->frequencies=NULL;}
    if (Q->f0) {free(Q->f0); Q->f0=NULL;}
    if (Q->phase) {free(Q->phase); Q->phase=NULL;}
    if (Q->duration) {free(Q->duration); Q->duration=NULL;}
    if (Q->delay) {free(Q->delay); Q->delay=NULL;}
    if (Q->envelope){
        for (int j=0;j<Q->N_modes_quantum;j++){if (Q->envelope[j]) {free(Q->envelope[j]);}}
        free(Q->envelope);
        Q->envelope=NULL;
    }
    if (Q->polarization) {free(Q->polarization); Q->polarization=NULL;}
    if (Q->psi) {free(Q->psi); Q->psi=NULL;}
    if (Q->Aq) {free(Q->Aq); Q->Aq=NULL;}
    if (Q->Eq) {free(Q->Eq); Q->Eq=NULL;}
    if (Q->sqrt_n) {free(Q->sqrt_n); Q->sqrt_n=NULL;}
    if (Q->stride) {free(Q->stride); Q->stride=NULL;}
    if (Q->er) {free(Q->er); Q->er=NULL;}
    if (Q->xq) {free(Q->xq); Q->xq=NULL;}
    if (Q->Vq) {free(Q->Vq); Q->Vq=NULL;}

    /* Pre-calculated classical field */
    if (F->A) {free(F->A); F->A=NULL;}
    if (F->E) {free(F->E); F->E=NULL;}
}

/*######################################*/
// 7. UTILITY FUNCTIONS (declared in parameters.h)
/*######################################*/
/* Find the dimension in a file */
int Find_dimension_in_file_MPI(const char* filename, MPI_Comm comm){
    int rank;
    MPI_Comm_rank(comm,&rank);
    int dim=0;
    if (rank==0){
        FILE *file=fopen(filename,"r");
        if (!file){
            perror("Error opening parameter file");
            MPI_Abort(comm,1);
        }

        char key[32];
        while (fscanf(file,"%31s",key)!=EOF){
            if (strcmp(key,"DIMENSION")==0){
                if (fscanf(file,"%d",&dim)!=1){
                    perror("The dimension is undetermined");
                    MPI_Abort(comm,1);
                }
                break;
            }
        }
        fclose(file);

        if (dim<=0){
            printf("\nThe dimension is not specified (or not positive)\n");
            MPI_Abort(comm,1);
        }
    }
    MPI_Bcast(&dim,1,MPI_INT,0,comm); // All ranks need it to allocate memory
    return dim;
}

/* Allocate the parameters that depend on the dimension */
void Allocate_dim_arrays(Parameters* P, int dim, MPI_Comm comm){
    P->dim=dim;

    /* Memory allocation */
    P->Nr_global=(ptrdiff_t*)malloc(P->dim*sizeof(ptrdiff_t));
    P->dr=(double*)malloc(P->dim*sizeof(double));
    P->pr_max=(double*)malloc(P->dim*sizeof(double));

    if (!P->Nr_global || !P->dr || !P->pr_max){
        if (P->Nr_global!=NULL){free(P->Nr_global);}
        if (P->dr!=NULL){free(P->dr);}
        if (P->pr_max!=NULL){free(P->pr_max);}
        fprintf(stderr,"ERROR: memory allocation failed for Nr_global, dr or pr_max.\n");
        perror("malloc");
        MPI_Abort(comm,1);
    }

    /* Default parameters */
    for (int j=0;j<P->dim;j++){
        P->Nr_global[j]=256;
        P->dr[j]=.1;
        P->pr_max[j]=1.;
    }
}

/* Read a complex number from a string: "0.5+0.5j", "1.0", "-0.3j", "2-3i", "1e+3-2j", etc. */
double complex parse_complex(const char* str){
    char *end1,*end2;
    double first=strtod(str,&end1); // First number (handles signs and exponents correctly)
    if (*end1=='j' || *end1=='J' || *end1=='i' || *end1=='I'){return 0.+first*I;} // Pure imaginary, e.g. "-0.3j"
    if (*end1=='\0'){return first+0.*I;} // Pure real, e.g. "1.0"

    /* Otherwise end1 points at the '+' or '-' that starts the imaginary part */
    double second=strtod(end1,&end2); // strtod consumes the leading sign itself
    if (*end2!='j' && *end2!='J' && *end2!='i' && *end2!='I'){fprintf(stderr,"WARNING: could not parse complex coefficient '%s' (unexpected format).\n",str);}
    return first+second*I;
}

/* Check that a key is followed by the right number of values in params.imag or params.real */
int Expected_arguments(FILE *file_ptr, const char *parameter_name, int expected_number, const char *KnownKeys[], MPI_Comm comm){
    long initial_position;
    int count=0;
    char buffer[MAX_PARAM_NAME_LEN];

    /* Initialization */
    int rank;
    MPI_Comm_rank(comm,&rank);
    initial_position=ftell(file_ptr); // Starting position of the file pointer

    /* Counting loop */
    while (count<expected_number){
        if (fscanf(file_ptr,"%127s",buffer)!=1){ // Next token (string or number), delimited by whitespace
            fprintf(stderr,"Rank %d ERROR reading file: Parameter '%s' expected %d argument(s), but found only %d (reached EOF).\n",rank,parameter_name,expected_number,count);
            MPI_Abort(comm,1);
            return 1; // Should not be reached
        }
        if (Is_known_key(buffer,KnownKeys)){ // New key before reaching the expected count
            fprintf(stderr,"Rank %d ERROR reading file: Parameter '%s' expected %d argument(s), but found only %d (hit new parameter '%s').\n",rank,parameter_name,expected_number,count,buffer);
            MPI_Abort(comm,1);
            return 1;
        }
        count++;
    }
    long position_after_expected=ftell(file_ptr);

    /* Check for extra arguments */
    if (fscanf(file_ptr,"%127s",buffer)==1){
        if (Is_known_key(buffer,KnownKeys)){ // Exactly the right count: rewind to just before the next key
            if (fseek(file_ptr,position_after_expected,SEEK_SET)!=0){
                perror("Error rewinding file pointer to new key");
                MPI_Abort(comm,1);
                return 1;
            }
        }
        else{ // Not a known key: extra, unexpected argument
            fprintf(stderr,"Rank %d ERROR reading file: Parameter '%s' expected exactly %d argument(s), but found extra, unrecognized token '%s'.\n",rank,parameter_name,expected_number,buffer);
            MPI_Abort(comm,1);
            return 1; // Should not be reached
        }
    }

    /* Rewind to the position recorded at the beginning */
    if (fseek(file_ptr,initial_position,SEEK_SET)!=0){
        perror("Error rewinding file pointer in Expected_arguments");
        MPI_Abort(comm,1);
        return 1;
    }
    return 0;
}

bool Is_known_key(const char *token, const char **key_list){
    for (int k=0;key_list[k]!=NULL;k++){if (strcmp(token,key_list[k])==0){return true;}}
    return false;
}

/*######################################*/
// 8. REAL-TIME INITIALIZATION HELPERS (private)
/*######################################*/
/* Phase 1: defaults, critical sizes (N_STATES, N_OBSERVABLES, N_MODES_CLASSICAL), file names, and allocation of the arrays */
static void Parse_real_config_Phase1(const char *filename, Parameters *P, Field *F, MPI_Comm comm){
    int rank,j,local_error=0;
    MPI_Comm_rank(comm,&rank);
    char key[32];
    ClassicalField *C=&F->cl;
    QuantumLight *Q=&F->q;

    /* Defaults */
    P->N_states=1;
    P->dt=0.1;
    P->Tintegration=220.6380;
    memset(P->cap,0,2*sizeof(double));
    snprintf(P->integrator,MAX_INTEGRATOR_CHAR,"BM4");

    snprintf(F->gauge,MAX_GAUGE_CHAR,"velocity");
    C->N_modes_classical=0; // No classical mode unless INTENSITY, LAMBDA,... or N_MODES_CLASSICAL are given
    C->frequency_given=0; // Carriers given by LAMBDA unless FREQUENCY is used
    Q->N_modes_quantum=0;
    Q->total_dim=1;
    snprintf(Q->output_quan_light,MAX_OUTPUT_FILES_CHAR,"none");

    P->dt_save=1.0;
    P->N_observables=0;
    P->R_mask[0]=20.0; P->R_mask[1]=30.0;
    P->Ne=100; P->de=0.01;

    /* First pass: find the critical sizes (rank 0 only) */
    if (rank==0){
        FILE *file=fopen(filename,"r");
        if (!file){
            perror("Error opening real parameter file");
            local_error=1;
        }
        else{
            int output_found=0;
            int n_states_key=INT_MIN,n_obs_key=INT_MIN,n_cl_key=INT_MIN; // Explicit N_STATES, N_OBSERVABLES, N_MODES_CLASSICAL (INT_MIN if absent)
            int n_states_list=-1,n_obs_list=-1,n_cl_list=-1; // Number of values of the corresponding lists (-1 if absent)
            char states_list[32]="",cl_list[32]=""; // First list that fixed the count (for the error messages)
            while (!local_error && fscanf(file,"%31s",key)!=EOF){
                if (strcmp(key,"OUTPUT_IMAG")==0){
                    NARGS(KnownKeys_real,1);
                    local_error|=Read_word(file,P->output_imag,MAX_OUTPUT_FILES_CHAR);
                    output_found=1;
                }
                else if (strcmp(key,"OUTPUT_QUAN_LIGHT")==0){NARGS(KnownKeys_real,1); local_error|=Read_word(file,Q->output_quan_light,MAX_OUTPUT_FILES_CHAR);}
                else if (strcmp(key,"N_STATES")==0){NARGS(KnownKeys_real,1); local_error|=Read_ints(file,1,&n_states_key);}
                else if (strcmp(key,"N_OBSERVABLES")==0){NARGS(KnownKeys_real,1); local_error|=Read_ints(file,1,&n_obs_key);}
                else if (strcmp(key,"N_MODES_CLASSICAL")==0){NARGS(KnownKeys_real,1); local_error|=Read_ints(file,1,&n_cl_key);}
                else if (strcmp(key,"J_STATES")==0 || strcmp(key,"COEFFS_STATES")==0){ // One value per state
                    int count=Count_arguments(file,KnownKeys_real);
                    if (n_states_list<0){n_states_list=count; snprintf(states_list,sizeof(states_list),"%s",key);}
                    else if (count!=n_states_list){
                        fprintf(stderr,"ERROR: %s has %d value(s) but %s has %d in %s (one value per state).\n",key,count,states_list,n_states_list,filename);
                        local_error=1;
                        continue; // Specific message: skip the generic one below
                    }
                }
                else if (strcmp(key,"OBSERVABLES")==0){n_obs_list=Count_arguments(file,KnownKeys_real);}
                else if (Is_known_key(key,ClassicalModeKeys)){ // One value per classical mode
                    int count=Count_arguments(file,KnownKeys_real);
                    if (n_cl_list<0){n_cl_list=count; snprintf(cl_list,sizeof(cl_list),"%s",key);}
                    else if (count!=n_cl_list){
                        fprintf(stderr,"ERROR: %s has %d value(s) but %s has %d in %s (one value per classical mode).\n",key,count,cl_list,n_cl_list,filename);
                        local_error=1;
                        continue; // Specific message: skip the generic one below
                    }
                }
                else if (strcmp(key,"N_MODES")==0){
                    fprintf(stderr,"ERROR: N_MODES has been renamed N_MODES_CLASSICAL in %s (quantized modes are given by OUTPUT_QUAN_LIGHT).\n",filename);
                    local_error=1;
                    continue; // Specific message: skip the generic one below
                }
                if (local_error){fprintf(stderr,"ERROR: could not read the value of '%s' in %s.\n",key,filename);}
            }
            fclose(file);

            if (!local_error && !output_found){fprintf(stderr,"ERROR: OUTPUT_IMAG is not specified.\n"); local_error=1;}
            
            /** Sizes inferred from the lists (the N_ keys are optional; if given, they must agree with the lists) **/
            if (!local_error){
                local_error|=Resolve_count("N_STATES",n_states_key,n_states_list,states_list,1,&P->N_states);
                local_error|=Resolve_count("N_OBSERVABLES",n_obs_key,n_obs_list,"OBSERVABLES",0,&P->N_observables);
                local_error|=Resolve_count("N_MODES_CLASSICAL",n_cl_key,n_cl_list,cl_list,0,&C->N_modes_classical);
            }
            if (!local_error && (P->N_states<1 || P->N_observables<0 || C->N_modes_classical<0)){
                fprintf(stderr,"ERROR: N_STATES must be >= 1, and N_OBSERVABLES and N_MODES_CLASSICAL >= 0.\n");
                local_error=1;
            }
        }
    }

    int global_error=0;
    MPI_Allreduce(&local_error,&global_error,1,MPI_INT,MPI_SUM,comm);
    if (global_error>0){
        if (rank==0){fprintf(stderr,"\n--- FATAL ERROR: Parameter file processing failed. Aborting job. ---\n");}
        MPI_Abort(comm,1);
    }

    /* Broadcast the sizes and the file names needed for the allocation */
    MPI_Bcast(&(P->N_states),1,MPI_INT,0,comm);
    MPI_Bcast(&(C->N_modes_classical),1,MPI_INT,0,comm);
    MPI_Bcast(&(P->N_observables),1,MPI_INT,0,comm);
    MPI_Bcast(P->output_imag,MAX_OUTPUT_FILES_CHAR,MPI_CHAR,0,comm);
    MPI_Bcast(Q->output_quan_light,MAX_OUTPUT_FILES_CHAR,MPI_CHAR,0,comm);

    /* Allocation (zero-initialized, so a partial failure can still be cleaned up; sizes may be 0) */
    int nc=C->N_modes_classical;
    P->j_states=Calloc_n(P->N_states,sizeof(int));
    P->coeffs_states=Calloc_n(P->N_states,sizeof(double complex));
    P->observables=Calloc_n(P->N_observables,sizeof(char*));
    C->envelope=Calloc_n(nc,sizeof(char*));
    C->intensity=Calloc_n(nc,sizeof(double));
    C->lambda=Calloc_n(nc,sizeof(double));
    C->ellipticity=Calloc_n(nc,sizeof(double));
    C->cep=Calloc_n(nc,sizeof(double));
    C->delay=Calloc_n(nc,sizeof(double));
    C->duration=Calloc_n(nc,sizeof(double));
    C->frequency=Calloc_n(nc,sizeof(double));
    C->amplitude=Calloc_n(nc,sizeof(double));
    int alloc_ok=P->j_states && P->coeffs_states && P->observables && C->envelope && C->intensity
              && C->lambda && C->ellipticity && C->cep && C->delay && C->duration && C->frequency && C->amplitude;
    for (j=0;alloc_ok && j<P->N_observables;j++){
        P->observables[j]=malloc(MAX_OBSERVABLE_CHAR);
        if (!P->observables[j]){alloc_ok=0;}
    }
    for (j=0;alloc_ok && j<nc;j++){
        C->envelope[j]=malloc(MAX_ENVELOPE_CHAR);
        if (!C->envelope[j]){alloc_ok=0;}
    }
    if (!alloc_ok){
        fprintf(stderr,"Rank %d ERROR: memory allocation failed in Parse_real_config_Phase1.\n",rank);
        MPI_Abort(comm,1);
    }

    /* Default values of the arrays */
    for (j=0;j<P->N_states;j++){P->j_states[j]=1; P->coeffs_states[j]=1.0;}
    for (j=0;j<P->N_observables;j++){snprintf(P->observables[j],MAX_OBSERVABLE_CHAR,"none");}
    for (j=0;j<nc;j++){
        snprintf(C->envelope[j],MAX_ENVELOPE_CHAR,"cos4");
        C->intensity[j]=1.e14; C->lambda[j]=800.0;
        C->ellipticity[j]=1.0; C->cep[j]=0.0;
        C->delay[j]=0.0; C->duration[j]=220.6380;
    }
}

/* Read the header of the output of the imaginary-time propagation: N_STATES, NR (-> P_imag), DR and POTENTIAL (-> P) */
static void Read_imaginary_output(const char *filename, Parameters *P_imag, Parameters *P, MPI_Comm comm){
    int rank,local_error=0;
    MPI_Comm_rank(comm,&rank);
    char key[32];

    if (rank==0){
        FILE *file=fopen(filename,"r");
        if (!file){
            fprintf(stderr,"ERROR: cannot open the imaginary-time output file '%s'.\n",filename);
            local_error=1;
        }
        else{
            while (!local_error && fscanf(file,"%31s",key)!=EOF){
                if (strcmp(key,"PSI")==0){break;} // The binary data start here
                else if (strcmp(key,"N_STATES")==0){local_error|=Read_ints(file,1,&P_imag->N_states);}
                else if (strcmp(key,"NR")==0){
                    for (int j=0;j<P->dim;j++){if (fscanf(file,"%td",&P_imag->Nr_global[j])!=1){local_error=1; break;}}
                }
                else if (strcmp(key,"DR")==0){local_error|=Read_doubles(file,P->dim,P->dr);}
                else if (strcmp(key,"POTENTIAL")==0){local_error|=Read_word(file,P->potential,MAX_POTENTIAL_CHAR);}
                // The other keys (DIMENSION, E, DE and their values) are skipped
            }
            fclose(file);
            if (local_error){fprintf(stderr,"ERROR: could not read the header of '%s'.\n",filename);}
        }
    }

    int global_error=0;
    MPI_Allreduce(&local_error,&global_error,1,MPI_INT,MPI_SUM,comm);
    if (global_error>0){MPI_Abort(comm,1);}

    MPI_Bcast(P_imag->Nr_global,P_imag->dim,MPI_LONG_LONG_INT,0,comm);
    MPI_Bcast(&(P_imag->N_states),1,MPI_INT,0,comm);
    MPI_Bcast(P->dr,P->dim,MPI_DOUBLE,0,comm);
    MPI_Bcast(P->potential,MAX_POTENTIAL_CHAR,MPI_CHAR,0,comm);
}

/* Phase 2: all the remaining parameters of params.real, command-line overrides, and broadcast */
static void Parse_real_config_Phase2(const char *filename, Parameters *P, Field *F, int argc, char *argv[], MPI_Comm comm){
    int rank,j,local_error=0;
    MPI_Comm_rank(comm,&rank);
    char key[32],tok[64];
    ClassicalField *C=&F->cl;
    int nc=C->N_modes_classical;
    int lambda_found=0; // LAMBDA given (exclusive with FREQUENCY)

    if (rank==0){
        FILE *file=fopen(filename,"r");
        if (!file){
            perror("Error opening real parameter file");
            local_error=1;
        }
        else{
            while (!local_error && fscanf(file,"%31s",key)!=EOF){
                /* Handled in Phase 1: just skip their single value */
                if (strcmp(key,"OUTPUT_IMAG")==0 || strcmp(key,"OUTPUT_QUAN_LIGHT")==0 ||
                    strcmp(key,"N_STATES")==0 || strcmp(key,"N_OBSERVABLES")==0 || strcmp(key,"N_MODES_CLASSICAL")==0){
                    NARGS(KnownKeys_real,1);
                    if (fscanf(file,"%63s",tok)!=1){local_error=1;}
                }
                /* Grid and initial state */
                else if (strcmp(key,"NR")==0){
                    NARGS(KnownKeys_real,P->dim);
                    for (j=0;j<P->dim;j++){if (fscanf(file,"%td",&P->Nr_global[j])!=1){local_error=1; break;}}
                }
                else if (strcmp(key,"J_STATES")==0){NARGS(KnownKeys_real,P->N_states); local_error|=Read_ints(file,P->N_states,P->j_states);}
                else if (strcmp(key,"COEFFS_STATES")==0){
                    NARGS(KnownKeys_real,P->N_states);
                    for (j=0;j<P->N_states;j++){
                        if (fscanf(file,"%63s",tok)!=1){local_error=1; break;}
                        P->coeffs_states[j]=parse_complex(tok);
                    }
                }
                else if (strcmp(key,"CAP")==0){
                    NARGS(KnownKeys_real,2);
                    local_error|=Read_doubles(file,2,P->cap);
                    P->cap[0]=fabs(P->cap[0]);
                    P->cap[1]=fabs(P->cap[1]);
                }
                /* Integration */
                else if (strcmp(key,"DT")==0){NARGS(KnownKeys_real,1); local_error|=Read_doubles(file,1,&P->dt);}
                else if (strcmp(key,"TINTEGRATION")==0){NARGS(KnownKeys_real,1); local_error|=Read_doubles(file,1,&P->Tintegration);}
                else if (strcmp(key,"INTEGRATOR")==0){NARGS(KnownKeys_real,1); local_error|=Read_word(file,P->integrator,MAX_INTEGRATOR_CHAR);}
                /* Light-matter coupling and classical modes (one value per classical mode) */
                else if (strcmp(key,"GAUGE")==0){NARGS(KnownKeys_real,1); local_error|=Read_word(file,F->gauge,MAX_GAUGE_CHAR);}
                else if (strcmp(key,"INTENSITY")==0){NARGS(KnownKeys_real,nc); local_error|=Read_doubles(file,nc,C->intensity);}
                else if (strcmp(key,"LAMBDA")==0){NARGS(KnownKeys_real,nc); local_error|=Read_doubles(file,nc,C->lambda); lambda_found=1;}
                else if (strcmp(key,"FREQUENCY")==0){NARGS(KnownKeys_real,nc); local_error|=Read_doubles(file,nc,C->frequency); C->frequency_given=1;}
                else if (strcmp(key,"ELLIPTICITY")==0){NARGS(KnownKeys_real,nc); local_error|=Read_doubles(file,nc,C->ellipticity);}
                else if (strcmp(key,"CEP")==0){NARGS(KnownKeys_real,nc); local_error|=Read_doubles(file,nc,C->cep);}
                else if (strcmp(key,"DELAY")==0){NARGS(KnownKeys_real,nc); local_error|=Read_doubles(file,nc,C->delay);}
                else if (strcmp(key,"DURATION")==0){NARGS(KnownKeys_real,nc); local_error|=Read_doubles(file,nc,C->duration);}
                else if (strcmp(key,"ENVELOPE")==0){NARGS(KnownKeys_real,nc); local_error|=Read_words(file,nc,C->envelope,MAX_ENVELOPE_CHAR);}
                /* Observables */
                else if (strcmp(key,"OBSERVABLES")==0){NARGS(KnownKeys_real,P->N_observables); local_error|=Read_words(file,P->N_observables,P->observables,MAX_OBSERVABLE_CHAR);}
                else if (strcmp(key,"DT_SAVE")==0){NARGS(KnownKeys_real,1); local_error|=Read_doubles(file,1,&P->dt_save);}
                else if (strcmp(key,"P_MAX")==0){NARGS(KnownKeys_real,P->dim); local_error|=Read_doubles(file,P->dim,P->pr_max);}
                else if (strcmp(key,"R_MASK")==0){NARGS(KnownKeys_real,2); local_error|=Read_doubles(file,2,P->R_mask);}
                else if (strcmp(key,"DE")==0){NARGS(KnownKeys_real,1); local_error|=Read_doubles(file,1,&P->de);}
                else if (strcmp(key,"NE")==0){NARGS(KnownKeys_real,1); local_error|=Read_ints(file,1,&P->Ne);}
                else{
                    fprintf(stderr,"ERROR: Unknown parameter '%s' in %s.\n",key,filename);
                    local_error=1;
                }
                if (local_error){fprintf(stderr,"ERROR: could not read the value(s) of '%s' in %s.\n",key,filename);}
            }
            fclose(file);
            if (!local_error && lambda_found && C->frequency_given){
                fprintf(stderr,"ERROR: LAMBDA and FREQUENCY are both given in %s: give the carriers of the classical modes with only one of them.\n",filename);
                local_error=1;
            }
        }
    }

    int global_error=0;
    MPI_Allreduce(&local_error,&global_error,1,MPI_INT,MPI_SUM,comm);
    if (global_error>0){
        if (rank==0){fprintf(stderr,"\n--- FATAL ERROR: Parameter file processing failed. Aborting job. ---\n");}
        MPI_Abort(comm,1);
    }

    /* Command-line overrides, starting at index 2 (only classical mode 0 for the field) */
    for (j=2;j<argc;j+=2){
        if (j+1>=argc){
            if (rank==0){fprintf(stderr,"ERROR: parameter key '%s' found without a corresponding value.\n",argv[j]);}
            MPI_Abort(comm,1);
        }
        const char *k=argv[j],*v=argv[j+1];
        int is_mode_key=(strcmp(k,"INTENSITY")==0 || strcmp(k,"ELLIPTICITY")==0 || strcmp(k,"LAMBDA")==0 || strcmp(k,"FREQUENCY")==0 ||
                         strcmp(k,"CEP")==0 || strcmp(k,"DELAY")==0 || strcmp(k,"DURATION")==0);
        if (is_mode_key && nc==0){
            if (rank==0){fprintf(stderr,"ERROR: cannot override '%s': N_MODES_CLASSICAL is 0.\n",k);}
            MPI_Abort(comm,1);
        }
        if ((strcmp(k,"LAMBDA")==0 && C->frequency_given) || (strcmp(k,"FREQUENCY")==0 && !C->frequency_given)){
            if (rank==0){fprintf(stderr,"ERROR: cannot override '%s': the carriers are given by %s in %s.\n",k,C->frequency_given?"FREQUENCY":"LAMBDA",filename);}
            MPI_Abort(comm,1);
        }
        if      (strcmp(k,"DT")==0){P->dt=atof(v);}
        else if (strcmp(k,"TINTEGRATION")==0){P->Tintegration=atof(v);}
        else if (strcmp(k,"NE")==0){P->Ne=atoi(v);}
        else if (strcmp(k,"DE")==0){P->de=atof(v);}
        else if (strcmp(k,"INTENSITY")==0){C->intensity[0]=atof(v);}
        else if (strcmp(k,"ELLIPTICITY")==0){C->ellipticity[0]=atof(v);}
        else if (strcmp(k,"LAMBDA")==0){C->lambda[0]=atof(v);}
        else if (strcmp(k,"FREQUENCY")==0){C->frequency[0]=atof(v);}
        else if (strcmp(k,"CEP")==0){C->cep[0]=atof(v);}
        else if (strcmp(k,"DELAY")==0){C->delay[0]=atof(v);}
        else if (strcmp(k,"DURATION")==0){C->duration[0]=atof(v);}
        else if (strcmp(k,"OUTPUT_QUAN_LIGHT")==0){
            strncpy(F->q.output_quan_light,v,MAX_OUTPUT_FILES_CHAR-1);
            F->q.output_quan_light[MAX_OUTPUT_FILES_CHAR-1]='\0';
        }
        else{
            if (rank==0){fprintf(stderr,"ERROR: unrecognized parameter key '%s'. Check spelling.\n",k);}
            MPI_Abort(comm,1);
        }
    }

    /* Broadcast the parameters */
    MPI_Bcast(P->Nr_global,P->dim,MPI_LONG_LONG_INT,0,comm);
    MPI_Bcast(P->cap,2,MPI_DOUBLE,0,comm);
    MPI_Bcast(P->j_states,P->N_states,MPI_INT,0,comm);
    MPI_Bcast(P->coeffs_states,2*P->N_states,MPI_DOUBLE,0,comm);
    for (j=0;j<P->N_observables;j++){MPI_Bcast(P->observables[j],MAX_OBSERVABLE_CHAR,MPI_CHAR,0,comm);}
    MPI_Bcast(&(P->dt_save),1,MPI_DOUBLE,0,comm);
    MPI_Bcast(P->pr_max,P->dim,MPI_DOUBLE,0,comm);
    MPI_Bcast(P->R_mask,2,MPI_DOUBLE,0,comm);
    MPI_Bcast(&(P->Ne),1,MPI_INT,0,comm);
    MPI_Bcast(&(P->de),1,MPI_DOUBLE,0,comm);
    MPI_Bcast(P->integrator,MAX_INTEGRATOR_CHAR,MPI_CHAR,0,comm);
    MPI_Bcast(&(P->dt),1,MPI_DOUBLE,0,comm);
    MPI_Bcast(&(P->Tintegration),1,MPI_DOUBLE,0,comm);
    MPI_Bcast(F->gauge,MAX_GAUGE_CHAR,MPI_CHAR,0,comm);
    for (j=0;j<nc;j++){MPI_Bcast(C->envelope[j],MAX_ENVELOPE_CHAR,MPI_CHAR,0,comm);}
    MPI_Bcast(C->intensity,nc,MPI_DOUBLE,0,comm);
    MPI_Bcast(C->ellipticity,nc,MPI_DOUBLE,0,comm);
    MPI_Bcast(C->lambda,nc,MPI_DOUBLE,0,comm);
    MPI_Bcast(&(C->frequency_given),1,MPI_INT,0,comm);
    MPI_Bcast(C->frequency,nc,MPI_DOUBLE,0,comm);
    MPI_Bcast(C->cep,nc,MPI_DOUBLE,0,comm);
    MPI_Bcast(C->delay,nc,MPI_DOUBLE,0,comm);
    MPI_Bcast(C->duration,nc,MPI_DOUBLE,0,comm);
    MPI_Bcast(F->q.output_quan_light,MAX_OUTPUT_FILES_CHAR,MPI_CHAR,0,comm);
}

/* Check the values of the parameters (all ranks hold the same data here, so all reach the same verdict) */
static void Validate_real_parameters(const Parameters *P, const Parameters *P_imag, const Field *F, MPI_Comm comm){
    int rank,err=0;
    MPI_Comm_rank(comm,&rank);
    const ClassicalField *C=&F->cl;
    #define FAIL(...) do{ if (rank==0){fprintf(stderr,__VA_ARGS__);} err=1; }while(0)

    if (strcmp(F->gauge,"length")!=0 && strcmp(F->gauge,"velocity")!=0){
        FAIL("ERROR: Unknown GAUGE '%s' (use 'length' or 'velocity').\n",F->gauge);
    }
    for (int j=0;j<P->N_states;j++){
        if (P->j_states[j]<1 || P->j_states[j]>P_imag->N_states){
            FAIL("ERROR: J_STATES[%d]=%d must be in [1,%d].\n",j,P->j_states[j],P_imag->N_states);
        }
    }
    for (int j=0;j<P->dim;j++){
        ptrdiff_t n=P->Nr_global[j];
        if (n<=0 || (n & (n-1))!=0){FAIL("ERROR: NR[%d]=%td must be a power of 2.\n",j,n);}
        if (n<P_imag->Nr_global[j] && rank==0){
            fprintf(stderr,"WARNING: NR[%d] is smaller than the imaginary-time grid (the state will be cropped).\n",j);
        }
    }
    for (int j=0;j<C->N_modes_classical;j++){
        if (C->delay[j]<0.){FAIL("ERROR: DELAY[%d] must be >= 0 (the integration starts at t=0).\n",j);}
        if (C->duration[j]<=0.){FAIL("ERROR: DURATION[%d] must be > 0.\n",j);}
        if (C->frequency_given && !(C->frequency[j]>0.)){FAIL("ERROR: FREQUENCY[%d] must be > 0.\n",j);}
        if (!C->frequency_given && !(C->lambda[j]>0.)){FAIL("ERROR: LAMBDA[%d] must be > 0.\n",j);}
        if (!Is_known_key(C->envelope[j],KnownEnvelopes)){FAIL("ERROR: Unknown ENVELOPE[%d] '%s' (use constant, trapz, cos2 or cos4).\n",j,C->envelope[j]);}
    }
    if (P->dt<=0. || P->Tintegration<=0. || P->dt_save<=0.){FAIL("ERROR: DT, TINTEGRATION and DT_SAVE must be > 0.\n");}
    if (P->Ne<1 || P->de<=0.){FAIL("ERROR: NE must be >= 1 and DE > 0.\n");}
    #undef FAIL

    if (err){MPI_Abort(comm,1);}
}

/* Normalize the coefficients of the initial state (assuming the eigenstates are orthonormal) */
static void Normalize_initial_state(Parameters *P, MPI_Comm comm){
    int rank;
    MPI_Comm_rank(comm,&rank);

    double norm2=0.;
    for (int j=0;j<P->N_states;j++){norm2+=cabs(P->coeffs_states[j])*cabs(P->coeffs_states[j]);}
    if (norm2<=0.){
        if (rank==0){fprintf(stderr,"ERROR: COEFFS_STATES are all zero (or invalid); cannot normalize.\n");}
        MPI_Abort(comm,1);
    }
    for (int j=0;j<P->N_states;j++){P->coeffs_states[j]/=sqrt(norm2);}
}

/* Amplitude (a.u.) and angular frequency (a.u.) of each classical mode (the wavelength is computed if FREQUENCY is given) */
static void Initialize_classical_field(ClassicalField *C){
    for (int j=0;j<C->N_modes_classical;j++){
        C->amplitude[j]=AU_FIELD*sqrt(C->intensity[j]);
        if (C->frequency_given){C->lambda[j]=AU_FREQUENCY_NM/C->frequency[j];}
        else {C->frequency[j]=AU_FREQUENCY_NM/(double)C->lambda[j];}
    }
}

/* Time vector and number of integration steps */
static void Build_time_vector(Parameters *P, MPI_Comm comm){
    P->N_time=(ptrdiff_t)(P->Tintegration/P->dt);
    if (P->N_time<1){
        fprintf(stderr,"ERROR: TINTEGRATION is smaller than DT: no integration step.\n");
        MPI_Abort(comm,1);
    }
    P->time=(double*) malloc(P->N_time*sizeof(double));
    if (P->time==NULL){
        fprintf(stderr,"ERROR: memory allocation failed for P->time.\n");
        MPI_Abort(comm,1);
    }
    for (ptrdiff_t i=0;i<P->N_time;i++){P->time[i]=i*P->dt;}
}

/* Quantized modes, read from the binary file written by the Python generator (format version 3).
   All the properties of the quantized modes are in this file (none in params.real), so that their number always matches.
   Layout of the file (native byte order, no padding):
       char[8]     "QLIGHTv3"                 format tag
       int32       n_modes                    number of quantized modes
       int32       dim                        number of components of the polarization vectors (must equal DIMENSION)
       int32       fock_dims[n_modes]         Fock-space dimension of each mode (photon numbers 0..dim-1)
       float64     frequencies[n_modes]       angular frequency of each mode (a.u.)
       float64     f0[n_modes]                vacuum electric-field amplitude of each mode (a.u.)
       float64     phase[n_modes]             carrier phase of each mode
       float64     duration[n_modes]          duration of the envelope of each mode (a.u.)
       float64     delay[n_modes]             delay of the envelope of each mode (a.u.)
       char[16]    envelope[n_modes]          envelope name of each mode (null-padded ASCII: constant, trapz, cos2, cos4)
       complex128  polarization[n_modes*dim]  polarization vector of each mode, mode-major: polarization[k*dim+j]
       complex128  psi[total_dim]             state vector, total_dim = prod(fock_dims)
   Index convention of psi (C order, as numpy's psi.reshape(fock_dims).ravel()): the LAST mode varies fastest,
       index = ((n_0*d_1 + n_1)*d_2 + n_2)*... + n_{M-1}
   Rank 0 reads and checks the file; the data are then broadcast to all ranks. */
static void Read_quantum_light(const char *filename, int dim, QuantumLight *Q, MPI_Comm comm){
    static const char magic_ref[8]={'Q','L','I','G','H','T','v','3'};
    int rank,i,status=0;
    MPI_Comm_rank(comm,&rank);
    
    FILE *file=NULL;
    int32_t nm=0,fdim=0;
    int32_t dims_tmp[MAX_QUANTUM_MODES];
    
    /* Free a previous initialization, if any */
    if (Q->fock_dims) {free(Q->fock_dims); Q->fock_dims=NULL;}
    if (Q->frequencies) {free(Q->frequencies); Q->frequencies=NULL;}
    if (Q->f0) {free(Q->f0); Q->f0=NULL;}
    if (Q->phase) {free(Q->phase); Q->phase=NULL;}
    if (Q->duration) {free(Q->duration); Q->duration=NULL;}
    if (Q->delay) {free(Q->delay); Q->delay=NULL;}
    if (Q->envelope){
        for (i=0;i<Q->N_modes_quantum;i++){if (Q->envelope[i]) {free(Q->envelope[i]);}}
        free(Q->envelope);
        Q->envelope=NULL;
    }
    if (Q->polarization) {free(Q->polarization); Q->polarization=NULL;}
    if (Q->psi) {free(Q->psi); Q->psi=NULL;}
    
    /* Rank 0: read and check the header */
    if (rank==0){
        char magic[8];
        file=fopen(filename,"rb");
        if (!file){
            fprintf(stderr,"ERROR: could not open the quantum-light file '%s'.\n",filename);
            status=1;
        }
        else if (fread(magic,1,8,file)!=8 || memcmp(magic,magic_ref,8)!=0){
            fprintf(stderr,"ERROR: '%s' is not a quantum-light file of format version 3 (missing 'QLIGHTv3' tag). Regenerate it with the current Python generator.\n",filename);
            status=1;
        }
        else if (fread(&nm,sizeof(int32_t),1,file)!=1 || nm<1 || nm>MAX_QUANTUM_MODES){
            fprintf(stderr,"ERROR: invalid number of quantized modes in '%s' (must be between 1 and %d).\n",filename,MAX_QUANTUM_MODES);
            status=1;
        }
        else if (fread(&fdim,sizeof(int32_t),1,file)!=1 || fdim!=dim){
            fprintf(stderr,"ERROR: the polarization vectors of '%s' have %d components, but DIMENSION is %d.\n",filename,(int)fdim,dim);
            status=1;
        }
        else if (fread(dims_tmp,sizeof(int32_t),nm,file)!=(size_t)nm){
            fprintf(stderr,"ERROR: '%s' is truncated (Fock dimensions).\n",filename);
            status=1;
        }
        else{
            /** Total dimension (with overflow protection) and consistency of the file size **/
            long long total=1;
            for (i=0;i<nm && !status;i++){
                if (dims_tmp[i]<1 || dims_tmp[i]>MAX_FOCK_DIM){fprintf(stderr,"ERROR: the Fock dimension of mode %d must be between 1 and %d (got %d).\n",i,MAX_FOCK_DIM,(int)dims_tmp[i]); status=1;}
                else if (total>(long long)(INT_MAX/2)/dims_tmp[i]){fprintf(stderr,"ERROR: the Fock space of '%s' is too large.\n",filename); status=1;}
                else {total*=dims_tmp[i];}
            }
            if (!status){
                long data_start=(long)(8+2*sizeof(int32_t)+nm*sizeof(int32_t));
                long expected=data_start+(long)(nm*(5*sizeof(double)+QL_ENVELOPE_BYTES))+(long)((long long)nm*dim*sizeof(double complex))+(long)(total*(long long)sizeof(double complex));
                if (fseek(file,0,SEEK_END)!=0 || ftell(file)!=expected){
                    fprintf(stderr,"ERROR: size of '%s' does not match its header (expected %ld bytes).\n",filename,expected);
                    status=1;
                }
                else if (fseek(file,data_start,SEEK_SET)!=0){status=1;}
            }
        }
    }
    MPI_Bcast(&status,1,MPI_INT,0,comm);
    if (status){
        if (file){fclose(file);}
        MPI_Abort(comm,1);
    }
    
    /* All ranks: number of modes, Fock dimensions, and allocation */
    int nm_int=(int)nm;
    MPI_Bcast(&nm_int,1,MPI_INT,0,comm);
    int dims_int[MAX_QUANTUM_MODES];
    if (rank==0){for (i=0;i<nm_int;i++){dims_int[i]=(int)dims_tmp[i];}}
    MPI_Bcast(dims_int,nm_int,MPI_INT,0,comm);
    
    Q->N_modes_quantum=nm_int;
    Q->total_dim=1;
    for (i=0;i<nm_int;i++){Q->total_dim*=dims_int[i];}
    Q->fock_dims=malloc(nm_int*sizeof(int));
    Q->frequencies=malloc(nm_int*sizeof(double));
    Q->f0=malloc(nm_int*sizeof(double));
    Q->phase=malloc(nm_int*sizeof(double));
    Q->duration=malloc(nm_int*sizeof(double));
    Q->delay=malloc(nm_int*sizeof(double));
    Q->envelope=calloc(nm_int,sizeof(char*));
    Q->polarization=malloc((size_t)nm_int*dim*sizeof(double complex));
    Q->psi=malloc(Q->total_dim*sizeof(double complex));
    int alloc_ok=Q->fock_dims && Q->frequencies && Q->f0 && Q->phase && Q->duration && Q->delay && Q->envelope && Q->polarization && Q->psi;
    for (i=0;alloc_ok && i<nm_int;i++){
        Q->envelope[i]=calloc(MAX_ENVELOPE_CHAR,sizeof(char));
        if (!Q->envelope[i]){alloc_ok=0;}
    }
    if (!alloc_ok){
        fprintf(stderr,"Rank %d ERROR: memory allocation failed for the quantized modes.\n",rank);
        MPI_Abort(comm,1);
    }
    for (i=0;i<nm_int;i++){Q->fock_dims[i]=dims_int[i];}
    
    /* Rank 0: read and check the properties of the modes and the state vector */
    status=0;
    if (rank==0){
        size_t npol=(size_t)nm_int*dim;
        int read_ok=(fread(Q->frequencies,sizeof(double),nm_int,file)==(size_t)nm_int &&
                     fread(Q->f0,sizeof(double),nm_int,file)==(size_t)nm_int &&
                     fread(Q->phase,sizeof(double),nm_int,file)==(size_t)nm_int &&
                     fread(Q->duration,sizeof(double),nm_int,file)==(size_t)nm_int &&
                     fread(Q->delay,sizeof(double),nm_int,file)==(size_t)nm_int);
        for (i=0;read_ok && i<nm_int;i++){ // Envelope names: fixed-width, null-padded fields
            char buf[QL_ENVELOPE_BYTES];
            if (fread(buf,1,QL_ENVELOPE_BYTES,file)!=QL_ENVELOPE_BYTES){read_ok=0; break;}
            if (memchr(buf,'\0',MAX_ENVELOPE_CHAR)==NULL){
                fprintf(stderr,"ERROR: the envelope name of mode %d is too long (at most %d characters).\n",i,MAX_ENVELOPE_CHAR-1);
                status=1;
            }
            else {strcpy(Q->envelope[i],buf);}
        }
        read_ok=read_ok && fread(Q->polarization,sizeof(double complex),npol,file)==npol &&
                fread(Q->psi,sizeof(double complex),Q->total_dim,file)==(size_t)Q->total_dim;
        if (!read_ok){
            fprintf(stderr,"ERROR: could not read the data of '%s'.\n",filename);
            status=1;
        }
        fclose(file);
        
        /** Frequencies, vacuum amplitudes and envelopes **/
        for (i=0;i<nm_int && !status;i++){
            if (!(Q->frequencies[i]>0.) || !isfinite(Q->frequencies[i]) || !isfinite(Q->f0[i]) || !isfinite(Q->phase[i])){
                fprintf(stderr,"ERROR: mode %d has an invalid frequency, vacuum amplitude or phase.\n",i);
                status=1;
            }
            else if (!Is_known_key(Q->envelope[i],KnownEnvelopes)){
                fprintf(stderr,"ERROR: unknown envelope '%s' for quantized mode %d (use constant, trapz, cos2 or cos4).\n",Q->envelope[i],i);
                status=1;
            }
            else if (!(Q->duration[i]>0.) || !(Q->delay[i]>=0.) || !isfinite(Q->duration[i]) || !isfinite(Q->delay[i])){
                fprintf(stderr,"ERROR: quantized mode %d must have a duration > 0 and a delay >= 0 (the integration starts at t=0).\n",i);
                status=1;
            }
        }
        
        /** Polarization vectors (normalized to unity) **/
        for (i=0;i<nm_int && !status;i++){
            double n2=0.;
            for (int j=0;j<dim;j++){double complex e=Q->polarization[i*dim+j]; n2+=creal(e)*creal(e)+cimag(e)*cimag(e);}
            if (!(n2>0.) || !isfinite(n2)){
                fprintf(stderr,"ERROR: the polarization vector of mode %d is zero or invalid.\n",i);
                status=1;
            }
            else if (fabs(n2-1.)>1.e-8){
                fprintf(stderr,"WARNING: the polarization vector of mode %d has norm^2=%.12f; it is normalized.\n",i,n2);
                for (int j=0;j<dim;j++){Q->polarization[i*dim+j]/=sqrt(n2);}
            }
        }
        
        /** State vector (normalized to unity) **/
        if (!status){
            double norm2=0.;
            for (long k=0;k<Q->total_dim;k++){norm2+=creal(Q->psi[k])*creal(Q->psi[k])+cimag(Q->psi[k])*cimag(Q->psi[k]);}
            if (!(norm2>0.) || !isfinite(norm2)){
                fprintf(stderr,"ERROR: the quantum state vector of '%s' is zero or contains invalid numbers.\n",filename);
                status=1;
            }
            else if (fabs(norm2-1.)>1.e-8){
                fprintf(stderr,"WARNING: the quantum state of '%s' has norm^2=%.12f; it is renormalized.\n",filename,norm2);
                for (long k=0;k<Q->total_dim;k++){Q->psi[k]/=sqrt(norm2);}
            }
        }
    }
    MPI_Bcast(&status,1,MPI_INT,0,comm);
    if (status){MPI_Abort(comm,1);}
    
    /* Broadcast the data (complex numbers as pairs of doubles) */
    MPI_Bcast(Q->frequencies,nm_int,MPI_DOUBLE,0,comm);
    MPI_Bcast(Q->f0,nm_int,MPI_DOUBLE,0,comm);
    MPI_Bcast(Q->phase,nm_int,MPI_DOUBLE,0,comm);
    MPI_Bcast(Q->duration,nm_int,MPI_DOUBLE,0,comm);
    MPI_Bcast(Q->delay,nm_int,MPI_DOUBLE,0,comm);
    for (i=0;i<nm_int;i++){MPI_Bcast(Q->envelope[i],MAX_ENVELOPE_CHAR,MPI_CHAR,0,comm);}
    MPI_Bcast(Q->polarization,2*nm_int*dim,MPI_DOUBLE,0,comm);
    MPI_Bcast(Q->psi,2*(int)Q->total_dim,MPI_DOUBLE,0,comm);
}

/* Operators of the photon-space coupling, from the Fock dimensions (all ranks) */
static void Initialize_quantum_operators(QuantumLight *Q, MPI_Comm comm){
    int rank,k;
    MPI_Comm_rank(comm,&rank);
    if (Q->sqrt_n) {free(Q->sqrt_n); Q->sqrt_n=NULL;}
    if (Q->stride) {free(Q->stride); Q->stride=NULL;}
    
    /* Largest Fock dimension and sqrt(n): <n-1|a|n>=sqrt(n), the same for every mode up to its truncation */
    Q->d_max=1;
    for (k=0;k<Q->N_modes_quantum;k++){if (Q->fock_dims[k]>Q->d_max){Q->d_max=Q->fock_dims[k];}}
    Q->sqrt_n=malloc(Q->d_max*sizeof(double));
    Q->stride=malloc(Q->N_modes_quantum*sizeof(long));
    if (!Q->sqrt_n || !Q->stride){
        fprintf(stderr,"Rank %d ERROR: memory allocation failed for the photon operators.\n",rank);
        MPI_Abort(comm,1);
    }
    for (int n=0;n<Q->d_max;n++){Q->sqrt_n[n]=sqrt((double)n);}
    
    /* Strides in the flattened Fock space (C order: the last mode varies fastest) */
    long s=1;
    for (k=Q->N_modes_quantum-1;k>=0;k--){
        Q->stride[k]=s;
        s*=Q->fock_dims[k];
    }
}

/* Display of all the real-time parameters (rank 0 only) */
static void Print_real_parameters_summary(const Parameters *P, const Parameters *P_imag, const Field *F){
    const ClassicalField *C=&F->cl;
    const QuantumLight *Q=&F->q;
    int j,k;

    printf("> For real-time propagation:\n");
    printf("  DIMENSION\t\t%d\n",P->dim);
    printf("  NR\t\t");
    for (j=0;j<P->dim;j++){printf("\t%td",P->Nr_global[j]);}
    printf("\n  DR\t\t");
    for (j=0;j<P->dim;j++){printf("\t%16.15f",P->dr[j]);}
    printf("\n  N_STATES\t\t%d\n",P->N_states);
    printf("  J_STATES\t");
    for (j=0;j<P->N_states;j++){printf("\t%d",P->j_states[j]);}
    printf("\n  COEFFS_STATES\t");
    for (j=0;j<P->N_states;j++){printf("\t%16.15f+I*%16.15f",creal(P->coeffs_states[j]),cimag(P->coeffs_states[j]));}
    printf("\n  POTENTIAL\t\t%s\n",P->potential);
    printf("  CAP\t\t\t%16.15f\t%16.15f\n",P->cap[0],P->cap[1]);
    printf("  INTEGRATOR\t\t%s\n",P->integrator);
    printf("  DT\t\t\t%16.15f\n",P->dt);
    printf("  TINTEGRATION\t\t%16.15f\n\n",P->Tintegration);

    printf("> Light-matter coupling:\n");
    printf("  GAUGE\t\t\t%s\n\n",F->gauge);

    printf("> Classical modes:\n");
    printf("  N_MODES_CLASSICAL\t%d\n",C->N_modes_classical);
    if (C->N_modes_classical>0){
        printf("  ENVELOPE\t");
        for (j=0;j<C->N_modes_classical;j++){printf("\t%s",C->envelope[j]);}
        printf("\n  DURATION\t");
        for (j=0;j<C->N_modes_classical;j++){printf("\t%16.15f",C->duration[j]);}
        printf("\n  INTENSITY\t");
        for (j=0;j<C->N_modes_classical;j++){printf("\t%6.5e",C->intensity[j]);}
        printf("\n  LAMBDA\t");
        for (j=0;j<C->N_modes_classical;j++){printf("\t%16.15f",C->lambda[j]);}
        printf("%s\n  FREQUENCY\t",C->frequency_given?"  (from FREQUENCY)":"");
        for (j=0;j<C->N_modes_classical;j++){printf("\t%16.15f",C->frequency[j]);}
        printf("%s",C->frequency_given?"":"  (from LAMBDA)");
        printf("\n  ELLIPTICITY\t");
        for (j=0;j<C->N_modes_classical;j++){printf("\t%16.15f",C->ellipticity[j]);}
        printf("\n  CEP\t\t");
        for (j=0;j<C->N_modes_classical;j++){printf("\t%16.15f",C->cep[j]);}
        printf("\n  DELAY\t\t");
        for (j=0;j<C->N_modes_classical;j++){printf("\t%16.15f",C->delay[j]);}
        printf("\n");
    }
    printf("\n");

    printf("> Quantized modes:\n");
    printf("  OUTPUT_QUAN_LIGHT\t%s\n",Q->output_quan_light);
    printf("  N_MODES_QUANTUM\t%d\n",Q->N_modes_quantum);
    if (Q->N_modes_quantum>0){
        printf("  FOCK_DIMS\t");
        for (j=0;j<Q->N_modes_quantum;j++){printf("\t%d",Q->fock_dims[j]);}
        printf("\n  FREQUENCIES\t");
        for (j=0;j<Q->N_modes_quantum;j++){printf("\t%16.15f",Q->frequencies[j]);}
        printf("\n  F0\t\t");
        for (j=0;j<Q->N_modes_quantum;j++){printf("\t%16.15f",Q->f0[j]);}
        printf("\n  PHASE\t\t");
        for (j=0;j<Q->N_modes_quantum;j++){printf("\t%16.15f",Q->phase[j]);}
        printf("\n  ENVELOPE\t");
        for (j=0;j<Q->N_modes_quantum;j++){printf("\t%s",Q->envelope[j]);}
        printf("\n  DURATION\t");
        for (j=0;j<Q->N_modes_quantum;j++){printf("\t%16.15f",Q->duration[j]);}
        printf("\n  DELAY\t\t");
        for (j=0;j<Q->N_modes_quantum;j++){printf("\t%16.15f",Q->delay[j]);}
        printf("\n  TOTAL_DIM\t\t%ld\n",Q->total_dim);
        for (j=0;j<Q->N_modes_quantum;j++){
            printf("  POLARIZATION[%d]\t",j);
            for (k=0;k<P->dim;k++){printf("\t%8.6f%+8.6fi",creal(Q->polarization[j*P->dim+k]),cimag(Q->polarization[j*P->dim+k]));}
            printf("\n");
        }
    }
    printf("\n");

    printf("> Observables:\n");
    printf("  N_OBSERVABLES\t\t%d\n",P->N_observables);
    printf("  OBSERVABLES\t");
    for (j=0;j<P->N_observables;j++){printf("\t%s",P->observables[j]);}
    printf("\n  DT_SAVE\t\t%16.15f\n",P->dt_save);
    printf("  P_MAX\t\t");
    for (j=0;j<P->dim;j++){printf("\t%16.15f",P->pr_max[j]);}
    printf("\n  R_MASK\t\t%16.15f\t%16.15f\n",P->R_mask[0],P->R_mask[1]);
    printf("  DE\t\t\t%16.15f\n",P->de);
    printf("  NE\t\t\t%d\n\n",P->Ne);

    printf("> From imaginary-time data ('%s'):\n",P->output_imag);
    printf("  DIMENSION\t\t%d\n",P_imag->dim);
    printf("  NR\t\t");
    for (j=0;j<P->dim;j++){printf("\t%td",P_imag->Nr_global[j]);}
    printf("\n  N_STATES\t\t%d\n\n",P_imag->N_states);
    fflush(stdout);
}

#undef NARGS
