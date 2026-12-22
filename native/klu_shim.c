/* Minimal KLU wrapper: one symbolic analysis per area, numeric refactorization
   on the same pattern afterwards (falls back to a full factorization with
   pivoting when klu_refactor is numerically unsafe). */
#include <stdlib.h>
#include "klu.h"
typedef struct { int n; int *Ap,*Ai; klu_common C; klu_symbolic *S; klu_numeric *N; } H;
H* ks_new(int n,int*Ap,int*Ai){ H*h=calloc(1,sizeof(H)); h->n=n;
  h->Ap=malloc((n+1)*sizeof(int)); h->Ai=malloc(Ap[n]*sizeof(int));
  for(int i=0;i<=n;i++)h->Ap[i]=Ap[i]; for(int i=0;i<Ap[n];i++)h->Ai[i]=Ai[i];
  klu_defaults(&h->C); h->S=klu_analyze(n,h->Ap,h->Ai,&h->C); return h; }
int ks_factor(H*h,double*Ax){
  if(h->N){ if(klu_refactor(h->Ap,h->Ai,Ax,h->S,h->N,&h->C) && klu_rcond(h->S,h->N,&h->C) && h->C.rcond>1e-15) return 1;
    klu_free_numeric(&h->N,&h->C);}
  h->N=klu_factor(h->Ap,h->Ai,Ax,h->S,&h->C); return h->N?2:0; }
int ks_solve(H*h,double*B,int nrhs){ return klu_solve(h->S,h->N,h->n,nrhs,B,&h->C); }
int ks_lnz(H*h){ return h->N? h->N->lnz+h->N->unz:0; }
void ks_free(H*h){ if(h->N)klu_free_numeric(&h->N,&h->C); if(h->S)klu_free_symbolic(&h->S,&h->C); free(h->Ap);free(h->Ai);free(h);}
