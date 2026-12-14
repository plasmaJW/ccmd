#ifndef DIAG_H
#define DIAG_H
/* md-sim-40 diagnostics: species-resolved energies, g_st(r), old-code rescale emulation.
 * See docs/SPECIES_ENERGY.txt. */
#include <stdio.h>
#include "params.h"
#include "particle.h"

/* potential energy of the system with the given per-particle charge array (the
 * force method's own potential: Ewald / FMM / all pairs); returns 0 on success */
typedef int (*DiagPotFn)(void *arg, ParticleSystem *ps, const double *charge, double *u);

int  diag_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append);
void diag_close(void);
void diag_sync(void);
/* U_st by charge masking: U_ss = U(only s charged), U_st = U(s and t) - U_ss - U_tt.
 * Bilinear in the charges, so also the Ewald self / background terms split consistently. */
int  diag_species_pe(const SimParams *p, ParticleSystem *ps, DiagPotFn pot, void *arg, double *ust, double pe_all);
int  diag_species_write(const SimParams *p, const ParticleSystem *ps, int gstep, double u_total,
                        const double *ust, double vratio);
int  diag_gr_due(const SimParams *p, int step);
int  diag_gr_write(const SimParams *p, const ParticleSystem *ps, int gstep);
/* md-sim-80: pair-distance histogram used by g(r) and the pair entropy (diag.c) */
int  diag_pair_hist(const SimParams *p, const ParticleSystem *ps, double rmax, int nb, double *h, int *cnt);
/* md-sim-47: stress.csv row (kinetic tensor from ps velocities + the given virial W[6]) */
int  diag_stress_write(const SimParams *p, const ParticleSystem *ps, int gstep, const double W[6]);
/* old-code emulation: the K the old code used (per particle) */
double diag_legacy_k(const SimParams *p, const ParticleSystem *ps);
/* md-sim-42: equilibrium VACF (vacf_interval > 0): due at this LOCAL step?  sample the current velocities */
int  diag_vacf_due(const SimParams *p, int step);
int  diag_vacf_sample(const SimParams *p, const ParticleSystem *ps);
#endif
