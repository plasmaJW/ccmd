#ifndef HMOMENTS_H
#define HMOMENTS_H

#include "params.h"
#include "particle.h"

/* Higher-order velocity moments M^{lk} = < P^l(s) L_k^{(l+1/2)}(s^2) >,
 * l <= 3, written one file per (l,k) like the Fortran code's M02.csv ...
 * M32.csv. Definitions and component order: hermite.h.
 *
 * Groups: every species separately ("s0", "s1", ...), and, when there is
 * more than one species and all species have the same mass, the whole
 * system ("all") -- the group the Fortran code computes.
 *
 * Per group: w = v - V_g (moment_frame=random, default) or w = v
 * (moment_frame=total, the Fortran convention), T_g = m <w^2>/3,
 * v_T = sqrt(2 T_g / m) = sqrt(2<w^2>/3), s = w / v_T. With this choice
 * M^{01} = 0 identically, and in the random frame M^{10} = 0 as well.
 *
 * <data dir>/moments_ref.csv records, per group, v_T and the flow V_g used,
 * so dimensional moments can be rebuilt: M^{lk}_dim = v_T^{l+2k} M^{lk}.
 */

/* Parses p->moments, opens the files in data_dir and writes headers.
 * Returns the number of moment files opened (0 = disabled), -1 on error. */
int  hm_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir);

/* Is this (local) step a moment step? */
int  hm_due(const SimParams *p, int step);

/* Computes and writes one row to every open file. */
void hm_write(const SimParams *p, const ParticleSystem *ps, int global_step);

/* fflush + fsync every moment file (periodic checkpoint) */
void hm_sync(void);
void hm_close(void);

/* Computes M^{lk} (all components) for one group of particles.
 * species = -1 means all particles. frame: 0 random, 1 total.
 * out must hold hm_ncomp(l) doubles. Returns the group's particle count.
 * vT_out / V_out (may be NULL) receive the thermal speed and flow used. */
int  hm_compute(const ParticleSystem *ps, int species, int frame, int l, int k,
                double *out, double *vT_out, double V_out[3]);

/* md-sim-80: all (l,k) with k <= kmax[l] (kmax[l] = -1 skips l) for one group in one pass.
 * acc must be double[HM_LMAX+1][HM_KMAX+1][HM_MAXC] (hermite.h). Returns the group's count. */
#include "hermite.h"
int  hm_group_moments(const ParticleSystem *ps, int species, int frame, const int kmax[HM_LMAX + 1],
                      double acc[HM_LMAX + 1][HM_KMAX + 1][HM_MAXC], double *vT_out, double V_out[3]);

#endif /* HMOMENTS_H */
