#ifndef ENTROPY_H
#define ENTROPY_H

#include "params.h"
#include "particle.h"

/* md-sim-80: entropy per particle (units of k_B), written to <data dir>/entropy.csv.
 * Definitions, formulas and the noise corrections: docs/ENTROPY.txt.
 *
 * Kinetic (one-particle) entropy of species s, s_s = -(1/N_s) int f_s ln f_s d^3v, with f_s
 * expanded about the Maxwellian of the same density, flow and temperature (hermite.h):
 *     s_s = s_M,s + ds_s,   s_M,s = -ln n_s + (3/2) ln(pi v_T,s^2) + 3/2,
 *     ds_s = -1/2 sum_{lk} (M^{lk} . M^{lk}) / sigma_k^l                       (second order)
 * The sample of N_s particles adds (2l+1)/N_s to each M.M/sigma on average; the corrected column
 * removes it.
 *
 * Two-body excess entropy from the pair-distance histogram (entropy_pair=on):
 *     s2 = -(1/N) sum_{s<=t} (P_st / V) int [g ln g - g + 1] 4 pi r^2 dr,
 *     P_st = N_s (N_s - 1)/2 (s = t) or N_s N_t (s != t),
 * over r < gr_rmax with gr_bins bins; the counting noise of each nonzero bin adds 1/(2N) to -s2 on
 * average, and the corrected column removes it. */

int  en_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append);
int  en_due(const SimParams *p, int step);
int  en_write(const SimParams *p, const ParticleSystem *ps, int global_step);
void en_sync(void);
void en_close(void);

/* The pieces, for the tests (tests/test_entropy.c). */
/* Kinetic part of one species (random frame). ds2 and dsg are noise-corrected (bias added back). */
typedef struct {
    int    n;       /* particles of the species */
    double vT;      /* sqrt(2T/m) in code units */
    double sM;      /* Maxwell part -ln n + 3/2 ln(pi vT^2) + 3/2 */
    double ds2;     /* second order -1/2 sum M.M/sigma */
    double dsg;     /* Grad form -<ln(1 + psi)> over the particles */
    double bias;    /* -1/2 sum (2l+1)/n, subtracted from both */
    double sd;      /* noise of one value for a Maxwellian sample: 1/2 sqrt(2 sum (2l+1))/n */
    int    nclip;   /* particles with 1 + psi floored at 1e-3 */
} EnKinetic;
/* terms[i] (may be NULL) = -1/2 M.M/sigma of each (l,k) of lk[nlk][2], uncorrected. Returns n. */
int  en_kinetic(const ParticleSystem *ps, double box_length, int species, int nlk, const int lk[][2],
                EnKinetic *out, double *terms);
/* Pair part: s2 per particle (raw and corrected) and per pair s <= t (corrected), from the histogram. */
int  en_pair(const SimParams *p, const ParticleSystem *ps, double *s2_raw, double *s2_corr, double *s2_pair);
/* "M02 M20" -> (l,k) list, without l=0,k<=1 and l=1,k=0 (zero by construction). -1 on error. */
int  en_parse_list(const char *spec, int lk[][2], int max);

#endif /* ENTROPY_H */
