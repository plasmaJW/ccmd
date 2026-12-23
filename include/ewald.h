#ifndef EWALD_H
#define EWALD_H

#include <stdio.h>
#include "types.h"
#include "particle.h"

/* Ewald summation for the soft-core Coulomb system in a periodic cubic box
 * with a uniform neutralizing background and tinfoil (conducting) boundary
 * conditions (the "periodic Coulomb" problem).
 *
 * Pair interaction (coefficient c = gamma * Z_i * Z_j, as in force_core.h):
 *
 *   U = sum over pairs and periodic images of c/r            (Ewald: real + k)
 *     - gamma*alpha/sqrt(pi) * sum Z_i^2                      (self)
 *     - gamma*pi*Q^2 / (2 V alpha^2)                          (background, Q = sum Z_i)
 *     + sum over pairs with r < rmin of c*(2/rmin - r/rmin^2 - 1/r)   (soft core)
 *
 * The background and self terms are constants (no force). The soft-core
 * term is the difference between md-sim's soft-core potential and bare
 * Coulomb; it is nonzero only for r < rmin, which is always far inside the
 * real-space cutoff, so it is added in the real-space loop.
 *
 *   real space : c * [erfc(a r)/r]            for r < rc, nearest image only
 *                (rc <= L/2, so the nearest image is the only one within rc)
 *   k space    : (4 pi / V) sum_{k != 0} exp(-k^2/4a^2)/k^2 |S(k)|^2 / 2 * gamma
 *                S(k) = sum_j Z_j exp(i k.r_j), k = 2 pi m / L, |k| <= kmax
 *
 * Parameters: give ewald_tol (target e^{-s^2}) and let ewald_init pick rc,
 * alpha and kmax, or override any of them. alpha = s/rc, kmax = 2 s alpha.
 */

typedef struct {
    /* parameters */
    double L, V;
    double Lz;                   /* md-sim-84: L_z = K L (box_aspect); L_x = L_y = L */
    int    nmaxz;                /* md-sim-84: max |m_z| (= nmax when cubic) */
    int    ncz;                  /* md-sim-84: cells along z (= ncell when cubic) */
    double alpha, rc, rc2, kmax;
    int    nmax;                 /* max |m| per axis */
    double tol;
    int    n;                    /* particle count this context was built for */
    /* k vectors (half space: k and -k counted once, factor 2 folded in) */
    int     nk;
    double *kx, *ky, *kz;        /* [nk] */
    int    *mx, *my, *mz;        /* [nk] integer indices */
    double *kfac;                /* [nk] (4 pi / V) exp(-k^2/4a^2)/k^2 * 2 */
    /* per-particle phase tables exp(i 2 pi m x / L), m = -nmax..nmax */
    double *cx, *sx, *cy, *sy, *cz, *sz;   /* [n * (2 nmax + 1)] */
    /* cell list for the real-space part */
    int     ncell;               /* cells per axis; < 3 -> all pairs, minimum image */
    int    *head, *next;
    /* error estimates (Kolafa-Perram, absolute RMS force per unit gamma) */
    double err_real, err_k;
    /* md-sim-71: Yukawa pair (docs/YUKAWA.txt); 0 = Coulomb. Set with ewald_set_kappa after ewald_init. */
    double kappa;
} EwaldCtx;

/* md-sim-71: switch the context to the Yukawa pair exp(-kappa r)/r (kappa > 0, code units): the k-space
 * factors become (4 pi/V) e^{-(k^2+kappa^2)/4a^2} / (k^2+kappa^2) (x2), the k = 0 term is added, the real
 * space uses md_yukawa_ewald_real_*, and the energy carries the self term of the split and the neutralizing
 * background -2 pi Q^2 / (kappa^2 V) instead of the Coulomb background. alpha, rc, kmax are kept from the
 * Coulomb choice: both Yukawa error terms are those of Coulomb times about e^{-kappa^2/4a^2} <= 1. */
void ewald_set_kappa(EwaldCtx *e, double kappa);

/* Builds the context. tol <= 0 -> 1e-6. alpha_in/rc_in/nmax_in <= 0 -> auto.
 * Returns 0 on success. */
int  ewald_init(EwaldCtx *e, int n, double L, double tol,
                double alpha_in, double rc_in, int nmax_in, const double *charge);
/* md-sim-84: the same for a box L x L x Lz (Lz >= L); ewald_init uses Lz = md_box_lz(L).
 * k = 2 pi (m_x / L, m_y / L, m_z / Lz), |k| <= kmax; rc <= L/2. */
int  ewald_init_box(EwaldCtx *e, int n, double L, double Lz, double tol,
                    double alpha_in, double rc_in, int nmax_in, const double *charge);
void ewald_free(EwaldCtx *e);

/* Forces (overwritten) and, if pe != NULL, the total potential energy.
 * rmin2 = soft-core radius squared, gamma = coupling coefficient. */
void ewald_compute(EwaldCtx *e, const ParticleSystem *ps, Vec3 *force,
                   double rmin2, double gamma, double *pe);

/* md-sim-47: virial tensor W[6] = (xx, yy, zz, xy, xz, yz) of the potential,
 * W_ab = -dU/d(strain_ab) = sum_pairs r_a F_b for a pair potential; the
 * pressure tensor is P_ab V = sum_i m v_a v_b + W_ab. pe (optional) = U. */
void ewald_virial(EwaldCtx *e, const ParticleSystem *ps, double rmin2, double gamma, double W[6], double *pe);

/* Prints the chosen parameters and error estimates. */
void ewald_report(const EwaldCtx *e, FILE *fp, double gamma);

/* Adapters with the compute_forces_cpu signature, so verlet_step can use
 * Ewald unchanged. They use the context registered with ewald_set_active. */
void   ewald_set_active(EwaldCtx *e);
void   compute_forces_ewald(ParticleSystem *ps, Vec3 *force, double box_length,
                            double rmin2, double rmax2, double gamma);
double compute_potential_energy_ewald(ParticleSystem *ps, double box_length,
                                      double rmin2, double rmax2, double gamma);

#endif /* EWALD_H */
