#ifndef FMM_H
#define FMM_H
/* Fast multipole method, CPU reference (FMM milestone M2). docs/FMM.txt.
 *
 * Pure Coulomb far field in complex solid harmonics (src/fmm_core.h), uniform
 * octree, soft-core pair force in the near field (force_core.h, the same
 * function every other force method uses).
 *
 * periodic = 1: cubic box [0, L)^3 with images in all directions, uniform
 *   neutralizing background, tinfoil boundary -- the same problem the Ewald
 *   solver (ewald.h) solves, so the forces agree with Ewald to the expansion
 *   accuracy, and the energy agrees exactly in convention (same constants).
 *   The tree covers the box and its (2 ws + 1)^3 nearest images; everything
 *   farther is one M2L with the lattice tensor T (fmm_lattice_tensor) applied
 *   to the box multipole, plus the background term (2 pi / 3V) sum q |x-x_j|^2.
 * periodic = 0: free space (no images, no background), the box is the
 *   bounding cube of the particles -- for tests against the direct sum.
 *
 * ws (well-separatedness): cells closer than ws+1 cells interact directly
 * (P2P at the leaves); ws = 1 or 2.
 */
#include <stdio.h>
#include "types.h"
#include "particle.h"
#include "../src/fmm_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int p, ws, periodic, lev;        /* lev = leaf level, 8^lev leaves */
    double L;                        /* box side (periodic); free: set per call */
    int K;                           /* md-sim-84: K cubic roots along z (box L x L x K L); 1 = cubic */
    double Lz;                       /* md-sim-84: K L */
    int n;
    /* lattice tensor (periodic), order 2p, index FMM_IDX; T[0] = c0.
     * md-sim-84: K tensors, T + delta * FMM_NC(2p) for root pairs with (t - s) mod K = delta */
    fmm_c *T;
    double xi;                       /* Ewald self constant lim (psi(r) - 1/r) */
    /* work arrays */
    int nc_total;                    /* cells over all levels */
    int *lev_off;                    /* first cell of each level in M/Lc */
    fmm_c *M, *Lc;                   /* [nc_total * FMM_NC(p)] */
    int *order, *leaf_start, *pleaf;
    double *u;                       /* box-frame positions [3n] (sorted order) */
    double *phi, *grad;              /* far-field potential, gradient, sorted order */
    double *fnear;                   /* near-field (P2P) force, sorted order */
    /* timings of the last call, seconds: P2M+M2M, M2L+L2L, L2P, P2P, total */
    double t_up, t_m2l, t_down, t_p2p, t_total;
} FmmCtx;

/* leaf_level < 0: chosen for ~ leaf_target particles per leaf (default 64);
 * leaf_level >= 0: that level (0 = no tree: P2P over the near block only).
 * Returns 0 on success. */
int  fmm_init(FmmCtx *f, int n, int p, int ws, int periodic, double L, int leaf_level, int leaf_target);
/* md-sim-84: periodic box L x L x K L (K >= 1 cubic roots along z; K = 1 is fmm_init). The leaf
 * level counts particles per root (n / K). docs/BOX_ASPECT.txt */
int  fmm_init_box(FmmCtx *f, int n, int p, int ws, int periodic, double L, int K, int leaf_level, int leaf_target);
void fmm_free(FmmCtx *f);

/* force (overwritten) = gamma * q_i * (field from all others, soft core in
 * the near field); *pe (if not NULL) = total potential energy, Ewald
 * convention when periodic. */
void fmm_compute(FmmCtx *f, const ParticleSystem *ps, Vec3 *force, double rmin2, double gamma, double *pe);

/* md_sim adapters (backend=cpu), as compute_forces_ewald */
void   fmm_set_active(FmmCtx *f);
void   compute_forces_fmm(ParticleSystem *ps, Vec3 *force, double box_length, double rmin2, double rmax2, double gamma);
double compute_potential_energy_fmm(ParticleSystem *ps, double box_length, double rmin2, double rmax2, double gamma);

/* lattice tensor of order pp for a cubic box of side L: T_n^m = sum over
 * images s = nL with max|n_a| > ws of I_n^m(s), Ewald-regularized for the
 * conditionally convergent low degrees (tinfoil, k = 0 removed); T_0^0 = c0,
 * the constant of the far part. alpha <= 0 -> 0.8/L. *xi = Ewald self
 * constant (for L = 1: -2.837297...). Returns 0. */
int  fmm_lattice_tensor(int pp, int ws, double L, double alpha, fmm_c *T, double *xi);
/* md-sim-84: the far operator between two of the K roots of a box L x L x K L, delta = (t - s) mod K
 * (src/fmm_lattice.c). *xi is set for delta = 0 only. */
int  fmm_lattice_tensor_box(int pp, int ws, double L, int K, int delta, double alpha, fmm_c *T, double *xi);

#ifdef __cplusplus
}
#endif

#endif /* FMM_H */
