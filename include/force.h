#ifndef FORCE_H
#define FORCE_H

#include "types.h"
#include "particle.h"

/* Soft-core pairwise force between two particles separated by rij.
 * r2     = |rij|^2 (already computed by caller, avoids recomputation)
 * rmin2  = soft-core cutoff squared
 * coeff  = pair coupling coefficient, i.e. gamma * charge_i * charge_j
 *          (computed by the caller from per-particle charges -- see
 *          compute_forces_cpu)
 *
 * Formula (fixed, see decisions-and-learnings.md):
 *   r2_eff = max(r2, rmin2)
 *   r      = sqrt(r2)          <-- NOTE: uses raw r, not r_eff, in denominator
 *   f      = coeff / (r2_eff * r)
 *   F      = f * rij
 *
 * This exact form must be used everywhere (force AND energy kernels) --
 * mixing r vs r2 in different stages was the root cause of the ~3.6%
 * accuracy bug in the previous codebase.
 */
Vec3 softcore_force(Vec3 rij, double r2, double rmin2, double coeff);

/* Computes total force on every particle from all pairwise interactions.
 * Pair coefficient for particles i,j is gamma * charge[i] * charge[j] --
 * this is what makes multiple species (different charges) "just work"
 * once init.c starts assigning more than one species' worth of charges.
 *
 * Pairs with separation beyond sqrt(rmax2) contribute zero force (hard
 * cutoff, see CutoffCoulombForce.pdf) -- this both bounds the number of
 * particles considered per force evaluation and matches the previous
 * codebase's r_max truncation. Set rmax2 to a value much larger than
 * box_length^2 to effectively disable the cutoff.
 *
 * Applies minimum-image periodic boundary conditions and Newton's third
 * law (each pair computed once, force applied to both particles).
 *
 * force[] must already be allocated with ps->n entries; it is
 * overwritten (not accumulated into) by this call.
 */
/* md-sim-71: Yukawa pair for the CPU all-pairs force and potential (and the GPU host code reads it):
 * kappa in code length units, 0 = Coulomb (default). Set once by main (docs/YUKAWA.txt). */
void   md_force_set_yukawa(double kappa);
double md_force_yukawa_kappa(void);

void compute_forces_cpu(ParticleSystem *ps, Vec3 *force,
                         double box_length, double rmin2, double rmax2, double gamma);

/* force_method=images: explicit periodic images within a sphere of radius
 * sqrt(rmax2), shifted potential -- the previous Fortran code's scheme (see
 * md_images_force in force_core.h). Newton's third law, CPU, O(N^2 nimg^3). */
void compute_forces_images_cpu(ParticleSystem *ps, Vec3 *force,
                               double box_length, double rmin2, double rmax2, double gamma);
double compute_potential_energy_images_cpu(ParticleSystem *ps, double box_length,
                                           double rmin2, double rmax2, double gamma);

#endif /* FORCE_H */
