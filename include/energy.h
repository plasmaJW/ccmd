#ifndef ENERGY_H
#define ENERGY_H

#include "particle.h"

/* Kinetic energy: sum_i (1/2) m_i |v_i|^2 */
double compute_kinetic_energy(ParticleSystem *ps);

/* Potential energy from all pairwise soft-core interactions, using the
 * SAME r2_eff = max(r2, rmin2) split and rmax2 hard cutoff as
 * compute_forces_cpu (see force.h) so that energy and force stay
 * consistent -- mixing them was exactly the bug noted in
 * decisions-and-learnings.md.
 *
 *   coeff = gamma * charge_i * charge_j
 *   r     = sqrt(r2), rmin = sqrt(rmin2)
 *
 *   r > rmax (beyond cutoff):      V(r) = 0
 *   rmin <= r <= rmax:             V(r) = coeff / r          (standard Coulomb)
 *   r <  rmin (inside soft core):  V(r) = 2*coeff/rmin - coeff*r/rmin2
 *     (linear in r, continuous with the r>=rmin branch at r=rmin, and
 *      its derivative matches the constant-magnitude force used inside
 *      the soft core -- this is the "linear soft-core potential" noted
 *      in decisions-and-learnings.md)
 *
 * Note: a hard cutoff at r_max introduces a small energy discontinuity
 * exactly as a pair crosses the cutoff (the potential isn't shifted to
 * zero at r_max) -- this is the standard, expected tradeoff for cutoff
 * schemes and matches the previous codebase's approach.
 */
double compute_potential_energy_cpu(ParticleSystem *ps, double box_length,
                                     double rmin2, double rmax2, double gamma);

/* The factor the previous Fortran code multiplied every velocity by, each
 * step, to force the total energy back to its initial value:
 *
 *     r = sqrt((E0 - U) / K)
 *
 * Here it is REPORTED, NOT APPLIED -- as a health indicator. Applying it
 * cannot improve the physics: it forces K = E0 - U by construction, which
 * makes the temperature a derived function of U rather than an independent
 * measurement, so it can no longer reveal an error in U -- it hides one. And
 * the whole energy error lands on the kinetic term alone, amplified by the
 * leverage E/K (about 8 for a non-neutral run at Gamma=1).
 *
 * Read it instead as a diagnostic: r should sit at 1 to roundoff. It is the
 * factor that would restore E0, not E/E0, so the sign is the opposite of what
 * one may expect: E - E0 = K (1 - r^2). r < 1 means energy was GAINED, r > 1
 * that it was lost. The right response to a drift is to fix its cause (smaller
 * dt, consistent cutoff), not to paper over it. (comment corrected md-sim-88)
 *
 * Returns -1.0 if U has exceeded E0, which would make r imaginary; that is
 * itself a sign something is badly wrong.
 */
double compute_energy_health(ParticleSystem *ps, double energy0, double box_length,
                              double rmin2, double rmax2, double gamma);

/* Convenience: kinetic + potential. */
double compute_total_energy_cpu(ParticleSystem *ps, double box_length,
                                 double rmin2, double rmax2, double gamma);

#endif /* ENERGY_H */
