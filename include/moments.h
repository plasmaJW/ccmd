#ifndef MOMENTS_H
#define MOMENTS_H

#include "types.h"
#include "particle.h"

/* Fluid moments computed from the particle ensemble, treating it as a
 * fluid element -- the bridge between MD (microscopic) and fluid-level
 * (macroscopic) observables like temperature and flow velocity.
 *
 * Both are MASS-WEIGHTED so that once multiple species exist (different
 * masses), a few heavy particles don't get counted the same as many
 * light ones -- this matches the physical definition of bulk velocity
 * and temperature for a mixture.
 */

/* Mass-weighted mean velocity (bulk flow / flux):
 *   <v> = sum_i(m_i * v_i) / sum_i(m_i)
 */
Vec3 compute_mean_velocity(ParticleSystem *ps);

/* Temperature from the mass-weighted second moment of the PECULIAR
 * velocity (velocity relative to the bulk flow, so bulk motion isn't
 * counted as thermal energy):
 *   (1/2) sum_i m_i (v_i - <v>)^2 = (3/2) N kB T
 *   => T = sum_i m_i (v_i - <v>)^2 / (3 * N * kB)
 *
 * With KB = 1.0 (see constants.h), what this returns is kB*T in energy
 * units -- the plasma-physics convention (e.g. eV) rather than Kelvin.
 * If you ever need actual Kelvin, divide the result by the physical
 * Boltzmann constant instead of changing KB here.
 */
double compute_temperature(ParticleSystem *ps);

/* Same two quantities, restricted to the particles of one species
 * (ps->species_id[i] == species_id).
 *
 * These exist because a multi-species run is interesting precisely when
 * the species are NOT in equilibrium with each other -- e.g. a
 * temperature-relaxation run starts them at different temperatures and
 * watches them converge. compute_temperature() above averages over
 * everything and would hide exactly that.
 *
 * Each species' temperature is measured about ITS OWN mean velocity, so
 * a species drifting as a whole does not register as thermal energy.
 * Returns 0.0 if no particle carries the requested species_id.
 */
Vec3   compute_species_mean_velocity(ParticleSystem *ps, int species_id);
double compute_species_temperature(ParticleSystem *ps, int species_id);

#endif /* MOMENTS_H */
