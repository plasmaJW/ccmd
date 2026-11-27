#ifndef INIT_H
#define INIT_H

#include "particle.h"
#include "params.h"

/* Mode 1: uniform random positions within the box + Maxwellian velocity
 * distribution per species. Allocates ps internally (caller must call
 * particle_system_free when done). Not run through a thermostat, so
 * this is a starting condition to relax/equilibrate from -- not a
 * realistic snapshot by itself.
 *
 * species[0..num_species-1] gives each species' particle count, mass,
 * charge, and temperature (used as the Maxwellian spread). Total
 * particle count is the sum of species[i].count.
 *
 * Returns 0 on success, -1 on failure (invalid species config or
 * allocation failure).
 */
int init_particles_random_maxwellian(ParticleSystem *ps, const SpeciesParams *species,
                                      int num_species, double box_length,
                                      unsigned int seed);

/* Mode 2: reads per-particle pos/vel/mass/charge from filename.
 * Expected format: first line is the particle count N, followed by N
 * lines of "x y z vx vy vz mass charge" (whitespace-separated).
 * Allocates ps internally (caller must call particle_system_free).
 *
 * Returns 0 on success, -1 if the file is missing or malformed.
 */
int init_particles_from_file(ParticleSystem *ps, const char *filename);

/* Dispatches to one of the two functions above based on
 * params->init_mode. This is what main.c should call. */
int init_particles(const SimParams *params, ParticleSystem *ps);

/* Adds species[k].drift to the velocity of every particle with species_id k.
 * Called after init_particles, so it works the same for random, file and
 * fortran_dump starts. Returns the number of species that had a non-zero
 * drift (0 means nothing was changed). */
int apply_species_drift(const SimParams *params, ParticleSystem *ps);

#endif /* INIT_H */
