#ifndef PARTICLE_H
#define PARTICLE_H

#include "types.h"

/* Full particle ensemble state.
 *
 * mass and charge are stored PER PARTICLE (not as single global values)
 * specifically so that multiple species can coexist later without any
 * structural change: a second species is just more particles with a
 * different mass/charge, assigned during initialization. Right now
 * every particle happens to share the same species (1-species stage),
 * but nothing here assumes that.
 */
typedef struct {
    int     n;
    Vec3   *pos;
    Vec3   *vel;
    double *mass;
    double *charge;
    int    *species_id;  /* which species each particle belongs to.
                          * Needed for PER-SPECIES diagnostics: two species
                          * can sit at different temperatures (that is the
                          * whole point of a relaxation run), and a single
                          * global temperature would average that away.
                          * Forces/integration never read this -- they only
                          * need mass and charge. */
} ParticleSystem;

/* Allocates pos/vel/mass/charge/species_id arrays for n particles.
 * Returns 0 on success, -1 on allocation failure (partial allocations
 * are freed before returning).
 */
int particle_system_alloc(ParticleSystem *ps, int n);

/* Frees all arrays owned by ps and zeroes its fields. Safe to call on
 * an already-freed (zeroed) ParticleSystem. */
void particle_system_free(ParticleSystem *ps);

#endif /* PARTICLE_H */
