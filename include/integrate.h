#ifndef INTEGRATE_H
#define INTEGRATE_H

#include "types.h"
#include "particle.h"

/* Advances ps->pos/ps->vel by one timestep using velocity Verlet
 * integration, with per-particle mass (ps->mass[i]).
 *
 * force      = forces at time t (input; must be pre-computed)
 * force_new  = scratch buffer, filled with forces at time t+dt (output)
 * compute_forces = function pointer to whichever force routine is active
 *                  (compute_forces_cpu for now; a GPU version can be
 *                  swapped in later behind the same signature)
 *
 * After calling this, the caller is responsible for swapping the force
 * and force_new buffers before the next step (see main.c).
 */
void verlet_step(ParticleSystem *ps, Vec3 *force, Vec3 *force_new,
                  double dt,
                  void (*compute_forces)(ParticleSystem *, Vec3 *, double, double, double, double),
                  double box_length, double rmin2, double rmax2, double gamma);

#endif /* INTEGRATE_H */
