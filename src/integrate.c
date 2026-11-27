#include "integrate.h"

void verlet_step(ParticleSystem *ps, Vec3 *force, Vec3 *force_new,
                  double dt,
                  void (*compute_forces)(ParticleSystem *, Vec3 *, double, double, double, double),
                  double box_length, double rmin2, double rmax2, double gamma)
{
    int n = ps->n;

    /* x(t+dt) = x(t) + v(t)*dt + 0.5*a(t)*dt^2, a = F/m (per-particle mass) */
    for (int i = 0; i < n; i++) {
        double inv_m = 1.0 / ps->mass[i];
        ps->pos[i].x += ps->vel[i].x * dt + 0.5 * force[i].x * inv_m * dt * dt;
        ps->pos[i].y += ps->vel[i].y * dt + 0.5 * force[i].y * inv_m * dt * dt;
        ps->pos[i].z += ps->vel[i].z * dt + 0.5 * force[i].z * inv_m * dt * dt;
    }

    /* recompute forces at the new positions */
    compute_forces(ps, force_new, box_length, rmin2, rmax2, gamma);

    /* v(t+dt) = v(t) + 0.5*(a(t) + a(t+dt))*dt */
    for (int i = 0; i < n; i++) {
        double inv_m = 1.0 / ps->mass[i];
        ps->vel[i].x += 0.5 * (force[i].x + force_new[i].x) * inv_m * dt;
        ps->vel[i].y += 0.5 * (force[i].y + force_new[i].y) * inv_m * dt;
        ps->vel[i].z += 0.5 * (force[i].z + force_new[i].z) * inv_m * dt;
    }
}
