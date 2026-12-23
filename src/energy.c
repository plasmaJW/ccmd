#include <math.h>
#include "energy.h"
#include "force_core.h"
#include "force.h"   /* md-sim-71: md_force_yukawa_kappa */   /* same potential the force is derived from */

double compute_kinetic_energy(ParticleSystem *ps)
{
    double ke = 0.0;
    for (int i = 0; i < ps->n; i++) {
        double v2 = ps->vel[i].x * ps->vel[i].x
                  + ps->vel[i].y * ps->vel[i].y
                  + ps->vel[i].z * ps->vel[i].z;
        ke += 0.5 * ps->mass[i] * v2;
    }
    return ke;
}

double compute_potential_energy_cpu(ParticleSystem *ps, double box_length,
                                     double rmin2, double rmax2, double gamma)
{
    /* The potential is SHIFTED by its value at the cutoff, V -> V - V(rmax),
     * so that V is continuous (and zero) at rmax. This makes F = -grad V hold
     * everywhere, which is what energy conservation actually requires: with an
     * unshifted potential the pair energy jumps by coeff/rmax each time a pair
     * crosses rmax, and the resulting drift does NOT shrink with dt. Measured
     * at rmax=0.5L: unshifted |dE/E| ~ 4e-3 flat across dt = 4e-3 down to
     * 5e-4, shifted ~1e-6.
     *
     * With no cutoff (rmax2 at its huge sentinel) the shift is ~1e-9 per pair
     * and, since no pair ever crosses the cutoff, it is a constant offset that
     * cannot affect any energy DIFFERENCE -- so this is safe to apply always.
     *
     * This also matches the convention of the previous Fortran code
     * (Fcalc2.cuf computes 1/r - 1/rmax), which matters when comparing the two:
     * absolute potential energies are otherwise not comparable at all. */
    double rmax = sqrt(rmax2);
    double pe = 0.0;
    const double kappa = md_force_yukawa_kappa();
    if (kappa > 0.0) {   /* md-sim-71: Yukawa, shifted at rmax, plus the neutralizing background (docs/YUKAWA.txt) */
        const double es = exp(-kappa * rmax) / rmax;
        double q = 0.0;
        for (int i = 0; i < ps->n; i++) {
            q += ps->charge[i];
            for (int j = i + 1; j < ps->n; j++) {
                double dx = md_min_image(ps->pos[i].x - ps->pos[j].x, box_length);
                double dy = md_min_image(ps->pos[i].y - ps->pos[j].y, box_length);
                double dz = md_min_image(ps->pos[i].z - ps->pos[j].z, md_box_lz(box_length));   /* md-sim-84 */
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > rmax2) continue;
                double c = gamma * ps->charge[i] * ps->charge[j];
                pe += md_yukawa_potential(r2, rmin2, kappa, c, c * es);
            }
        }
        return pe + gamma * q * q * md_yukawa_background(kappa, md_box_volume(box_length));
    }

    for (int i = 0; i < ps->n; i++) {
        for (int j = i + 1; j < ps->n; j++) {
            double dx = ps->pos[i].x - ps->pos[j].x;
            double dy = ps->pos[i].y - ps->pos[j].y;
            double dz = ps->pos[i].z - ps->pos[j].z;

            dx = md_min_image(dx, box_length);
            dy = md_min_image(dy, box_length);
            dz = md_min_image(dz, md_box_lz(box_length));   /* md-sim-84 */

            double r2 = dx * dx + dy * dy + dz * dz;

            if (r2 > rmax2) {
                continue; /* beyond cutoff: contributes zero potential */
            }

            double coeff = gamma * ps->charge[i] * ps->charge[j];

            pe += md_softcore_potential(r2, rmin2, coeff, coeff / rmax);
        }
    }
    return pe;
}

double compute_total_energy_cpu(ParticleSystem *ps, double box_length,
                                 double rmin2, double rmax2, double gamma)
{
    return compute_kinetic_energy(ps)
         + compute_potential_energy_cpu(ps, box_length, rmin2, rmax2, gamma);
}

double compute_energy_health(ParticleSystem *ps, double energy0, double box_length,
                              double rmin2, double rmax2, double gamma)
{
    double u = compute_potential_energy_cpu(ps, box_length, rmin2, rmax2, gamma);
    double k = compute_kinetic_energy(ps);
    if (k <= 0.0) {
        return 1.0;
    }
    double r2 = (energy0 - u) / k;
    if (r2 <= 0.0) {
        return -1.0;   /* U has exceeded the total energy -- see energy.h */
    }
    return sqrt(r2);
}
