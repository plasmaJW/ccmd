#include <math.h>
#include "force.h"
#include "force_core.h"

Vec3 softcore_force(Vec3 rij, double r2, double rmin2, double coeff)
{
    /* math lives in force_core.h, shared verbatim with the CUDA kernel */
    double f = md_softcore_factor(r2, rmin2, coeff);

    Vec3 force;
    force.x = f * rij.x;
    force.y = f * rij.y;
    force.z = f * rij.z;
    return force;
}

static double g_kappa = 0.0;   /* md-sim-71 */
void   md_force_set_yukawa(double kappa) { g_kappa = kappa > 0.0 ? kappa : 0.0; }
double md_force_yukawa_kappa(void) { return g_kappa; }

/* md-sim-71: the same loop with the Yukawa pair */
static void forces_yukawa_cpu(ParticleSystem *ps, Vec3 *force, double box_length, double rmin2, double rmax2,
                              double gamma)
{
    const int n = ps->n;
    const double lz = md_box_lz(box_length);   /* md-sim-84 */
    for (int i = 0; i < n; i++) force[i].x = force[i].y = force[i].z = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            double dx = md_min_image(ps->pos[i].x - ps->pos[j].x, box_length);
            double dy = md_min_image(ps->pos[i].y - ps->pos[j].y, box_length);
            double dz = md_min_image(ps->pos[i].z - ps->pos[j].z, lz);
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > rmax2) continue;
            double f = md_yukawa_factor(r2, rmin2, g_kappa, gamma * ps->charge[i] * ps->charge[j]);
            force[i].x += f * dx; force[i].y += f * dy; force[i].z += f * dz;
            force[j].x -= f * dx; force[j].y -= f * dy; force[j].z -= f * dz;
        }
}

void compute_forces_cpu(ParticleSystem *ps, Vec3 *force,
                         double box_length, double rmin2, double rmax2, double gamma)
{
    int n = ps->n;
    const double lz = md_box_lz(box_length);   /* md-sim-84 */
    if (g_kappa > 0.0) { forces_yukawa_cpu(ps, force, box_length, rmin2, rmax2, gamma); return; }

    for (int i = 0; i < n; i++) {
        force[i].x = 0.0;
        force[i].y = 0.0;
        force[i].z = 0.0;
    }

    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            Vec3 rij;
            rij.x = ps->pos[i].x - ps->pos[j].x;
            rij.y = ps->pos[i].y - ps->pos[j].y;
            rij.z = ps->pos[i].z - ps->pos[j].z;

            /* minimum image convention for periodic boundary conditions */
            rij.x = md_min_image(rij.x, box_length);
            rij.y = md_min_image(rij.y, box_length);
            rij.z = md_min_image(rij.z, lz);   /* md-sim-84: L_z = K L */

            double r2 = rij.x * rij.x + rij.y * rij.y + rij.z * rij.z;

            if (r2 > rmax2) {
                continue; /* beyond interaction range: contributes zero force */
            }

            double coeff = gamma * ps->charge[i] * ps->charge[j];
            Vec3 fij = softcore_force(rij, r2, rmin2, coeff);

            /* Newton's third law: apply once, use on both particles */
            force[i].x += fij.x;
            force[i].y += fij.y;
            force[i].z += fij.z;

            force[j].x -= fij.x;
            force[j].y -= fij.y;
            force[j].z -= fij.z;
        }
    }
}

void compute_forces_images_cpu(ParticleSystem *ps, Vec3 *force,
                               double box_length, double rmin2, double rmax2, double gamma)
{
    int n = ps->n, nimg = md_image_shells(rmax2, box_length);
    const double lz = md_box_lz(box_length);   /* md-sim-84 */
    const int nimgz = md_image_shells(rmax2, lz);
    for (int i = 0; i < n; i++) force[i].x = force[i].y = force[i].z = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double dx = md_min_image(ps->pos[i].x - ps->pos[j].x, box_length);
            double dy = md_min_image(ps->pos[i].y - ps->pos[j].y, box_length);
            double dz = md_min_image(ps->pos[i].z - ps->pos[j].z, lz);
            double fx = 0.0, fy = 0.0, fz = 0.0;
            md_images_force_box(dx, dy, dz, box_length, lz, nimg, nimgz, rmin2, rmax2,
                            gamma * ps->charge[i] * ps->charge[j], &fx, &fy, &fz);
            force[i].x += fx; force[i].y += fy; force[i].z += fz;
            force[j].x -= fx; force[j].y -= fy; force[j].z -= fz;
        }
    }
}

double compute_potential_energy_images_cpu(ParticleSystem *ps, double box_length,
                                           double rmin2, double rmax2, double gamma)
{
    int n = ps->n, nimg = md_image_shells(rmax2, box_length);
    const double lz = md_box_lz(box_length);   /* md-sim-84 */
    const int nimgz = md_image_shells(rmax2, lz);
    double inv_rmax = 1.0 / sqrt(rmax2), pe = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double dx = md_min_image(ps->pos[i].x - ps->pos[j].x, box_length);
            double dy = md_min_image(ps->pos[i].y - ps->pos[j].y, box_length);
            double dz = md_min_image(ps->pos[i].z - ps->pos[j].z, lz);
            double c = gamma * ps->charge[i] * ps->charge[j];
            pe += md_images_potential_box(dx, dy, dz, box_length, lz, nimg, nimgz, rmin2, rmax2, c, c * inv_rmax);
        }
    }
    return pe;
}
