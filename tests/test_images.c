/* force_method=images (explicit periodic images inside a sphere, the
 * previous Fortran code's scheme):
 *  1. rmax <= L/2: identical to minimum image with the same cutoff (exactly).
 *  2. rmax = 1.5 L: F = -dU/dx (central differences) and sum F = 0.
 *  3. Larger spheres approach the Ewald force (printed, informational). */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "force.h"
#include "energy.h"
#include "ewald.h"

int main(void)
{
    int n = 128, fail = 0;
    double L = cbrt((double)n), gamma = 0.5, rmin2 = 1e-4;
    ParticleSystem ps;
    particle_system_alloc(&ps, n);
    srand(3);
    for (int i = 0; i < n; i++) {
        ps.pos[i].x = L * (rand() / (RAND_MAX + 1.0) - 0.5);
        ps.pos[i].y = L * (rand() / (RAND_MAX + 1.0) - 0.5);
        ps.pos[i].z = L * (rand() / (RAND_MAX + 1.0) - 0.5);
        ps.mass[i] = 1; ps.charge[i] = 1; ps.species_id[i] = 0;
    }
    Vec3 *a = malloc(sizeof(Vec3) * n), *b = malloc(sizeof(Vec3) * n);

    double r2 = (0.4 * L) * (0.4 * L), d = 0;
    compute_forces_cpu(&ps, a, L, rmin2, r2, gamma);
    compute_forces_images_cpu(&ps, b, L, rmin2, r2, gamma);
    for (int i = 0; i < n; i++) d = fmax(d, fabs(a[i].x - b[i].x) + fabs(a[i].y - b[i].y) + fabs(a[i].z - b[i].z));
    double du = fabs(compute_potential_energy_cpu(&ps, L, rmin2, r2, gamma)
                     - compute_potential_energy_images_cpu(&ps, L, rmin2, r2, gamma));
    printf("  rmax=0.4L: max |F_images - F_minimage| = %.2e, |dU| = %.2e\n", d, du);
    if (d > 1e-12 || du > 1e-10) fail = 1;

    r2 = (1.5 * L) * (1.5 * L);
    compute_forces_images_cpu(&ps, a, L, rmin2, r2, gamma);
    double worst = 0, sx = 0, sy = 0, sz = 0;
    for (int i = 0; i < n; i++) { sx += a[i].x; sy += a[i].y; sz += a[i].z; }
    for (int t = 0; t < 3; t++) {
        int i = 11 * t + 1;
        double h = 1e-5, x0 = ps.pos[i].y;
        ps.pos[i].y = x0 + h; double up = compute_potential_energy_images_cpu(&ps, L, rmin2, r2, gamma);
        ps.pos[i].y = x0 - h; double um = compute_potential_energy_images_cpu(&ps, L, rmin2, r2, gamma);
        ps.pos[i].y = x0;
        worst = fmax(worst, fabs(-(up - um) / (2 * h) - a[i].y) / fmax(1.0, fabs(a[i].y)));
    }
    printf("  rmax=1.5L: |sum F| = %.2e, max |F + dU/dy| = %.2e\n", sqrt(sx * sx + sy * sy + sz * sz), worst);
    if (worst > 1e-6 || sqrt(sx * sx + sy * sy + sz * sz) > 1e-10) fail = 1;

    EwaldCtx e;
    ewald_init(&e, n, L, 1e-10, 0, 0, 0, ps.charge);
    ewald_compute(&e, &ps, b, rmin2, gamma, NULL);
    printf("  RMS |F_images - F_ewald| (informational):");
    for (double rb = 0.5; rb <= 3.01; rb += 0.5) {
        compute_forces_images_cpu(&ps, a, L, rmin2, (rb * L) * (rb * L), gamma);
        double s = 0; for (int i = 0; i < n; i++) s += pow(a[i].x - b[i].x, 2) + pow(a[i].y - b[i].y, 2) + pow(a[i].z - b[i].z, 2);
        printf("  %.1fL: %.3f", rb, sqrt(s / n));
    }
    printf("\n");
    ewald_free(&e); free(a); free(b); particle_system_free(&ps);
    printf(fail ? "FAIL: explicit images\n" : "PASS: explicit images (= minimum image for rmax<=L/2, F=-dU/dx, momentum)\n");
    return fail;
}
