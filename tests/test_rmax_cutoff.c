#include <stdio.h>
#include <math.h>
#include "types.h"
#include "particle.h"
#include "force.h"

int main(void)
{
    ParticleSystem ps;
    if (particle_system_alloc(&ps, 2) != 0) {
        fprintf(stderr, "Error: allocation failed\n");
        return 1;
    }

    ps.pos[0].x = -3.0; ps.pos[0].y = 0.0; ps.pos[0].z = 0.0;
    ps.pos[1].x =  3.0; ps.pos[1].y = 0.0; ps.pos[1].z = 0.0;
    ps.vel[0].x = ps.vel[0].y = ps.vel[0].z = 0.0;
    ps.vel[1].x = ps.vel[1].y = ps.vel[1].z = 0.0;
    ps.mass[0]   = ps.mass[1]   = 1.0;
    ps.charge[0] = ps.charge[1] = 1.0;

    Vec3 force[2];
    double box_length = 1000.0;
    double rmin2      = 0.01;
    double gamma      = 1.0;
    /* separation = 6, so separation^2 = 36 */

    int failed = 0;

    /* rmax2 = 25 (rmax = 5) < separation^2 (36) -> beyond cutoff -> force must be exactly zero */
    compute_forces_cpu(&ps, force, box_length, rmin2, 25.0, gamma);
    if (fabs(force[0].x) > 1e-12 || fabs(force[0].y) > 1e-12 || fabs(force[0].z) > 1e-12
        || fabs(force[1].x) > 1e-12 || fabs(force[1].y) > 1e-12 || fabs(force[1].z) > 1e-12) {
        printf("FAIL: expected zero force beyond r_max, got force[0]=(%.3e,%.3e,%.3e)\n",
               force[0].x, force[0].y, force[0].z);
        failed = 1;
    }

    /* rmax2 = 100 (rmax = 10) > separation^2 (36) -> within cutoff -> normal repulsive force */
    compute_forces_cpu(&ps, force, box_length, rmin2, 100.0, gamma);
    if (force[0].x > -1e-9) {
        printf("FAIL: expected nonzero repulsive force within r_max, got force[0].x=%.6f\n", force[0].x);
        failed = 1;
    }
    /* and it should match the no-cutoff result exactly (same as compute_forces_cpu with huge rmax2) */
    Vec3 force_no_cutoff[2];
    compute_forces_cpu(&ps, force_no_cutoff, box_length, rmin2, 1.0e18, gamma);
    if (fabs(force[0].x - force_no_cutoff[0].x) > 1e-12) {
        printf("FAIL: force within r_max should match the uncut force exactly\n");
        failed = 1;
    }

    particle_system_free(&ps);

    if (failed) {
        return 1;
    }

    printf("PASS: r_max cutoff zeroes force beyond cutoff, leaves force within it unchanged\n");
    return 0;
}
