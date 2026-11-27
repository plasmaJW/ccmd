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

    ps.pos[0].x = -1.0; ps.pos[0].y = 0.0; ps.pos[0].z = 0.0;
    ps.pos[1].x =  1.0; ps.pos[1].y = 0.0; ps.pos[1].z = 0.0;
    ps.vel[0].x = ps.vel[0].y = ps.vel[0].z = 0.0;
    ps.vel[1].x = ps.vel[1].y = ps.vel[1].z = 0.0;
    ps.mass[0]   = ps.mass[1]   = 1.0;
    ps.charge[0] = ps.charge[1] = 1.0;

    Vec3 force[2];
    double box_length = 100.0; /* large enough that PBC does not wrap */
    double rmin2      = 0.01;
    double gamma      = 1.0;

    compute_forces_cpu(&ps, force, box_length, rmin2, 1.0e18, gamma);

    /* Hand calculation:
     *   rij    = pos[0] - pos[1] = (-2, 0, 0)
     *   r2     = 4
     *   r      = 2
     *   r2_eff = max(4, 0.01) = 4
     *   coeff  = gamma * charge[0] * charge[1] = 1.0 * 1.0 * 1.0 = 1.0
     *   f      = coeff / (r2_eff * r) = 1.0 / (4 * 2) = 0.125
     *   F_on_0 = f * rij = 0.125 * (-2,0,0) = (-0.25, 0, 0)
     *   F_on_1 = -F_on_0 = (0.25, 0, 0)          (Newton's third law)
     */
    double expected_fx0 = -0.25;
    double expected_fx1 =  0.25;

    int failed = 0;

    if (fabs(force[0].x - expected_fx0) > 1e-9) {
        printf("FAIL: force[0].x = %.9f, expected %.9f\n", force[0].x, expected_fx0);
        failed = 1;
    }
    if (fabs(force[1].x - expected_fx1) > 1e-9) {
        printf("FAIL: force[1].x = %.9f, expected %.9f\n", force[1].x, expected_fx1);
        failed = 1;
    }
    if (fabs(force[0].y) > 1e-9 || fabs(force[0].z) > 1e-9) {
        printf("FAIL: force[0] has nonzero y/z component (%.9f, %.9f)\n", force[0].y, force[0].z);
        failed = 1;
    }

    particle_system_free(&ps);

    if (failed) {
        return 1;
    }

    printf("PASS: 2-particle soft-core force matches hand calculation\n");
    return 0;
}
