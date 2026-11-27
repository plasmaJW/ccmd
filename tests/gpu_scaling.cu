/* Sweeps particle count to find where the GPU leaves the launch-bound /
 * underutilized regime and starts scaling as O(N^2) like the algorithm
 * actually does.
 *
 * Why this exists: the earlier benchmarks showed the kernel scaling
 * LINEARLY with N up to about 16384 (4x the particles cost 4x the time,
 * not 16x). That means the device was not saturated and the measured
 * speedup over CPU was still improving with N -- so none of those points
 * tell us the steady-state cost per particle-pair. This sweep pushes N
 * until the exponent approaches 2 and reports the local exponent between
 * consecutive sizes.
 *
 * CORRECTNESS AT LARGE N: a CPU reference is not an option here -- a
 * single CPU force evaluation at N = 262144 would take on the order of
 * ten minutes. Instead this uses a self-check that needs no reference:
 * the kernel computes every ORDERED pair, and min-image displacement and
 * the force factor are exactly antisymmetric under i<->j, so f_ij and
 * f_ji are exact negatives and the total force over all particles must
 * cancel to summation roundoff. Verified on CPU at N=4000 with mixed
 * charges: |sum F| / max|F_i| came out at 2e-15 (no cutoff) and 7e-15
 * (rmax = 0.5L). A kernel with an indexing, tiling or boundary bug would
 * almost certainly break that cancellation.
 *
 * Usage:  ./tests/gpu_scaling [max_N]        (default 262144)
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>

extern "C" {
#include "params.h"
#include "particle.h"
#include "init.h"
#include "gpu_ctx.h"
#include "gpu_force.h"
#include "gpu_integrate.h"
}

static double wall_seconds(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
}

/* Returns 0 on success, 1 if the self-check failed, -1 on a CUDA/alloc error.
 * ms_out receives the measured milliseconds per full Verlet step. */
static int run_size(int n, double *ms_out)
{
    SpeciesParams sp[2];
    sp[0].count = n / 2;     sp[0].mass = 1.0; sp[0].charge =  1.0; sp[0].temperature = 1.0;
    sp[1].count = n - n / 2; sp[1].mass = 4.0; sp[1].charge = -2.0; sp[1].temperature = 0.25;

    double L     = cbrt((double)n);
    double gamma = 0.5;              /* Gamma = 1 */
    double rmin2 = 0.01 * 0.01;
    double rmax2 = 1.0e18;           /* no cutoff: the honest O(N^2) cost */
    double dt    = 0.002;

    ParticleSystem ps;
    if (init_particles_random_maxwellian(&ps, sp, 2, L, 4242u) != 0) {
        fprintf(stderr, "  N=%d: host init failed\n", n);
        return -1;
    }

    GpuCtx ctx;
    if (gpu_ctx_init(&ctx, &ps, 256) != 0) {
        fprintf(stderr, "  N=%d: device init failed (out of memory?)\n", n);
        particle_system_free(&ps);
        return -1;
    }
    if (gpu_compute_forces(&ctx, L, rmin2, rmax2, gamma) != 0) {
        gpu_ctx_free(&ctx);
        particle_system_free(&ps);
        return -1;
    }

    /* self-check: total force must cancel to roundoff */
    Vec3 *force = (Vec3 *)malloc((size_t)n * sizeof(Vec3));
    gpu_download_forces(&ctx, force);
    double sx = 0.0, sy = 0.0, sz = 0.0, fmax = 0.0;
    for (int i = 0; i < n; i++) {
        sx += force[i].x; sy += force[i].y; sz += force[i].z;
        double m = sqrt(force[i].x*force[i].x + force[i].y*force[i].y + force[i].z*force[i].z);
        if (m > fmax) fmax = m;
    }
    double residual = sqrt(sx*sx + sy*sy + sz*sz) / fmax;
    free(force);

    /* fewer timed steps at large N -- one step there already costs seconds */
    int steps = (n <= 32768) ? 20 : (n <= 131072 ? 5 : 3);

    gpu_verlet_step(&ctx, dt, L, rmin2, rmax2, gamma);   /* warm-up */

    double t0 = wall_seconds();
    for (int s = 0; s < steps; s++) {
        if (gpu_verlet_step(&ctx, dt, L, rmin2, rmax2, gamma) != 0) {
            gpu_ctx_free(&ctx);
            particle_system_free(&ps);
            return -1;
        }
    }
    double ms = 1e3 * (wall_seconds() - t0) / steps;
    *ms_out = ms;

    /* The residual grows slowly with N simply because more terms are
     * being summed; scale the bar with sqrt(N) rather than using a flat
     * number that would be too tight at large N and too loose at small. */
    double bar = 1e-13 * sqrt((double)n);
    int bad = (residual > bar);

    printf("  N=%-8d %8.3f ms/step   sum|F|/maxF = %8.2e  %s\n",
           n, ms, residual, bad ? "<-- SELF-CHECK FAILED" : "ok");

    gpu_ctx_free(&ctx);
    particle_system_free(&ps);
    return bad ? 1 : 0;
}

int main(int argc, char **argv)
{
    int max_n = (argc > 1) ? atoi(argv[1]) : 262144;

    printf("GPU scaling sweep (two species, Gamma=1, no cutoff)\n");
    printf("Looking for where the local exponent approaches 2 (true O(N^2) cost).\n\n");

    int sizes[16];
    int count = 0;
    for (int n = 8192; n <= max_n && count < 16; n *= 2) {
        sizes[count++] = n;
    }

    double ms[16];
    int failed = 0;
    int done = 0;
    for (int i = 0; i < count; i++) {
        int rc = run_size(sizes[i], &ms[i]);
        if (rc < 0) {
            printf("  (stopping sweep here)\n");
            break;
        }
        if (rc > 0) {
            failed = 1;
        }
        done++;
    }

    printf("\nLocal scaling exponent  p  in  t ~ N^p :\n");
    for (int i = 1; i < done; i++) {
        double p = log(ms[i] / ms[i-1]) / log((double)sizes[i] / sizes[i-1]);
        printf("  N %-7d -> %-7d :  p = %.2f\n", sizes[i-1], sizes[i], p);
    }
    printf("\n  p near 1 = device underutilized, more particles are absorbed for free\n");
    printf("  p near 2 = saturated, this is the real cost of the algorithm\n");

    if (failed) {
        printf("\nFAIL: the force-cancellation self-check failed at one or more sizes\n");
        return 1;
    }
    printf("\nPASS: self-check held at every size\n");
    return 0;
}
