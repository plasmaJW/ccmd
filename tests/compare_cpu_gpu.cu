/* Compares the GPU force kernel against the CPU reference, over a range
 * of particle counts and both with and without an rmax cutoff, and
 * reports speedup.
 *
 * This is THE acceptance test for the GPU port. The CPU path is the
 * known-good reference (it is what the Rutherford, binary-orbit and
 * two-species relaxation scenarios validate), so the only question for
 * the GPU path is whether it reproduces that reference.
 *
 * Tolerance: the two paths do not sum pairs in the same order -- the CPU
 * uses each unordered pair once with Newton's third law, the GPU
 * computes both ordered pairs -- and floating-point addition is not
 * associative, so the results agree to roundoff, not bitwise. The
 * threshold below is on the relative difference of the force magnitude,
 * normalized by the largest force in the system so that particles with
 * a near-zero net force do not produce a meaningless relative error.
 *
 * Usage:  ./tests/compare_cpu_gpu
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>

extern "C" {
#include "params.h"
#include "particle.h"
#include "init.h"
#include "force.h"
#include "gpu_ctx.h"
int gpu_compute_forces(GpuCtx *ctx, double box_length,
                        double rmin2, double rmax2, double gamma);
}

static double wall_seconds(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
}

static int run_case(int n, double rmax_factor, double tolerance)
{
    SpeciesParams sp[2];
    sp[0].count = n / 2; sp[0].mass = 1.0; sp[0].charge =  1.0; sp[0].temperature = 0.5;
    sp[1].count = n - n / 2; sp[1].mass = 4.0; sp[1].charge = 2.0; sp[1].temperature = 0.25;

    double L      = cbrt((double)n);
    double gamma  = 0.5;          /* Gamma = 1 */
    double rmin2  = 0.01 * 0.01;
    double rmax2  = (rmax_factor > 0.0) ? (rmax_factor * L) * (rmax_factor * L) : 1.0e18;

    ParticleSystem ps;
    if (init_particles_random_maxwellian(&ps, sp, 2, L, 31337u) != 0) {
        fprintf(stderr, "init failed\n");
        return -1;
    }

    Vec3 *f_cpu = (Vec3 *)malloc((size_t)n * sizeof(Vec3));
    Vec3 *f_gpu = (Vec3 *)malloc((size_t)n * sizeof(Vec3));

    double t0 = wall_seconds();
    compute_forces_cpu(&ps, f_cpu, L, rmin2, rmax2, gamma);
    double t_cpu = wall_seconds() - t0;

    GpuCtx ctx;
    if (gpu_ctx_init(&ctx, &ps, 256) != 0) {
        return -1;
    }
    /* warm-up launch: the first kernel call pays context-creation and
     * JIT costs that have nothing to do with the kernel itself */
    gpu_compute_forces(&ctx, L, rmin2, rmax2, gamma);

    t0 = wall_seconds();
    if (gpu_compute_forces(&ctx, L, rmin2, rmax2, gamma) != 0) {
        return -1;
    }
    double t_gpu = wall_seconds() - t0;

    gpu_download_forces(&ctx, f_gpu);

    /* largest CPU force magnitude, used to normalize the error */
    double fmax = 0.0;
    for (int i = 0; i < n; i++) {
        double m = sqrt(f_cpu[i].x * f_cpu[i].x + f_cpu[i].y * f_cpu[i].y + f_cpu[i].z * f_cpu[i].z);
        if (m > fmax) fmax = m;
    }

    double max_err = 0.0;
    int    worst = -1;
    for (int i = 0; i < n; i++) {
        double dx = f_gpu[i].x - f_cpu[i].x;
        double dy = f_gpu[i].y - f_cpu[i].y;
        double dz = f_gpu[i].z - f_cpu[i].z;
        double e = sqrt(dx * dx + dy * dy + dz * dz) / fmax;
        if (e > max_err) { max_err = e; worst = i; }
    }

    const char *cut = (rmax_factor > 0.0) ? "0.5L" : "none";
    printf("  N=%-7d cutoff=%-5s  CPU %8.4f s   GPU %8.4f s   speedup %6.1fx   max rel err %.3e\n",
           n, cut, t_cpu, t_gpu, t_cpu / t_gpu, max_err);

    int fail = 0;
    if (max_err > tolerance) {
        printf("    FAIL: max relative error %.3e exceeds tolerance %.1e (worst particle %d)\n",
               max_err, tolerance, worst);
        fail = 1;
    }

    gpu_ctx_free(&ctx);
    particle_system_free(&ps);
    free(f_cpu);
    free(f_gpu);
    return fail;
}

int main(void)
{
    printf("CPU vs GPU force comparison (Gamma=1, two species, rmin=0.01)\n");
    printf("Tolerance 1e-12 relative to the largest force in the system.\n\n");

    const double tol = 1e-12;
    int failed = 0;

    failed |= run_case(1024,  -1.0, tol);
    failed |= run_case(4096,  -1.0, tol);
    failed |= run_case(16384, -1.0, tol);
    failed |= run_case(16384,  0.5, tol);   /* exercise the rmax branch too */
    failed |= run_case(65536, -1.0, tol);

    if (failed) {
        printf("\nFAIL: GPU forces do not match the CPU reference\n");
        return 1;
    }
    printf("\nPASS: GPU forces match the CPU reference within tolerance\n");
    return 0;
}
