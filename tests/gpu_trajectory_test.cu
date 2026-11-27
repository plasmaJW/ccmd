/* Runs the SAME system on CPU and GPU for many steps and compares the
 * resulting trajectory, the conserved quantities, and the wall time.
 *
 * compare_cpu_gpu.cu checks a single force evaluation. This checks the
 * stepping loop: that the device-resident state stays correct over time,
 * that the kick/drift kernels use per-particle mass properly, and that
 * nothing drifts apart as steps accumulate.
 *
 * On agreement tolerance: an N-body system is chaotic, so two
 * implementations that differ only by floating-point roundoff separate
 * EXPONENTIALLY in time. Demanding tight per-particle agreement after
 * thousands of steps would be demanding something physically impossible,
 * not catching bugs. So this test checks two different things:
 *
 *   1. Short run (few steps): per-particle positions and velocities must
 *      still agree closely -- roundoff has not had time to amplify, so a
 *      real indexing or mass bug shows up immediately here.
 *
 *   2. Long run: per-particle agreement is NOT required, but the
 *      conserved quantities must still hold on the GPU path on their own
 *      terms -- total energy drift small, total momentum preserved. A
 *      broken integrator fails these no matter what the CPU does.
 *
 * Usage:  ./tests/gpu_trajectory_test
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
#include "integrate.h"
#include "energy.h"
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

static void total_momentum(const ParticleSystem *ps, double *px, double *py, double *pz)
{
    *px = *py = *pz = 0.0;
    for (int i = 0; i < ps->n; i++) {
        *px += ps->mass[i] * ps->vel[i].x;
        *py += ps->mass[i] * ps->vel[i].y;
        *pz += ps->mass[i] * ps->vel[i].z;
    }
}

static void make_system(ParticleSystem *ps, int n, double L)
{
    SpeciesParams sp[2];
    sp[0].count = n / 2;     sp[0].mass = 1.0; sp[0].charge = 1.0; sp[0].temperature = 1.0;
    sp[1].count = n - n / 2; sp[1].mass = 4.0; sp[1].charge = 1.0; sp[1].temperature = 0.25;
    if (init_particles_random_maxwellian(ps, sp, 2, L, 777u) != 0) {
        fprintf(stderr, "init failed\n");
        exit(1);
    }
}

int main(void)
{
    const int    n     = 8192;
    const double L     = cbrt((double)n);
    const double gamma = 0.5;        /* Gamma = 1 */
    const double rmin2 = 0.01 * 0.01;
    const double rmax2 = 1.0e18;     /* no cutoff */
    const double dt    = 0.002;

    int failed = 0;

    printf("GPU trajectory test  (N=%d, two species m=1 and m=4, Gamma=1, dt=%g)\n\n", n, dt);

    /* ---------- 1. short run: per-particle agreement ---------- */
    {
        const long steps = 20;

        ParticleSystem cpu, gpu;
        make_system(&cpu, n, L);
        make_system(&gpu, n, L);     /* same seed -> identical initial state */

        Vec3 *f = (Vec3 *)malloc((size_t)n * sizeof(Vec3));
        Vec3 *fn = (Vec3 *)malloc((size_t)n * sizeof(Vec3));
        compute_forces_cpu(&cpu, f, L, rmin2, rmax2, gamma);

        GpuCtx ctx;
        if (gpu_ctx_init(&ctx, &gpu, 256) != 0) return 1;
        if (gpu_compute_forces(&ctx, L, rmin2, rmax2, gamma) != 0) return 1;

        for (long s = 0; s < steps; s++) {
            verlet_step(&cpu, f, fn, dt, compute_forces_cpu, L, rmin2, rmax2, gamma);
            Vec3 *t = f; f = fn; fn = t;
            if (gpu_verlet_step(&ctx, dt, L, rmin2, rmax2, gamma) != 0) return 1;
        }
        gpu_download_state(&ctx, &gpu);

        double maxdp = 0.0, maxdv = 0.0, vscale = 0.0;
        for (int i = 0; i < n; i++) {
            double dpx = cpu.pos[i].x - gpu.pos[i].x;
            double dpy = cpu.pos[i].y - gpu.pos[i].y;
            double dpz = cpu.pos[i].z - gpu.pos[i].z;
            double dvx = cpu.vel[i].x - gpu.vel[i].x;
            double dvy = cpu.vel[i].y - gpu.vel[i].y;
            double dvz = cpu.vel[i].z - gpu.vel[i].z;
            double dp = sqrt(dpx*dpx + dpy*dpy + dpz*dpz);
            double dv = sqrt(dvx*dvx + dvy*dvy + dvz*dvz);
            double vm = sqrt(cpu.vel[i].x*cpu.vel[i].x + cpu.vel[i].y*cpu.vel[i].y
                             + cpu.vel[i].z*cpu.vel[i].z);
            if (dp > maxdp) maxdp = dp;
            if (dv > maxdv) maxdv = dv;
            if (vm > vscale) vscale = vm;
        }
        printf("1. Short run (%ld steps) -- per-particle agreement\n", steps);
        printf("   max |dpos| = %.3e   (box side %.3f)\n", maxdp, L);
        printf("   max |dvel| = %.3e   (largest |v| = %.3f)\n", maxdv, vscale);
        if (maxdp / L > 1e-10 || maxdv / vscale > 1e-10) {
            printf("   FAIL: CPU and GPU trajectories differ by more than roundoff\n");
            failed = 1;
        } else {
            printf("   OK\n");
        }
        printf("\n");

        gpu_ctx_free(&ctx);
        particle_system_free(&cpu);
        particle_system_free(&gpu);
        free(f); free(fn);
    }

    /* ---------- 2. long run: conservation on the GPU path ---------- */
    {
        const long steps = 2000;

        ParticleSystem ps;
        make_system(&ps, n, L);

        double e0 = compute_total_energy_cpu(&ps, L, rmin2, rmax2, gamma);
        double p0x, p0y, p0z;
        total_momentum(&ps, &p0x, &p0y, &p0z);

        GpuCtx ctx;
        if (gpu_ctx_init(&ctx, &ps, 256) != 0) return 1;
        if (gpu_compute_forces(&ctx, L, rmin2, rmax2, gamma) != 0) return 1;

        double t0 = wall_seconds();
        for (long s = 0; s < steps; s++) {
            if (gpu_verlet_step(&ctx, dt, L, rmin2, rmax2, gamma) != 0) return 1;
        }
        double t_gpu = wall_seconds() - t0;

        gpu_download_state(&ctx, &ps);
        double e1 = compute_total_energy_cpu(&ps, L, rmin2, rmax2, gamma);
        double p1x, p1y, p1z;
        total_momentum(&ps, &p1x, &p1y, &p1z);
        double dp = sqrt((p1x-p0x)*(p1x-p0x) + (p1y-p0y)*(p1y-p0y) + (p1z-p0z)*(p1z-p0z));
        double de = fabs((e1 - e0) / e0);

        printf("2. Long run (%ld steps) -- conservation on the GPU path\n", steps);
        printf("   |dE/E|            = %.3e\n", de);
        printf("   |dp| (momentum)   = %.3e\n", dp);
        printf("   GPU wall time     = %.3f s   (%.3f ms/step)\n", t_gpu, 1e3*t_gpu/steps);
        if (de > 1e-5) {
            printf("   FAIL: energy drift too large\n");
            failed = 1;
        }
        if (dp > 1e-8) {
            printf("   FAIL: momentum not conserved -- check per-particle mass in the kick kernel\n");
            failed = 1;
        }
        if (de <= 1e-5 && dp <= 1e-8) {
            printf("   OK\n");
        }
        printf("\n");

        /* same thing on the CPU, for the speedup number */
        ParticleSystem cps;
        make_system(&cps, n, L);
        Vec3 *f = (Vec3 *)malloc((size_t)n * sizeof(Vec3));
        Vec3 *fn = (Vec3 *)malloc((size_t)n * sizeof(Vec3));
        compute_forces_cpu(&cps, f, L, rmin2, rmax2, gamma);
        const long cpu_steps = 50;   /* a few steps is enough to extrapolate */
        t0 = wall_seconds();
        for (long s = 0; s < cpu_steps; s++) {
            verlet_step(&cps, f, fn, dt, compute_forces_cpu, L, rmin2, rmax2, gamma);
            Vec3 *t = f; f = fn; fn = t;
        }
        double t_cpu_per_step = (wall_seconds() - t0) / cpu_steps;

        printf("3. Throughput\n");
        printf("   CPU %.3f ms/step   GPU %.3f ms/step   speedup %.1fx\n",
               1e3*t_cpu_per_step, 1e3*t_gpu/steps,
               t_cpu_per_step / (t_gpu/steps));
        printf("   (%ld steps would take CPU ~%.1f s, GPU %.1f s)\n",
               steps, cpu_steps > 0 ? t_cpu_per_step*steps : 0.0, t_gpu);

        gpu_ctx_free(&ctx);
        particle_system_free(&ps);
        particle_system_free(&cps);
        free(f); free(fn);
    }

    if (failed) {
        printf("\nFAIL\n");
        return 1;
    }
    printf("\nPASS: GPU stepping matches the CPU path and conserves energy and momentum\n");
    return 0;
}
