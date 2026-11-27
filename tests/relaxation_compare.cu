/* Runs a two-temperature relaxation from a FIXED initial state on both
 * the CPU and the GPU path, writing identically-formatted output so the
 * curves can be overlaid -- and so the same initial state can be fed to
 * an external code for a three-way comparison.
 *
 * WHY IT IS BUILT THIS WAY
 *
 * A naive "run the old code and the new code and compare relaxation
 * times" mixes at least three independent differences, and a discrepancy
 * could not be attributed to any of them:
 *
 *   1. Periodic images. The previous code summed explicit image shells;
 *      this code uses the minimum-image convention. These are NOT the
 *      same calculation in general -- but they ARE identical when
 *      rmax <= L/2, because every image beyond the nearest is then at
 *      least L/2 away and falls outside the cutoff. Verified on CPU at
 *      N=600: max relative force difference is exactly 0 at rmax =
 *      0.3L, 0.4L and 0.5L, and 1.1e-2 at 0.8L. So running the external
 *      code with rmax = 0.4L removes this difference entirely rather
 *      than merely making it small.
 *
 *   2. Initial conditions. Random placement, position optimization and
 *      different RNGs all give different starting states, and the paper
 *      itself reports a 25% change in measured flow-velocity relaxation
 *      time between unoptimized and optimized positions. This harness
 *      therefore does not generate a state per run: it writes one state
 *      to a file (%.17g, bit-exact round-trip) and every path reads it.
 *
 *   3. The implementation. Only once 1 and 2 are pinned does a remaining
 *      difference actually mean something.
 *
 * So: run this, hand <prefix>_initial_state.in to the external code with
 * rmax = 0.4L and the same dt, and compare the three T(t) curves.
 *
 * DEFAULTS match the two-temperature setup of the 2025 paper (Fig. 7/12):
 * Ta = 4, Tb = 1, ma = mb = 1, Za = Zb = 1, Na = Nb, Gamma = 1,
 * rmin = 0.01, dt = 0.001. The one deliberate deviation is rmax, which is
 * 0.4L here rather than the paper's 1.5L -- see point 1 above: 0.4L is
 * what makes minimum image and explicit image summation the SAME
 * calculation, which is the whole point of the comparison. The external
 * code must therefore be re-run at rmax = 0.4L; previously published
 * numbers taken at rmax = 1.5L are not directly comparable.
 *
 * Usage:  ./tests/relaxation_compare [N] [steps] [prefix] [Ta] [Tb] [ma] [mb]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>

extern "C" {
#include "params.h"
#include "particle.h"
#include "init.h"
#include "io.h"
#include "force.h"
#include "integrate.h"
#include "moments.h"
#include "energy.h"
#include "gpu_ctx.h"
#include "gpu_force.h"
#include "gpu_integrate.h"
}

#define REPORT_SCALE 2.0   /* gamma-mode reporting convention */

static double wall_seconds(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
}

static void write_row(FILE *fp, long step, double t, ParticleSystem *ps, double E)
{
    fprintf(fp, "%ld,%.6f,%.8e,%.8e,%.8e\n", step, t,
            REPORT_SCALE * compute_species_temperature(ps, 0),
            REPORT_SCALE * compute_species_temperature(ps, 1),
            E);
}

int main(int argc, char **argv)
{
    int    n     = (argc > 1) ? atoi(argv[1]) : 2048;
    long   steps = (argc > 2) ? atol(argv[2]) : 10000;
    const char *prefix = (argc > 3) ? argv[3] : "output/relax";
    /* paper defaults: Ta=4, Tb=1, equal masses */
    double Ta = (argc > 4) ? atof(argv[4]) : 4.0;
    double Tb = (argc > 5) ? atof(argv[5]) : 1.0;
    double ma = (argc > 6) ? atof(argv[6]) : 1.0;
    double mb = (argc > 7) ? atof(argv[7]) : 1.0;

    double L       = cbrt((double)n);
    double gamma   = 0.5;                 /* Gamma = 1 */
    double rmin2   = 0.01 * 0.01;
    double rmax_f  = 0.4;                 /* <= 0.5L so explicit images == minimum image */
    double rmax2   = (rmax_f * L) * (rmax_f * L);
    double dt      = 0.001;   /* paper value */
    int    out_every = 20;

    char fn_state[512], fn_cpu[512], fn_gpu[512];
    snprintf(fn_state, sizeof(fn_state), "%s_initial_state.in", prefix);
    snprintf(fn_cpu,   sizeof(fn_cpu),   "%s_cpu.csv", prefix);
    snprintf(fn_gpu,   sizeof(fn_gpu),   "%s_gpu.csv", prefix);

    printf("Relaxation comparison\n");
    printf("  N=%d  steps=%ld  dt=%g  t_end=%.1f\n", n, steps, dt, steps * dt);
    printf("  Gamma=1  L=%.6f  rmin=0.01  rmax=%.2fL=%.6f\n", L, rmax_f, rmax_f * L);
    printf("  species a: m=%.3g Z=1 T=%.3g (hot)\n", ma, Ta);
    printf("  species b: m=%.3g Z=1 T=%.3g (cold)\n", mb, Tb);
    /* the CPU leg is the slow one and scales as N^2 -- warn up front rather
     * than leaving the user staring at a silent terminal */
    printf("  (CPU leg is O(N^2); at N=2048 expect roughly %.0f s, scaling as N^2)\n\n",
           steps * 0.033);

    /* Expect a temperature RISE in the first time unit before relaxation
     * takes over: random initial positions are not an equilibrium
     * configuration, so potential energy converts to kinetic early on.
     * That artifact is real physics for this initial condition and should
     * appear identically in every code reading the same state file --
     * which makes it a useful signature to compare, not a nuisance.
     * Removing it is what position optimization (P1 in the roadmap) is for. */

    /* ---- build the one initial state everything will use ---- */
    SpeciesParams sp[2];
    /* temperatures are divided by 2 going in because the sampler stores the
     * halved value (gamma-mode convention); output multiplies by 2 again */
    sp[0].count = n / 2;     sp[0].mass = ma; sp[0].charge = 1.0; sp[0].temperature = Ta / 2.0;
    sp[1].count = n - n / 2; sp[1].mass = mb; sp[1].charge = 1.0; sp[1].temperature = Tb / 2.0;

    ParticleSystem seed;
    if (init_particles_random_maxwellian(&seed, sp, 2, L, 20260101u) != 0) {
        return 1;
    }
    if (write_particles_file(fn_state, &seed) != 0) {
        return 1;
    }
    particle_system_free(&seed);
    printf("  initial state written to %s\n", fn_state);
    printf("  -> feed this to the external code with rmax=%.6f and dt=%g\n\n", rmax_f * L, dt);

    /* ---- CPU run ---- */
    ParticleSystem cpu;
    if (init_particles_from_file(&cpu, fn_state) != 0) return 1;

    Vec3 *f  = (Vec3 *)malloc((size_t)n * sizeof(Vec3));
    Vec3 *fn = (Vec3 *)malloc((size_t)n * sizeof(Vec3));
    compute_forces_cpu(&cpu, f, L, rmin2, rmax2, gamma);

    FILE *out_cpu = fopen(fn_cpu, "w");
    if (!out_cpu) { fprintf(stderr, "cannot open %s\n", fn_cpu); return 1; }
    fprintf(out_cpu, "step,time,T_species0,T_species1,energy\n");

    double t0 = wall_seconds();
    for (long s = 0; s <= steps; s++) {
        if (s % out_every == 0) {
            write_row(out_cpu, s, s * dt, &cpu,
                      compute_total_energy_cpu(&cpu, L, rmin2, rmax2, gamma));
        }
        if (s < steps) {
            verlet_step(&cpu, f, fn, dt, compute_forces_cpu, L, rmin2, rmax2, gamma);
            Vec3 *t = f; f = fn; fn = t;
        }
    }
    double t_cpu = wall_seconds() - t0;
    fclose(out_cpu);
    double T0_cpu = REPORT_SCALE * compute_species_temperature(&cpu, 0);
    double T1_cpu = REPORT_SCALE * compute_species_temperature(&cpu, 1);
    printf("  CPU done: %7.1f s   final T = (%.5f, %.5f)   -> %s\n", t_cpu, T0_cpu, T1_cpu, fn_cpu);

    /* ---- GPU run, from the SAME file ---- */
    ParticleSystem gpu;
    if (init_particles_from_file(&gpu, fn_state) != 0) return 1;

    GpuCtx ctx;
    if (gpu_ctx_init(&ctx, &gpu, 256) != 0) return 1;
    if (gpu_compute_forces(&ctx, L, rmin2, rmax2, gamma) != 0) return 1;

    FILE *out_gpu = fopen(fn_gpu, "w");
    if (!out_gpu) { fprintf(stderr, "cannot open %s\n", fn_gpu); return 1; }
    fprintf(out_gpu, "step,time,T_species0,T_species1,energy\n");

    t0 = wall_seconds();
    for (long s = 0; s <= steps; s++) {
        if (s % out_every == 0) {
            /* diagnostics live on the host, so the state comes back only
             * at output steps -- this is the transfer pattern a
             * production GPU run should use */
            gpu_download_state(&ctx, &gpu);
            write_row(out_gpu, s, s * dt, &gpu,
                      compute_total_energy_cpu(&gpu, L, rmin2, rmax2, gamma));
        }
        if (s < steps) {
            if (gpu_verlet_step(&ctx, dt, L, rmin2, rmax2, gamma) != 0) return 1;
        }
    }
    double t_gpu = wall_seconds() - t0;
    fclose(out_gpu);
    gpu_download_state(&ctx, &gpu);
    double T0_gpu = REPORT_SCALE * compute_species_temperature(&gpu, 0);
    double T1_gpu = REPORT_SCALE * compute_species_temperature(&gpu, 1);
    printf("  GPU done: %7.1f s   final T = (%.5f, %.5f)   -> %s\n", t_gpu, T0_gpu, T1_gpu, fn_gpu);

    /* ---- compare ---- */
    printf("\n  speedup (including per-output-step downloads): %.1fx\n", t_cpu / t_gpu);
    printf("  final temperature difference: species0 %.3e   species1 %.3e\n",
           fabs(T0_cpu - T0_gpu), fabs(T1_cpu - T1_gpu));
    printf("\n  NOTE: an N-body system is chaotic, so CPU and GPU trajectories\n");
    printf("  separate exponentially from roundoff alone. The per-particle states\n");
    printf("  WILL diverge over a long run; what must agree is the RELAXATION\n");
    printf("  CURVE -- a statistical quantity over all particles. Compare the\n");
    printf("  T_species columns of the two CSVs, not individual particles.\n");

    gpu_ctx_free(&ctx);
    particle_system_free(&cpu);
    particle_system_free(&gpu);
    free(f); free(fn);
    return 0;
}
