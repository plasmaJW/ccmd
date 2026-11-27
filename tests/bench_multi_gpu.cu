/* md-sim-55: one force call over several GPUs (stage A, replicated all-pairs; docs/MULTI_GPU.txt).
 *
 * For each N and precision: the force call on 1 GPU and on 2 .. G GPUs,
 *   - correctness: the forces (and, up to N = 262144, the per-particle potential sum)
 *     of g GPUs must be bit-identical to 1 GPU,
 *   - speed: median wall time of the force call, speed-up over 1 GPU.
 * Nothing here needs a CPU reference: gpu_count=1 is checked elsewhere (make gpu-test).
 *
 * usage: ./tests/bench_multi_gpu [G [Nmin [Nmax [fp64_Nmax]]]]
 *        defaults: G = all visible GPUs, N = 16384 .. 1048576 (x4), fp64 up to 65536
 * exit code 1 if any comparison differs.   make gpu-multi-bench [M="2 16384 262144"]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>
#include <cuda_runtime.h>

extern "C" {
#include "params.h"
#include "particle.h"
#include "init.h"
#include "gpu_ctx.h"
#include "gpu_force.h"
#include "gpu_multi.h"
}

static double wall_seconds(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
}
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static const double rmin2_ = 1e-4, rmax2_ = 1e18, gamma_ = 0.5;

/* median ms of reps force calls (after one warm-up) */
static double time_forces(GpuCtx *ctx, double L, int reps)
{
    double t[32];
    if (reps > 32) reps = 32;
    if (gpu_compute_forces(ctx, L, rmin2_, rmax2_, gamma_) != 0) return -1.0;
    for (int r = 0; r < reps; r++) {
        double t0 = wall_seconds();
        if (gpu_compute_forces(ctx, L, rmin2_, rmax2_, gamma_) != 0) return -1.0;
        t[r] = 1e3 * (wall_seconds() - t0);
    }
    qsort(t, reps, sizeof(double), cmp_d);
    return t[reps / 2];
}

/* returns the number of failed comparisons, or -1 on an error */
static int run_size(int n, int mixed, int G, int with_pe)
{
    SpeciesParams sp[2];
    sp[0].count = n / 2;     sp[0].mass = 1.0; sp[0].charge = 1.0; sp[0].temperature = 1.0;
    sp[1].count = n - n / 2; sp[1].mass = 4.0; sp[1].charge = 2.0; sp[1].temperature = 0.25;
    const double L = cbrt((double)n);
    ParticleSystem ps;
    if (init_particles_random_maxwellian(&ps, sp, 2, L, 4242u) != 0) return -1;
    GpuCtx ctx;
    if (gpu_ctx_init(&ctx, &ps, 256) != 0) { particle_system_free(&ps); return -1; }
    gpu_set_pair_precision(mixed);
    Vec3 *F1 = (Vec3 *)malloc(sizeof(Vec3) * n), *Fg = (Vec3 *)malloc(sizeof(Vec3) * n);
    const int reps = n <= 16384 ? 20 : (n <= 65536 ? 10 : (n <= 262144 ? 3 : 2));
    int bad = 0;
    double pe1 = 0.0;

    double t1 = time_forces(&ctx, L, reps);
    if (t1 < 0 || gpu_download_forces(&ctx, F1) != 0) { bad = -1; goto done; }
    if (with_pe && gpu_compute_potential(&ctx, L, rmin2_, rmax2_, gamma_, &pe1) != 0) { bad = -1; goto done; }
    printf("  %-5s N=%-8d  1 GPU %10.3f ms", mixed ? "mixed" : "fp64", n, t1);
    for (int g = 2; g <= G; g++) {
        if (gpu_multi_init(&ctx, g) != 0) { gpu_multi_free(); bad = -1; goto done; }
        double tg = time_forces(&ctx, L, reps), peg = 0.0;
        int same = tg >= 0 && gpu_download_forces(&ctx, Fg) == 0 && memcmp(F1, Fg, sizeof(Vec3) * n) == 0;
        int same_pe = 1;
        if (with_pe) same_pe = gpu_compute_potential(&ctx, L, rmin2_, rmax2_, gamma_, &peg) == 0 &&
                               memcmp(&pe1, &peg, sizeof(double)) == 0;
        gpu_multi_free();
        if (tg < 0) { bad = -1; goto done; }
        printf("  | %d GPUs %10.3f ms  x%.2f  F %s%s", g, tg, t1 / tg, same ? "identical" : "DIFFERENT",
               with_pe ? (same_pe ? ", U identical" : ", U DIFFERENT") : "");
        if (!same || !same_pe) bad++;
    }
    printf("\n");
done:
    fflush(stdout);
    free(F1); free(Fg);
    gpu_ctx_free(&ctx);
    particle_system_free(&ps);
    return bad;
}

int main(int argc, char **argv)
{
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { fprintf(stderr, "no CUDA device\n"); return 2; }
    int G = argc > 1 ? atoi(argv[1]) : ndev;
    int nmin = argc > 2 ? atoi(argv[2]) : 16384, nmax = argc > 3 ? atoi(argv[3]) : 1048576;
    int nmax64 = argc > 4 ? atoi(argv[4]) : 65536;
    if (G < 2 || G > ndev) {
        printf("SKIP: bench_multi_gpu needs 2 or more visible GPUs (asked for %d, visible %d)\n", G, ndev);
        return 0;
    }
    printf("Multi-GPU stage A, one all-pairs force call (minimum image, no cutoff), block 256; U = potential (FP64)\n");
    int fails = 0;
    gpu_multi_set_quiet(1);
    {   /* the devices once; gpu_ctx_init stays quiet below (md-sim-56) */
        for (int d = 0; d < G; d++) {
            cudaDeviceProp prop; char bus[32] = "";
            cudaGetDeviceProperties(&prop, d); cudaDeviceGetPCIBusId(bus, sizeof(bus), d);
            printf("  device %d: %s (sm_%d%d, %d SMs, %.0f GB), PCI %s\n", d, prop.name, prop.major, prop.minor,
                   prop.multiProcessorCount, prop.totalGlobalMem / 1073741824.0, bus);
        }
        gpu_ctx_set_quiet(1);
    }
    for (int mixed = 1; mixed >= 0; mixed--)
        for (long n = nmin; n <= (mixed ? nmax : nmax64); n *= 4) {
            int r = run_size((int)n, mixed, G, n <= 262144 && (mixed == 0 || n <= 65536));
            if (r < 0) { fprintf(stderr, "error at N=%ld\n", n); return 2; }
            fails += r;
        }
    printf("peer copies: %s\n", gpu_multi_direct() ? "direct" : "through host memory");
    printf(fails ? "FAIL: %d comparison(s) differ\n" : "PASS: %d differences; forces and potential on 2..%d GPUs == 1 GPU, bit for bit\n",
           fails, G);
    return fails ? 1 : 0;
}
