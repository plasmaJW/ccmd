/* md-sim-39/40 GPU check of the FMM changes for small N and of the leaf-level choice.
 *
 *   ./tests/bench_level [Nmin=1024] [Nmax=262144] [reps=5] [csv=output/bench_level.csv]
 *
 * For N = Nmin * 2^k (uniform random, unit density, two species, gamma = 0.05,
 * rmin = 0.01, ws = 2, p = 8), fp64 and mixed:
 *   1. every leaf level from lev0-2 to lev0+2 (lev0 = fmm_leaf rule, 64/leaf),
 *      skipping < 2 or > 8192 particles per leaf: ms per force with the md-sim-39
 *      P2P (split over blocks when there are few leaves), and for comparison
 *        split=1     : P2P one block per leaf (md-sim-38 launch)
 *        smallbox64  : mixed only, levels with nside < 2 (ws+1): near field in FP64
 *                      (md-sim-38 behaviour) instead of fixed point + image index
 *   2. the level gpu_fmm_tune_level picks (what md_sim_gpu does with
 *      fmm_level_select=tune) and its speed-up over the fmm_leaf rule.
 * Accuracy of each variant against GPU Ewald tol 1e-12 is printed for N <= 65536
 * (must stay ~3-4e-7, the mixed floor ~2e-7).
 * Timing: one warm-up, median of reps calls (cudaEvent).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

extern "C" {
#include "params.h"
#include "particle.h"
#include "ewald.h"
#include "gpu_ctx.h"
#include "gpu_force.h"
#include "gpu_ewald.h"
}
#include "fmm.h"
#include "gpu_fmm.h"
#include "../src/fmm_gpu_tables.h"

static const double gamma_ = 0.05, rmin2_ = 1e-4;
static unsigned long long rs_ = 0x2545F4914F6CDD1DULL;
static double urand(void) { rs_ ^= rs_ << 13; rs_ ^= rs_ >> 7; rs_ ^= rs_ << 17; return (rs_ >> 11) * (1.0 / 9007199254740992.0); }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static double rel_rms(const Vec3 *F, const Vec3 *R, int n)
{
    double e = 0, s = 0;
    for (int i = 0; i < n; i++) {
        double dx = F[i].x - R[i].x, dy = F[i].y - R[i].y, dz = F[i].z - R[i].z;
        e += dx * dx + dy * dy + dz * dz; s += R[i].x * R[i].x + R[i].y * R[i].y + R[i].z * R[i].z;
    }
    return sqrt(e / s);
}

/* time one FMM configuration; env switches are read by gpu_fmm_init */
static double time_fmm(GpuCtx *ctx, double L, int lev, int mixed, int reps, const char *split, int smallbox64,
                       const Vec3 *Fr, Vec3 *F, double *err)
{
    if (split) setenv("MD_FMM_P2P_SPLIT", split, 1); else unsetenv("MD_FMM_P2P_SPLIT");
    if (smallbox64) setenv("MD_FMM_SMALLBOX_FP64", "1", 1); else unsetenv("MD_FMM_SMALLBOX_FP64");
    gpu_fmm_set_mixed(mixed);
    *err = -1;
    if (gpu_fmm_init(ctx, 8, 2, 1, L, lev)) { cudaGetLastError(); return -1; }
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    gpu_fmm_forces(ctx, rmin2_, gamma_);
    double t[15];
    for (int r = 0; r < reps; r++) {
        cudaEventRecord(a);
        gpu_fmm_forces(ctx, rmin2_, gamma_);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); t[r] = ms;
    }
    if (Fr) { gpu_download_forces(ctx, F); *err = rel_rms(F, Fr, ctx->n); }
    cudaEventDestroy(a); cudaEventDestroy(b);
    gpu_fmm_free();
    unsetenv("MD_FMM_P2P_SPLIT"); unsetenv("MD_FMM_SMALLBOX_FP64");
    qsort(t, reps, sizeof(double), cmp_d);
    return t[reps / 2];
}

int main(int argc, char **argv)
{
    int nmin = argc > 1 ? atoi(argv[1]) : 1024, nmax = argc > 2 ? atoi(argv[2]) : 262144, reps = argc > 3 ? atoi(argv[3]) : 5;
    const char *csv = argc > 4 ? argv[4] : "output/bench_level.csv";
    if (reps < 1) reps = 1; if (reps > 15) reps = 15;
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("FMM leaf level / small-N check on %s (%d SMs), ws=2 p=8, N = %d .. %d, median of %d\n",
           prop.name, prop.multiProcessorCount, nmin, nmax, reps);
    FILE *fc = fopen(csv, "w");
    if (fc) fprintf(fc, "N,precision,level,per_leaf,split,ms,ms_split1,ms_smallbox64,err,err_split1,err_smallbox64\n");
    for (int n = nmin; n <= nmax; n *= 2) {
        double L = cbrt((double)n);
        ParticleSystem ps; particle_system_alloc(&ps, n);
        for (int i = 0; i < n; i++) {
            ps.pos[i].x = urand() * L; ps.pos[i].y = urand() * L; ps.pos[i].z = urand() * L;
            ps.vel[i].x = ps.vel[i].y = ps.vel[i].z = 0; ps.mass[i] = 1; ps.charge[i] = 1; ps.species_id[i] = i & 1;
        }
        GpuCtx ctx;
        if (gpu_ctx_init(&ctx, &ps, 256) || gpu_upload_state(&ctx, &ps)) { fprintf(stderr, "GPU setup failed at N=%d\n", n); break; }
        Vec3 *Fr = NULL, *F = (Vec3 *)malloc(sizeof(Vec3) * n);
        if (n <= 65536) {
            EwaldCtx eh;
            Fr = (Vec3 *)malloc(sizeof(Vec3) * n);
            if (ewald_init(&eh, n, L, 1e-12, 0, 0.5 * L, 0, ps.charge) == 0 && gpu_ewald_init(&eh, ps.charge, n) == 0) {
                gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, Fr);
                gpu_ewald_free(); ewald_free(&eh);
            } else { free(Fr); Fr = NULL; }
        }
        int lev0 = fmmg_auto_level(n, 64);
        printf("\nN = %d (fmm_leaf rule: level %d)\n", n, lev0);
        printf("  %-6s %3s %9s %5s %10s %10s %12s   %-9s %-9s %-9s\n", "prec", "lev", "per leaf", "split",
               "ms", "split=1", "smallbox64", "err", "err s=1", "err sb64");
        for (int mixed = 0; mixed <= 1; mixed++) {
            double tl0 = -1;
            for (int lev = lev0 - 2; lev <= lev0 + 2; lev++) {
                if (lev < 0 || lev > 7) continue;
                double pl = (double)n / (double)(1 << (3 * lev));
                if (pl < 2.0 || pl > 8192.0) continue;
                int split = fmmg_p2p_split_count(n, 1 << (3 * lev), 2);
                int small = (1 << lev) < 6;
                double e0, e1 = -1, e2 = -1;
                double t0 = time_fmm(&ctx, L, lev, mixed, reps, NULL, 0, Fr, F, &e0);
                double t1 = split > 1 ? time_fmm(&ctx, L, lev, mixed, reps, "1", 0, Fr, F, &e1) : -1;
                double t2 = (mixed && small) ? time_fmm(&ctx, L, lev, mixed, reps, NULL, 1, Fr, F, &e2) : -1;
                if (lev == lev0) tl0 = t0;
                char b1[16] = "-", b2[16] = "-", c0[16] = "-", c1[16] = "-", c2[16] = "-";
                if (t1 >= 0) snprintf(b1, sizeof b1, "%.3f", t1);
                if (t2 >= 0) snprintf(b2, sizeof b2, "%.3f", t2);
                if (e0 >= 0) snprintf(c0, sizeof c0, "%.2e", e0);
                if (e1 >= 0) snprintf(c1, sizeof c1, "%.2e", e1);
                if (e2 >= 0) snprintf(c2, sizeof c2, "%.2e", e2);
                printf("  %-6s %3d %9.1f %5d %10.3f %10s %12s   %-9s %-9s %-9s%s\n", mixed ? "mixed" : "fp64", lev, pl, split,
                       t0, b1, b2, c0, c1, c2, lev == lev0 ? "   <- fmm_leaf rule" : "");
                if (fc) fprintf(fc, "%d,%s,%d,%.2f,%d,%.4f,%.4f,%.4f,%.3e,%.3e,%.3e\n", n, mixed ? "mixed" : "fp64", lev, pl,
                                split, t0, t1, t2, e0, e1, e2);
            }
            gpu_fmm_set_mixed(mixed);
            int sbt = 0;
            int lt = gpu_fmm_tune_level(&ctx, 8, 2, L, lev0, rmin2_, gamma_, -1, &sbt);   /* md-sim-40: + near-field mode */
            double et;
            double tt = lt >= 0 ? time_fmm(&ctx, L, lt, mixed, reps, NULL, sbt, NULL, F, &et) : -1;
            printf("  -> %s: tuned level %d%s, %.3f ms (fmm_leaf rule level %d: %.3f ms, x%.2f)\n", mixed ? "mixed" : "fp64",
                   lt, (mixed && (1 << lt) < 6) ? (sbt ? " near field fp64" : " near field image") : "", tt, lev0, tl0,
                   tl0 > 0 && tt > 0 ? tl0 / tt : 0.0);
            if (fc) fprintf(fc, "%d,%s-tuned%s,%d,%.2f,0,%.4f,,,,,\n", n, mixed ? "mixed" : "fp64", sbt ? "-fp64near" : "", lt,
                            lt >= 0 ? (double)n / (1 << (3 * lt)) : 0.0, tt);
        }
        fflush(stdout);
        free(F); free(Fr);
        gpu_ctx_free(&ctx);
        particle_system_free(&ps);
    }
    if (fc) { fclose(fc); printf("\nCSV: %s\n", csv); }
    return 0;
}
