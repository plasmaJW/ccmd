/* N-scaling of the GPU force methods (one GPU), and where FMM overtakes Ewald.
 *
 *   ./tests/bench_scaling [Nmin=4096] [Nmax=2097152] [reps=3] [tmax=20] [Nacc=65536] [csv=output/scaling.csv]
 *
 * N = Nmin * 2^k up to Nmax, uniform random positions in L = N^(1/3) (unit
 * density), two species of unit charge, gamma = 0.05, rmin = 0.01.
 * Methods, as md_sim_gpu runs them:
 *   allpairs-mixed   minimum image all pairs (a different problem; N^2 reference line)
 *   ewald-fp64/mixed Ewald tol 1e-6 with rc = L/2 (the GPU real-space kernel visits all pairs,
 *                    so the asymptotic cost is N^2; the k-space part is ~N at fixed nk)
 *   fmm-ws2p8-...    FMM ws = 2, p = 8, fp64 / mixed   (relative force error ~3-4e-7)
 *   fmm-ws1p14-...   FMM ws = 1, p = 14, fp64 / mixed  (~6-9e-7)
 * Leaf level: auto (~64 particles per leaf), printed per N.
 * Timing: one warm-up call, then the median of reps calls (cudaEvent). A method
 * whose warm-up call took longer than tmax seconds is not run for larger N.
 * Accuracy (N <= Nacc): relative RMS force error against Ewald tol 1e-12 (fp64).
 * Output: table, local exponents d ln t / d ln N between successive N, the
 * crossover N where FMM becomes faster than Ewald (log-log interpolation), CSV.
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

enum { M_AP_MIX, M_EW64, M_EWMIX, M_F2_64, M_F2_MIX, M_F1_64, M_F1_MIX, NM };
static const char *mname[NM] = { "allpairs-mixed", "ewald-fp64", "ewald-mixed", "fmm-ws2p8-fp64", "fmm-ws2p8-mixed",
                                 "fmm-ws1p14-fp64", "fmm-ws1p14-mixed" };
static const double gamma_ = 0.05, rmin2_ = 1e-4;
static unsigned long long rs_ = 0x9E3779B97F4A7C15ULL;
static double urand(void) { rs_ ^= rs_ << 13; rs_ ^= rs_ >> 7; rs_ ^= rs_ << 17; return (rs_ >> 11) * (1.0 / 9007199254740992.0); }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

/* sets up method m on ctx; returns 0 on success */
static int setup(int m, GpuCtx *ctx, ParticleSystem *ps, double L, EwaldCtx *eh, int *lev_out)
{
    int n = ps->n;
    gpu_set_pair_precision(0); gpu_fmm_set_mixed(0);
    *lev_out = -1;
    switch (m) {
    case M_AP_MIX: gpu_set_pair_precision(1); return 0;
    case M_EW64: case M_EWMIX:
        if (ewald_init(eh, n, L, 1e-6, 0, 0.5 * L, 0, ps->charge) || gpu_ewald_init(eh, ps->charge, n)) return -1;
        gpu_set_pair_precision(m == M_EWMIX);
        return 0;
    default: {
        int ws = (m == M_F2_64 || m == M_F2_MIX) ? 2 : 1, p = ws == 2 ? 8 : 14;
        int lev = fmmg_auto_level(n, 64);
        gpu_fmm_set_mixed(m == M_F2_MIX || m == M_F1_MIX);
        *lev_out = lev;
        return gpu_fmm_init(ctx, p, ws, 1, L, lev);
    }
    }
}

static void teardown(int m, EwaldCtx *eh)
{
    if (m == M_EW64 || m == M_EWMIX) { gpu_ewald_free(); ewald_free(eh); }
    if (m >= M_F2_64) gpu_fmm_free();
    gpu_set_pair_precision(0); gpu_fmm_set_mixed(0);
}

static double one_call_ms(GpuCtx *ctx, double L)
{
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    gpu_compute_forces(ctx, L, rmin2_, 1e18, gamma_);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms;
}

static double rel_rms(const Vec3 *F, const Vec3 *R, int n)
{
    double e = 0, s = 0;
    for (int i = 0; i < n; i++) {
        double dx = F[i].x - R[i].x, dy = F[i].y - R[i].y, dz = F[i].z - R[i].z;
        e += dx * dx + dy * dy + dz * dz; s += R[i].x * R[i].x + R[i].y * R[i].y + R[i].z * R[i].z;
    }
    return sqrt(e / s);
}

int main(int argc, char **argv)
{
    int nmin = argc > 1 ? atoi(argv[1]) : 4096, nmax = argc > 2 ? atoi(argv[2]) : 2097152, reps = argc > 3 ? atoi(argv[3]) : 3;
    double tmax = argc > 4 ? atof(argv[4]) : 20.0;
    int nacc = argc > 5 ? atoi(argv[5]) : 65536;
    const char *csv = argc > 6 ? argv[6] : "output/scaling.csv";
    if (reps < 1) reps = 1; if (reps > 15) reps = 15;
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("N-scaling on %s (%d SMs), N = %d .. %d, reps %d, tmax %.0f s, accuracy for N <= %d\n",
           prop.name, prop.multiProcessorCount, nmin, nmax, reps, tmax, nacc);
    int nn = 0; for (int n = nmin; n <= nmax; n *= 2) nn++;
    double *T = (double *)calloc((size_t)nn * NM, sizeof(double)), *E = (double *)calloc((size_t)nn * NM, sizeof(double));
    int *Ns = (int *)malloc(sizeof(int) * nn), *Lv = (int *)malloc(sizeof(int) * nn), dead[NM] = { 0 };
    FILE *fc = fopen(csv, "w");
    if (fc) fprintf(fc, "N,method,ms,rel_rms_err,leaf_level\n");
    printf("%9s %4s", "N", "lev");
    for (int m = 0; m < NM; m++) printf(" %17s", mname[m]);
    printf("   [ms per force; (relative RMS error vs Ewald 1e-12)]\n");
    int r = 0;
    for (int n = nmin; n <= nmax; n *= 2, r++) {
        Ns[r] = n; Lv[r] = fmmg_auto_level(n, 64);
        double L = cbrt((double)n);
        ParticleSystem ps; particle_system_alloc(&ps, n);
        for (int i = 0; i < n; i++) {
            ps.pos[i].x = urand() * L; ps.pos[i].y = urand() * L; ps.pos[i].z = urand() * L;
            ps.vel[i].x = ps.vel[i].y = ps.vel[i].z = 0; ps.mass[i] = 1; ps.charge[i] = 1; ps.species_id[i] = i & 1;
        }
        GpuCtx ctx;
        if (gpu_ctx_init(&ctx, &ps, 256) || gpu_upload_state(&ctx, &ps)) { fprintf(stderr, "GPU setup failed at N=%d\n", n); break; }
        Vec3 *Fr = NULL, *F = (Vec3 *)malloc(sizeof(Vec3) * n);
        EwaldCtx eh;
        if (n <= nacc) {   /* reference */
            Fr = (Vec3 *)malloc(sizeof(Vec3) * n);
            if (ewald_init(&eh, n, L, 1e-12, 0, 0.5 * L, 0, ps.charge) == 0 && gpu_ewald_init(&eh, ps.charge, n) == 0) {
                gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, Fr);
                gpu_ewald_free(); ewald_free(&eh);
            } else { free(Fr); Fr = NULL; }
        }
        printf("%9d %4d", n, Lv[r]); fflush(stdout);
        for (int m = 0; m < NM; m++) {
            T[r * NM + m] = -1; E[r * NM + m] = -1;
            int lev;
            if (dead[m]) { printf(" %17s", "-"); continue; }
            if (setup(m, &ctx, &ps, L, &eh, &lev)) { printf(" %17s", "setup-fail"); teardown(m, &eh); dead[m] = 1; continue; }
            double w = one_call_ms(&ctx, L), t[15];
            if (w > 1000.0 * tmax) { T[r * NM + m] = w; dead[m] = 1; }
            else {
                for (int k = 0; k < reps; k++) t[k] = one_call_ms(&ctx, L);
                qsort(t, reps, sizeof(double), cmp_d);
                T[r * NM + m] = t[reps / 2];
            }
            if (Fr && m != M_AP_MIX) { gpu_download_forces(&ctx, F); E[r * NM + m] = rel_rms(F, Fr, n); }
            teardown(m, &eh);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) { printf(" %17s", cudaGetErrorString(err)); dead[m] = 1; continue; }
            if (E[r * NM + m] >= 0) printf(" %8.2f(%7.1e)", T[r * NM + m], E[r * NM + m]);
            else printf(" %17.2f", T[r * NM + m]);
            fflush(stdout);
            if (fc) fprintf(fc, "%d,%s,%.4f,%.3e,%d\n", n, mname[m], T[r * NM + m], E[r * NM + m], m >= M_F2_64 ? lev : -1);
        }
        printf("\n");
        free(F); free(Fr); gpu_ctx_free(&ctx); particle_system_free(&ps);
    }
    nn = r;
    if (fc) fclose(fc);

    printf("\nlocal exponent d ln t / d ln N between successive N (GPU utilization makes small N flatter)\n%9s", "N");
    for (int m = 0; m < NM; m++) printf(" %17s", mname[m]);
    printf("\n");
    for (int k = 1; k < nn; k++) {
        printf("%9d", Ns[k]);
        for (int m = 0; m < NM; m++) {
            double a = T[(k - 1) * NM + m], b = T[k * NM + m];
            if (a > 0 && b > 0) printf(" %17.2f", log(b / a) / log((double)Ns[k] / Ns[k - 1])); else printf(" %17s", "-");
        }
        printf("\n");
    }
    const int pairs[4][2] = { { M_F2_MIX, M_EWMIX }, { M_F1_MIX, M_EWMIX }, { M_F2_64, M_EW64 }, { M_F1_64, M_EW64 } };
    printf("\ncrossover: smallest N where FMM is faster than Ewald (log-log interpolation between measured N)\n");
    for (int q = 0; q < 4; q++) {
        int f = pairs[q][0], e = pairs[q][1];
        double nx = -1; int found = 0;
        for (int k = 0; k < nn; k++) {
            double tf = T[k * NM + f], te = T[k * NM + e];
            if (tf <= 0 || te <= 0) continue;
            if (tf < te) {
                found = 1;
                if (k == 0) { nx = Ns[0]; break; }
                double tf0 = T[(k - 1) * NM + f], te0 = T[(k - 1) * NM + e];
                if (tf0 <= 0 || te0 <= 0) { nx = Ns[k]; break; }
                double r0 = log(tf0 / te0), r1 = log(tf / te);              /* > 0, < 0 */
                nx = exp(log((double)Ns[k - 1]) + r0 / (r0 - r1) * log((double)Ns[k] / Ns[k - 1]));
                break;
            }
        }
        if (found) printf("  %-17s vs %-12s : N ~ %.0f%s\n", mname[f], mname[e], nx, nx == Ns[0] ? " (already at the smallest N)" : "");
        else printf("  %-17s vs %-12s : not within the measured N\n", mname[f], mname[e]);
    }
    printf("\nCSV: %s\n", csv);
    return 0;
}
