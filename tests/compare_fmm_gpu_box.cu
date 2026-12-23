/* md-sim-85: GPU FMM in a box L x L x K L (box_aspect, docs/BOX_ASPECT.txt).
 *
 *   ./tests/compare_fmm_gpu_box [N0=2048] [p=8] [ws=2] [K list = 8 32 128]
 *
 * For each K: N = K N0 random charges (1 and 2) in L x L x K L, L = N0^(1/3); gamma 0.05, rmin 0.01.
 * Two cross-sections: L = N0^(1/3) and the small one L = 8.9 (N0 = 700, production cross-section of
 * the 2027 runs, leaf level 1: the near block wraps around x and y).
 *  A.  GPU FMM fp64 == CPU reference FMM (fmm_init_box), same p, ws, leaf level: rel RMS < 1e-12,
 *      energy, two calls bitwise identical.
 *  A2. GPU FMM mixed vs CPU fp64: rel RMS over the net force < 2e-6 (as tests/emulate_fmm_gpu).
 *  C.  accuracy: GPU FMM fp64 and mixed vs GPU Ewald (tol 1e-12, same box), for K <= 32
 *      (Ewald has about K times the k vectors of a cube; for K = 128 only A and A2 run).
 *  D.  speed: ms per force (median of 5) of the GPU FMM mixed at the automatic leaf level (per root).
 * Exit code 1 if a check fails.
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
#include "force_core.h"
#include "gpu_fmm.h"
#include "../src/fmm_gpu_tables.h"

static int fails = 0;
static const double gamma_ = 0.05, rmin2_ = 1e-4;
static unsigned long long rs_ = 0x9E3779B97F4A7C15ULL;
static double urand(void) { rs_ ^= rs_ << 13; rs_ ^= rs_ >> 7; rs_ ^= rs_ << 17; return (rs_ >> 11) * (1.0 / 9007199254740992.0); }

static void check(const char *what, double v, double lim)
{
    int ok = v <= lim;
    printf("  %-74s %.3e  (limit %.0e) %s\n", what, v, lim, ok ? "ok" : "FAIL");
    if (!ok) fails++;
}

static double relrms(const Vec3 *F, const Vec3 *R, int n)
{
    double e2 = 0, s2 = 0;
    for (int i = 0; i < n; i++) {
        double d[3] = { F[i].x - R[i].x, F[i].y - R[i].y, F[i].z - R[i].z };
        e2 += d[0] * d[0] + d[1] * d[1] + d[2] * d[2]; s2 += R[i].x * R[i].x + R[i].y * R[i].y + R[i].z * R[i].z;
    }
    return sqrt(e2 / s2);
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static double time_forces(GpuCtx *ctx, double L, int reps)
{
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    double t[16];
    gpu_compute_forces(ctx, L, rmin2_, 1e18, gamma_);
    for (int r = 0; r < reps; r++) {
        cudaEventRecord(a); gpu_compute_forces(ctx, L, rmin2_, 1e18, gamma_); cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); t[r] = ms;
    }
    qsort(t, reps, sizeof(double), cmp_d);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return t[reps / 2];
}

static void one_box(int K, int n0, double L, int p, int ws, int lev)
{
    const int n = K * n0;
    md_box_aspect_host = K;
    ParticleSystem ps; particle_system_alloc(&ps, n);
    for (int i = 0; i < n; i++) {
        ps.pos[i].x = urand() * L; ps.pos[i].y = urand() * L; ps.pos[i].z = urand() * L * K;
        ps.vel[i].x = ps.vel[i].y = ps.vel[i].z = 0; ps.mass[i] = 1;
        ps.charge[i] = (i % 3 == 0) ? 2.0 : 1.0; ps.species_id[i] = i % 3 == 0;
    }
    ps.pos[1].x = ps.pos[0].x + 0.003; ps.pos[1].y = ps.pos[0].y; ps.pos[1].z = ps.pos[0].z;   /* soft core */
    ps.pos[2].z = -0.3 * L * K; ps.pos[3].z = 1.7 * L * K;                                     /* unwrapped */
    printf("\nK = %d: N = %d, box %.4f x %.4f x %.4f, p=%d ws=%d leaf level %d (%d leaves, %.1f/leaf)%s\n", K, n, L, L, L * K,
           p, ws, lev, K << (3 * lev), (double)n / (K << (3 * lev)), (1 << lev) < 2 * (ws + 1) ? " [small cross-section]" : "");
    Vec3 *Fc = (Vec3 *)malloc(sizeof(Vec3) * n), *Fg = (Vec3 *)malloc(sizeof(Vec3) * n), *Fg2 = (Vec3 *)malloc(sizeof(Vec3) * n);
    Vec3 *Fm = (Vec3 *)malloc(sizeof(Vec3) * n), *Fe = (Vec3 *)malloc(sizeof(Vec3) * n);
    /* CPU reference */
    FmmCtx f; double uc;
    if (fmm_init_box(&f, n, p, ws, 1, L, K, lev, 0)) { printf("  fmm_init_box failed\n"); fails++; return; }
    fmm_compute(&f, &ps, Fc, rmin2_, gamma_, &uc);
    double efar = 0.0;
    for (int k = 0; k < n; k++) efar += 0.5 * gamma_ * ps.charge[f.order[k]] * f.phi[k];
    double scale = fabs(uc - efar) + fabs(efar);
    fmm_free(&f);
    GpuCtx ctx;
    if (gpu_ctx_init(&ctx, &ps, 128) || gpu_upload_state(&ctx, &ps)) { fails++; return; }
    gpu_fmm_set_aspect(K);
    /* A */
    gpu_fmm_set_mixed(0);
    if (gpu_fmm_init(&ctx, p, ws, 1, L, lev)) { fails++; gpu_ctx_free(&ctx); return; }
    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, Fg);
    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, Fg2);
    double ug; gpu_compute_potential(&ctx, L, rmin2_, 1e18, gamma_, &ug);
    gpu_fmm_free();
    char b[200];
    snprintf(b, sizeof b, "A. K=%d fp64: GPU FMM vs CPU reference FMM (rel RMS)", K); check(b, relrms(Fg, Fc, n), 1e-12);
    snprintf(b, sizeof b, "   K=%d energy |U_gpu - U_cpu| / (|E_near| + |E_far|)", K); check(b, fabs(ug - uc) / scale, 1e-12);
    snprintf(b, sizeof b, "   K=%d two GPU calls bitwise identical (0 = yes)", K); check(b, memcmp(Fg, Fg2, sizeof(Vec3) * n) ? 1.0 : 0.0, 0.0);
    /* A2 */
    gpu_fmm_set_mixed(1);
    if (gpu_fmm_init(&ctx, p, ws, 1, L, lev)) { fails++; gpu_ctx_free(&ctx); return; }
    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, Fm);
    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, Fg2);
    double ms = time_forces(&ctx, L, 5);
    gpu_fmm_free();
    snprintf(b, sizeof b, "A2. K=%d mixed: GPU FMM mixed vs CPU fp64 (rel RMS)%s", K, (1 << lev) < 2 * (ws + 1) ? " [image index]" : "");
    check(b, relrms(Fm, Fc, n), 2e-6);
    snprintf(b, sizeof b, "   K=%d two GPU mixed calls bitwise identical (0 = yes)", K); check(b, memcmp(Fm, Fg2, sizeof(Vec3) * n) ? 1.0 : 0.0, 0.0);
    printf("  D. K=%d: GPU FMM mixed %.3f ms per force (median of 5)\n", K, ms);
    gpu_fmm_set_mixed(0);
    gpu_fmm_set_aspect(1);
    /* C */
    if (K <= 32) {
        EwaldCtx eh;
        if (ewald_init_box(&eh, n, L, L * K, 1e-12, 0, 0.5 * L, 0, ps.charge) || gpu_ewald_init(&eh, ps.charge, n)) { fails++; gpu_ctx_free(&ctx); return; }
        gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, Fe);
        double ue; gpu_compute_potential(&ctx, L, rmin2_, 1e18, gamma_, &ue);
        printf("     Ewald reference: %d k vectors (nmax %d, nmax_z %d)\n", eh.nk, eh.nmax, eh.nmaxz);
        gpu_ewald_free(); ewald_free(&eh);
        snprintf(b, sizeof b, "C. K=%d: GPU FMM fp64 vs GPU Ewald 1e-12 (rel RMS, p=%d truncation)", K, p);
        check(b, relrms(Fg, Fe, n), 1e-5);
        snprintf(b, sizeof b, "   K=%d: GPU FMM mixed vs GPU Ewald 1e-12 (rel RMS)", K);
        check(b, relrms(Fm, Fe, n), 1e-5);
        printf("     |U_fmm - U_ewald| / N = %.3e\n", fabs(ug - ue) / n);
    }
    gpu_ctx_free(&ctx);
    free(Fc); free(Fg); free(Fg2); free(Fm); free(Fe);
    particle_system_free(&ps);
}

int main(int argc, char **argv)
{
    int n0 = argc > 1 ? atoi(argv[1]) : 2048, p = argc > 2 ? atoi(argv[2]) : 8, ws = argc > 3 ? atoi(argv[3]) : 2;
    int Ks[16] = { 8, 32, 128 }, nK = 3;
    if (argc > 4) { nK = 0; for (int a = 4; a < argc && nK < 16; a++) Ks[nK++] = atoi(argv[a]); }
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("GPU FMM in a box L x L x K L on %s (gamma %g, rmin 0.01)\n", prop.name, gamma_);
    for (int i = 0; i < nK; i++) {
        double L = cbrt((double)n0);
        one_box(Ks[i], n0, L, p, ws, fmmg_auto_level(n0, 64));
        one_box(Ks[i], 700, 8.9, p, ws, 1);     /* production cross-section: near block wraps in x, y */
    }
    if (fails) { printf("\nFAIL: %d check(s) failed\n", fails); return 1; }
    printf("\nPASS: GPU FMM in the K box == CPU reference FMM (fp64 to rounding, mixed within 2e-6), deterministic; "
           "agrees with Ewald to the p truncation\n");
    return 0;
}
