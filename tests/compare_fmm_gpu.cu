/* GPU FMM (force_method=fmm, backend=gpu): correctness, accuracy and speed.
 *
 *   ./tests/compare_fmm_gpu [state.in | N=40960] [p=8] [ws=2] [level=-1] [reps=5] [sweep=0]
 *
 * First argument: a native state dump or a particle count N (uniform random,
 * unit charges, L = N^(1/3)). gamma = 0.05, rmin = 0.01 as in the flow runs.
 *
 *  A. GPU FMM == CPU reference FMM (src/fmm_cpu.c), same p, ws, leaf level,
 *     periodic: forces (relative RMS) and energy, to rounding (< 1e-12);
 *     two GPU calls bitwise identical (deterministic).
 *  B. the same in free space (N = 4096 random).
 *  C. accuracy: GPU FMM vs GPU Ewald at tol 1e-12 (relative RMS force error,
 *     |sum F|/N, largest species net-force error per particle, energy).
 *  D. speed (median of reps, ms per force evaluation): FMM with its stages,
 *     Ewald fp64 and mixed (tol 1e-6, rc = L/2, what md_sim_gpu uses), and
 *     the minimum-image all-pairs kernel fp64 and mixed for scale.
 *  A2. pair_precision = mixed: GPU mixed FMM vs CPU FP64 reference. Judged
 *      (md-sim-45) by the error over the pair-force scale, sqrt(sum |dF|^2 /
 *      sum_i S_i), S_i = sum_j |F_ij|^2 (tests/pair_scale.h), limit 1e-6:
 *      rounding errors add per pair, so this does not grow with the coupling.
 *      The relative RMS over the net force (the md-sim-37..44 criterion) is
 *      printed for information: it grows with Gamma because the net force
 *      cancels (pr_check, N 1e5: 2.3e-7 at Gamma 0.1, 1.56e-6 at Gamma 10).
 *      sum|F|^2 / sum S (printed) is ~1 for a random state, < 1 when coupled.
 *  C, D are done for fp64 and mixed.
 *  sweep = 1: C and D for p = 4..12 (step 2) and ws = 1, 2.
 * Exit code 1 if A or B fails.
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
#include "pair_scale.h"

static int fails = 0;
static double pair_s2_ = 0.0;     /* sum_i S_i of the test state (pair_scale.h) */
static double gamma_ = 0.05, rmin2_ = 1e-4;
static unsigned long long rs_ = 0x9E3779B97F4A7C15ULL;
static double urand(void) { rs_ ^= rs_ << 13; rs_ ^= rs_ >> 7; rs_ ^= rs_ << 17; return (rs_ >> 11) * (1.0 / 9007199254740992.0); }

static int load_state(const char *fn, ParticleSystem *ps)
{
    FILE *f = fopen(fn, "r");
    int n;
    if (!f || fscanf(f, "%d", &n) != 1) return -1;
    particle_system_alloc(ps, n);
    for (int i = 0; i < n; i++) {
        double v[3]; int sp;
        if (fscanf(f, "%lf %lf %lf %lf %lf %lf %lf %lf %d", &ps->pos[i].x, &ps->pos[i].y, &ps->pos[i].z,
                   &v[0], &v[1], &v[2], &ps->mass[i], &ps->charge[i], &sp) != 9) return -1;
        ps->vel[i].x = v[0]; ps->vel[i].y = v[1]; ps->vel[i].z = v[2]; ps->species_id[i] = sp;
    }
    fclose(f);
    return 0;
}

static void random_system(ParticleSystem *ps, int n, double L)
{
    particle_system_alloc(ps, n);
    for (int i = 0; i < n; i++) {
        ps->pos[i].x = urand() * L; ps->pos[i].y = urand() * L; ps->pos[i].z = urand() * L;
        ps->vel[i].x = ps->vel[i].y = ps->vel[i].z = 0; ps->mass[i] = 1; ps->charge[i] = 1; ps->species_id[i] = i & 1;
    }
}

static void check(const char *what, double v, double lim)
{
    int ok = v <= lim;
    printf("  %-66s %.3e  (limit %.0e) %s\n", what, v, lim, ok ? "ok" : "FAIL");
    if (!ok) fails++;
}

static void errors(const ParticleSystem *ps, const Vec3 *F, const Vec3 *R, double *rel, double *sumf, double *spec)
{
    int n = ps->n;
    double e2 = 0, s2 = 0, sx = 0, sy = 0, sz = 0, ds[2][4] = {{0}};
    for (int i = 0; i < n; i++) {
        double d[3] = { F[i].x - R[i].x, F[i].y - R[i].y, F[i].z - R[i].z };
        e2 += d[0] * d[0] + d[1] * d[1] + d[2] * d[2]; s2 += R[i].x * R[i].x + R[i].y * R[i].y + R[i].z * R[i].z;
        sx += F[i].x; sy += F[i].y; sz += F[i].z;
        int sp = ps->species_id[i] & 1;
        ds[sp][0] += d[0]; ds[sp][1] += d[1]; ds[sp][2] += d[2]; ds[sp][3] += 1;
    }
    *rel = sqrt(e2 / s2); *sumf = sqrt(sx * sx + sy * sy + sz * sz) / n;
    *spec = 0;
    for (int s = 0; s < 2; s++) if (ds[s][3] > 0)
        *spec = fmax(*spec, sqrt(ds[s][0] * ds[s][0] + ds[s][1] * ds[s][1] + ds[s][2] * ds[s][2]) / ds[s][3]);
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

/* median ms of reps force calls through the production dispatcher */
static double time_forces(GpuCtx *ctx, double L, int reps)
{
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    double t[64]; if (reps > 64) reps = 64;
    gpu_compute_forces(ctx, L, rmin2_, 1e18, gamma_);          /* warm-up */
    for (int r = 0; r < reps; r++) {
        cudaEventRecord(a);
        gpu_compute_forces(ctx, L, rmin2_, 1e18, gamma_);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); t[r] = ms;
    }
    qsort(t, reps, sizeof(double), cmp_d);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return t[reps / 2];
}

static double gpu_energy(GpuCtx *ctx, double L, double *abs_sum)
{
    double pe;
    gpu_compute_potential(ctx, L, rmin2_, 1e18, gamma_, &pe);
    double s = 0; for (int i = 0; i < ctx->n; i++) s += fabs(ctx->h_buf_x[i]);
    if (abs_sum) *abs_sum = s;
    return pe;
}

/* A / B: GPU FMM vs CPU reference at identical settings */
static void vs_cpu(ParticleSystem *ps, int p, int ws, int lev, int periodic, double L)
{
    int n = ps->n;
    GpuCtx ctx;
    if (gpu_ctx_init(&ctx, ps, 128) || gpu_upload_state(&ctx, ps)) { fails++; return; }
    double org[3] = { 0, 0, 0 };
    if (!periodic) {
        double lo[3] = { INFINITY, INFINITY, INFINITY }, hi[3] = { -INFINITY, -INFINITY, -INFINITY };
        for (int i = 0; i < n; i++) {
            double x[3] = { ps->pos[i].x, ps->pos[i].y, ps->pos[i].z };
            for (int a = 0; a < 3; a++) { lo[a] = fmin(lo[a], x[a]); hi[a] = fmax(hi[a], x[a]); }
        }
        L = fmax(hi[0] - lo[0], fmax(hi[1] - lo[1], hi[2] - lo[2]));
        L = L * (1.0 + 1e-9) + 1e-300;
        for (int a = 0; a < 3; a++) org[a] = 0.5 * (lo[a] + hi[a]) - 0.5 * L;
    }
    if (gpu_fmm_init(&ctx, p, ws, periodic, L, lev)) { fails++; gpu_ctx_free(&ctx); return; }
    if (!periodic) gpu_fmm_set_box(L, org);
    Vec3 *Fg = (Vec3 *)malloc(sizeof(Vec3) * n), *Fg2 = (Vec3 *)malloc(sizeof(Vec3) * n), *Fc = (Vec3 *)malloc(sizeof(Vec3) * n);
    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, Fg);
    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, Fg2);
    double ug = gpu_energy(&ctx, L, NULL);
    gpu_fmm_free(); gpu_ctx_free(&ctx);
    FmmCtx f; double uc;
    fmm_init(&f, n, p, ws, periodic, L, lev, 0);
    fmm_compute(&f, ps, Fc, rmin2_, gamma_, &uc);
    /* The energy is the difference of two large parts: the near field (P2P,
     * positive for like charges) and the far field (expansions, lattice term
     * c0 Q and background, negative). At N = 40960 they are +-1.1e6 while
     * U = -47, so rounding differences between GPU and CPU (summation order,
     * FMA) must be judged against |E_near| + |E_far|, not against U or
     * sum_i |pe_i| (pe_i already contains the cancellation). */
    double efar = 0.0;
    for (int k = 0; k < n; k++) efar += 0.5 * gamma_ * ps->charge[f.order[k]] * f.phi[k];
    double enear = uc - efar, scale = fabs(enear) + fabs(efar);
    fmm_free(&f);
    double rel, sf, sp;
    errors(ps, Fg, Fc, &rel, &sf, &sp);
    char buf[160];
    snprintf(buf, sizeof buf, "%s N=%d p=%d ws=%d level=%d: forces GPU vs CPU reference (rel RMS)",
             periodic ? "A. periodic" : "B. free", n, p, ws, lev);
    check(buf, rel, 1e-12);
    printf("     energy U_gpu = %.12g, U_cpu = %.12g; parts E_near = %.6e, E_far = %.6e\n", ug, uc, enear, efar);
    check("   energy |U_gpu - U_cpu| / (|E_near| + |E_far|)", fabs(ug - uc) / scale, 1e-12);
    check("   two GPU calls bitwise identical (0 = yes)", memcmp(Fg, Fg2, sizeof(Vec3) * n) ? 1.0 : 0.0, 0.0);
    free(Fg); free(Fg2); free(Fc);
}

static void mixed_vs_cpu(ParticleSystem *ps, int p, int ws, int lev, double L)
{
    int n = ps->n;
    GpuCtx ctx;
    if (gpu_ctx_init(&ctx, ps, 128) || gpu_upload_state(&ctx, ps)) { fails++; return; }
    gpu_fmm_set_mixed(1);
    if (gpu_fmm_init(&ctx, p, ws, 1, L, lev)) { fails++; gpu_ctx_free(&ctx); return; }
    Vec3 *Fg = (Vec3 *)malloc(sizeof(Vec3) * n), *Fg2 = (Vec3 *)malloc(sizeof(Vec3) * n), *Fc = (Vec3 *)malloc(sizeof(Vec3) * n);
    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, Fg);
    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, Fg2);
    gpu_fmm_free(); gpu_ctx_free(&ctx);
    gpu_fmm_set_mixed(0);
    FmmCtx f; double uc;
    fmm_init(&f, n, p, ws, 1, L, lev, 0);
    fmm_compute(&f, ps, Fc, rmin2_, gamma_, &uc);
    fmm_free(&f);
    double rel, sf, sp, f2 = 0.0;
    errors(ps, Fg, Fc, &rel, &sf, &sp);
    for (int i = 0; i < n; i++) f2 += Fc[i].x * Fc[i].x + Fc[i].y * Fc[i].y + Fc[i].z * Fc[i].z;
    char buf[160];
    snprintf(buf, sizeof buf, "A2. mixed precision N=%d p=%d ws=%d level=%d: GPU mixed vs CPU fp64 (/ pair scale)%s", n, p, ws, lev,
             (1 << lev) >= 2 * (ws + 1) ? "" : " [small box]");
    /* small box, image index: the pairs beyond L/2 in the wrapped near block
     * carry the FP32 error of dmin + kk L; in an ordered state that is ~3x the
     * level-3 value (CPU emulation, BCC sigma 0.04: 8.9e-7 vs 2.0e-7), so 2e-6 */
    check(buf, pair_rel_error(ps, Fg, Fc, pair_s2_), (1 << lev) >= 2 * (ws + 1) ? 1e-6 : 2e-6);
    printf("     (info) rel RMS over the net force %.3e; sum|F|^2 / sum S = %.4f (1 random, < 1 coupled)\n",
           rel, f2 / pair_s2_);
    check("    two GPU mixed calls bitwise identical (0 = yes)", memcmp(Fg, Fg2, sizeof(Vec3) * n) ? 1.0 : 0.0, 0.0);
    free(Fg); free(Fg2); free(Fc);
}

int main(int argc, char **argv)
{
    ParticleSystem ps;
    const char *src = argc > 1 ? argv[1] : "40960";
    int p = argc > 2 ? atoi(argv[2]) : 8, ws = argc > 3 ? atoi(argv[3]) : 2, lev = argc > 4 ? atoi(argv[4]) : -1;
    int reps = argc > 5 ? atoi(argv[5]) : 5, sweep = argc > 6 ? atoi(argv[6]) : 0;
    int n = atoi(src);
    if (n <= 0) { if (load_state(src, &ps)) { fprintf(stderr, "cannot read %s\n", src); return 2; } n = ps.n; }
    else random_system(&ps, n, cbrt((double)n));
    double L = cbrt((double)n);
    if (lev < 0) lev = fmmg_auto_level(n, 64);
    pair_s2_ = pair_force_scale2(&ps, L, rmin2_, gamma_, 4.0);
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("GPU FMM check on %s (N=%d, L=%.4f, gamma=%g, rmin=0.01), p=%d ws=%d leaf level %d (%.1f/leaf)\n",
           prop.name, n, L, gamma_, p, ws, lev, n / pow(8.0, lev));

    /* A, B */
    vs_cpu(&ps, p, ws, lev, 1, L);
    mixed_vs_cpu(&ps, p, ws, lev, L);
    { ParticleSystem pf; random_system(&pf, 4096, 16.0); vs_cpu(&pf, p, ws, 2, 0, 0.0); particle_system_free(&pf); }

    /* reference: GPU Ewald at tol 1e-12 */
    GpuCtx ctx;
    if (gpu_ctx_init(&ctx, &ps, 256) || gpu_upload_state(&ctx, &ps)) return 1;
    Vec3 *Fr = (Vec3 *)malloc(sizeof(Vec3) * n), *F = (Vec3 *)malloc(sizeof(Vec3) * n);
    EwaldCtx eh; double ur;
    ewald_init(&eh, n, L, 1e-12, 0, 0.5 * L, 0, ps.charge);
    gpu_ewald_init(&eh, ps.charge, n);
    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, Fr);
    ur = gpu_energy(&ctx, L, NULL);
    gpu_ewald_free(); ewald_free(&eh);

    printf("\nC. accuracy vs GPU Ewald (tol 1e-12) and D. speed (ms per force evaluation, median of %d)\n", reps);
    printf("  %-26s %10s %10s %10s %10s %10s %9s   stages: setup p2m+m2m m2l+l2l l2p p2p\n", "method", "relRMS", "relPair",
           "|sumF|/N", "spec/N", "dU/N", "ms");
    int cases = sweep ? 10 : 1;
    for (int c = 0; c < cases; c++)
        for (int prec = 0; prec <= 1; prec++) {
            int pp = sweep ? 4 + 2 * (c % 5) : p, ww = sweep ? 1 + c / 5 : ws;
            gpu_fmm_set_mixed(prec);
            if (gpu_fmm_init(&ctx, pp, ww, 1, L, lev)) { fails++; continue; }
            gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, F);
            double rel, sf, sp;
            errors(&ps, F, Fr, &rel, &sf, &sp);
            double u = gpu_energy(&ctx, L, NULL);                 /* energy path: always fp64 */
            double ms = time_forces(&ctx, L, reps), st[6];
            gpu_fmm_set_timing(1); gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_fmm_get_timing(st); gpu_fmm_set_timing(0);
            char name[64]; snprintf(name, sizeof name, "fmm p=%d ws=%d %s", pp, ww, prec ? "mixed" : "fp64");
            printf("  %-26s %10.3e %10.3e %10.3e %10.3e %+10.2e %9.2f   %.2f %.2f %.2f %.2f %.2f\n", name, rel,
                   pair_rel_error(&ps, F, Fr, pair_s2_), sf, sp, (u - ur) / n, ms,
                   st[0], st[1], st[2], st[3], st[4]);
            gpu_fmm_free();
        }
    gpu_fmm_set_mixed(0);
    /* Ewald as md_sim_gpu runs it, fp64 and mixed */
    for (int prec = 0; prec <= 1; prec++) {
        ewald_init(&eh, n, L, 1e-6, 0, 0.5 * L, 0, ps.charge);
        gpu_ewald_init(&eh, ps.charge, n);
        gpu_set_pair_precision(prec);
        gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(&ctx, F);
        double rel, sf, sp; errors(&ps, F, Fr, &rel, &sf, &sp);
        double ms = time_forces(&ctx, L, reps);
        printf("  %-26s %10.3e %10.3e %10.3e %10.3e %10s %9.2f\n", prec ? "ewald tol 1e-6, mixed" : "ewald tol 1e-6, fp64", rel,
               pair_rel_error(&ps, F, Fr, pair_s2_), sf, sp, "", ms);
        gpu_ewald_free(); ewald_free(&eh);
    }
    for (int prec = 0; prec <= 1; prec++) {
        gpu_set_pair_precision(prec);
        double ms = time_forces(&ctx, L, reps);
        printf("  %-26s %10s %10s %10s %10s %10s %9.2f   (minimum image: a different problem, for scale)\n",
               prec ? "allpairs, mixed" : "allpairs, fp64", "-", "-", "-", "-", "", ms);
    }
    gpu_set_pair_precision(0);
    gpu_ctx_free(&ctx);
    if (fails) { printf("\nFAIL: %d check(s) failed\n", fails); return 1; }
    printf("\nPASS: GPU FMM == CPU reference FMM (periodic, free), deterministic\n");
    return 0;
}
