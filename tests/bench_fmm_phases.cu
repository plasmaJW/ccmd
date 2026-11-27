/* md-sim-56: where the time and the memory of one GPU FMM force call go at large N, and what
 * moving the particle data between two GPUs costs -- the numbers that decide multi-GPU stage B
 * (docs/MULTI_GPU.txt: B1 replicated-data FMM vs B2 domain decomposition).
 *
 *   ./tests/bench_fmm_phases [N list, default "262144 1048576 4194304"]
 *   env: FMM_PREC=mixed|fp64|both (default mixed), REPS (default 5)
 *
 * System: as bench_scaling (uniform random, unit density, unit charges, gamma 0.05, rmin 0.01).
 * FMM ws = 2, p = 8 (research standard). For each N the leaf levels auto-1, auto, auto+1
 * (auto ~ 64 particles per leaf).
 * Per level: median over REPS force calls of the stages (cudaEvent, as compare_fmm_gpu)
 *   sort    keys, radix sort, gather, leaf starts
 *   up      P2M, M2M (and the FP32 copies of the multipoles for mixed M2L); p2m = P2M alone
 *   m2l     root, M2L, L2L
 *   l2p     background, L2P
 *   p2p     near field (+ reduction)
 * and the device memory the FMM allocates (cudaMemGetInfo before/after gpu_fmm_init) plus the
 * particle arrays of the context.
 * With two visible GPUs: the time to copy the positions (24 N bytes, fp64) GPU 0 -> GPU 1 and the
 * forces of half the particles back (12 N bytes), with the stage A layer (gpu_multi_push/pull).
 * That is the per-step communication of a replicated-data scheme (B1).
 * md-sim-58: with two or more GPUs, the FMM force call itself over 2 .. G GPUs (stage B1, replicated data)
 * at the fastest level: median wall time, speed-up, and whether the forces equal the 1-GPU forces bit
 * for bit.
 * md-sim-60: for every G also one timed call: the stages of each GPU (sort, up, m2l, l2p, p2p, own total)
 * and the whole call seen by GPU 0 (until the results are gathered and scattered); the difference
 * between that and the slowest GPU is waiting/serialization. Optional diagnostic BENCH_SPLIT=s: the
 * same over 1..G GPUs with p2p_split s (more P2P blocks per leaf; NOT bit-identical to the default,
 * only to see whether the P2P of a GPU's share is short of blocks).
 * md-sim-69: per level also the per-level M2L launches of md-sim-68 (gpu_fmm_set_m2l_old): m2l column time,
 * bit identity (same sums, same order).
 * md-sim-62: per level also the one-thread background sum of md-sim-61 (gpu_fmm_set_bg_old): its l2p
 * column time and bit identity of the forces (same sums in the same order: must be identical).
 * md-sim-61: the timed call also shows R, the P2P target split each GPU chose (results do not depend on R).
 * Diagnostic BENCH_TSPLIT=R: 1..G GPUs with R forced (MD_FMM_P2P_TSPLIT); unlike BENCH_SPLIT these forces
 * must equal the default 1-GPU forces bit for bit, and the bench checks that.
 * md-sim-57: per level also the P2M of md-sim-56 (gpu_fmm_set_p2m_old) -- its time, and how far the
 * forces of the two P2M kernels are apart. md-sim-59: the criterion is max|dF| / max|F| <= 1e-14, not
 * bit identity. Same formulas and summation order, but the compiler may contract a * b + c into an FMA
 * differently in the two kernels: on sm_89 (4090) the forces came out bit-identical, on sm_90 (GH200,
 * GH200 job 1274138) they differ by 7e-19 .. 1.2e-17 of max|F| (last bits of the multipoles; the FMM
 * itself is accurate to ~3e-7). The multi-GPU check below stays bit for bit (same kernels everywhere).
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
#include "gpu_ctx.h"
#include "gpu_force.h"
#include "gpu_fmm.h"
#include "gpu_multi.h"
#include "../src/fmm_gpu_tables.h"
}

static const double gamma_ = 0.05, rmin2_ = 1e-4;
static unsigned long long rs_ = 0x9E3779B97F4A7C15ULL;
static double urand(void) { rs_ ^= rs_ << 13; rs_ ^= rs_ >> 7; rs_ ^= rs_ << 17; return (rs_ >> 11) * (1.0 / 9007199254740992.0); }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double wall(void) { struct timeval tv; gettimeofday(&tv, NULL); return tv.tv_sec + 1e-6 * tv.tv_usec; }
static double used_mb(void) { size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot); return (double)(tot - fr) / 1048576.0; }

static int g_p2m_diff = 0, g_multi_diff = 0, g_bg_diff = 0, g_m2l_diff = 0;
static char g_stage_lines[9][1200];
static double median(double *v, int n) { qsort(v, n, sizeof(double), cmp_d); return v[n / 2]; }

/* one FMM setup: prints a row; returns total ms, or -1 if the level does not fit */
static double run_level(GpuCtx *ctx, double L, int lev, int mixed, int reps, double base_mb)
{
    gpu_fmm_set_mixed(mixed);
    double m0 = used_mb();
    if (gpu_fmm_init(ctx, 8, 2, 1, L, lev) != 0) {
        cudaGetLastError();
        printf("    lev %d  %-5s  init failed (memory?)\n", lev, mixed ? "mixed" : "fp64");
        gpu_fmm_free(); gpu_fmm_set_mixed(0);
        return -1.0;
    }
    double fmm_mb = used_mb() - m0;
    gpu_compute_forces(ctx, L, rmin2_, 1e18, gamma_);              /* warm-up */
    double st[7][16];
    if (reps > 16) reps = 16;
    gpu_fmm_set_timing(1);
    for (int r = 0; r < reps; r++) {
        double t[6];
        gpu_compute_forces(ctx, L, rmin2_, 1e18, gamma_);
        gpu_fmm_get_timing(t);
        for (int k = 0; k < 6; k++) st[k][r] = t[k];
        st[6][r] = gpu_fmm_p2m_ms();
    }
    double m[7];
    for (int k = 0; k < 7; k++) m[k] = median(st[k], reps);
    /* the P2M of md-sim-56: time and bit-identity of the forces */
    int n = ctx->n;
    Vec3 *Fa = (Vec3 *)malloc(sizeof(Vec3) * n), *Fb = (Vec3 *)malloc(sizeof(Vec3) * n);
    gpu_compute_forces(ctx, L, rmin2_, 1e18, gamma_); gpu_download_forces(ctx, Fa);
    gpu_fmm_set_p2m_old(1);
    gpu_compute_forces(ctx, L, rmin2_, 1e18, gamma_);
    double old_ms = gpu_fmm_p2m_ms();
    gpu_download_forces(ctx, Fb);
    gpu_fmm_set_p2m_old(0);
    /* md-sim-62: the one-thread background sum of md-sim-61 -- time of the l2p column, bit identity */
    double tbg[6];
    Vec3 *Fc = (Vec3 *)malloc(sizeof(Vec3) * n);
    gpu_fmm_set_bg_old(1);
    gpu_compute_forces(ctx, L, rmin2_, 1e18, gamma_);
    gpu_fmm_get_timing(tbg);
    gpu_download_forces(ctx, Fc);
    gpu_fmm_set_bg_old(0);
    const int bg_same = memcmp(Fa, Fc, sizeof(Vec3) * n) == 0;
    if (!bg_same) g_bg_diff++;
    /* md-sim-69/70: the two M2L variants forced -- m2l column (median of 3) and bit identity with the default */
    gpu_compute_forces(ctx, L, rmin2_, 1e18, gamma_);
    const int auto_one = gpu_fmm_m2l_one_used();
    double tmv[2][3];
    int m2l_same = 1;
    for (int v = 0; v < 2; v++) {
        gpu_fmm_set_m2l_mode(v == 0 ? 1 : 2);
        for (int r = 0; r < 3; r++) { double t6[6]; gpu_compute_forces(ctx, L, rmin2_, 1e18, gamma_); gpu_fmm_get_timing(t6); tmv[v][r] = t6[2]; }
        gpu_download_forces(ctx, Fc);
        if (memcmp(Fa, Fc, sizeof(Vec3) * n) != 0) m2l_same = 0;
    }
    gpu_fmm_set_m2l_mode(0);
    const double m2l_old = median(tmv[0], 3), m2l_one = median(tmv[1], 3);
    if (!m2l_same) g_m2l_diff++;
    free(Fc);
    gpu_fmm_set_timing(0);
    int same = memcmp(Fa, Fb, sizeof(Vec3) * n) == 0;
    double dmax = 0.0, fmax = 0.0;
    for (int i = 0; i < n; i++) {
        double dx = Fa[i].x - Fb[i].x, dy = Fa[i].y - Fb[i].y, dz = Fa[i].z - Fb[i].z;
        double d2 = dx * dx + dy * dy + dz * dz, f2 = Fb[i].x * Fb[i].x + Fb[i].y * Fb[i].y + Fb[i].z * Fb[i].z;
        if (d2 > dmax) dmax = d2;
        if (f2 > fmax) fmax = f2;
    }
    free(Fa); free(Fb);
    const double rel = fmax > 0.0 ? sqrt(dmax / fmax) : 0.0;
    if (rel > 1e-14) g_p2m_diff++;
    printf("    lev %d  %-5s  %5.1f/leaf  sort %7.2f  up %7.2f (p2m %6.2f; md-sim-56 p2m %7.2f)  m2l %7.2f  l2p %7.2f  p2p %7.2f"
           "  | total %8.2f ms   mem %4.0f B/particle   P2M new vs old: %s\n",
           lev, mixed ? "mixed" : "fp64", (double)n / (1 << (3 * lev)), m[0], m[1], m[6], old_ms, m[2], m[3], m[4], m[5],
           (fmm_mb + base_mb) * 1048576.0 / n, same ? "forces identical" : (rel <= 1e-14 ? "round-off" : "DIFFERENT"));
    if (!same) printf("      max |dF| / max |F| = %.2e (limit 1e-14)\n", rel);
    printf("      background sum: l2p column %.2f ms (md-sim-61 one-thread sum: %.2f ms), forces %s\n",
           m[3], tbg[3], bg_same ? "identical" : "DIFFERENT");
    printf("      M2L: one launch per level %.2f ms | all levels in one launch %.2f ms (x%.2f) | automatic: %s; forces %s\n",
           m2l_old, m2l_one, m2l_one > 0 ? m2l_old / m2l_one : 0.0, auto_one ? "one launch" : "per level",
           m2l_same ? "identical" : "DIFFERENT");
    fflush(stdout);
    gpu_fmm_free(); gpu_fmm_set_mixed(0);
    return m[5];
}

int main(int argc, char **argv)
{
    int Ns[16], nN = 0;
    if (argc > 1) for (int a = 1; a < argc && nN < 16; a++) Ns[nN++] = atoi(argv[a]);
    else { Ns[0] = 262144; Ns[1] = 1048576; Ns[2] = 4194304; nN = 3; }
    const char *pe = getenv("FMM_PREC");
    int pmin = 1, pmax = 1;                                   /* mixed */
    if (pe && strcmp(pe, "fp64") == 0) pmin = pmax = 0;
    if (pe && strcmp(pe, "both") == 0) { pmin = 0; pmax = 1; }
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 5;
    if (reps < 1) reps = 1;
    int ndev = 0; cudaGetDeviceCount(&ndev);
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("FMM ws=2 p=8 stages on %s (%d SMs, %.0f GB); median of %d calls; ms per force call\n",
           prop.name, prop.multiProcessorCount, prop.totalGlobalMem / 1073741824.0, reps);
    gpu_ctx_set_quiet(1);
    gpu_multi_set_quiet(1);
    for (int a = 0; a < nN; a++) {
        int n = Ns[a];
        double L = cbrt((double)n);
        ParticleSystem ps; particle_system_alloc(&ps, n);
        for (int i = 0; i < n; i++) {
            ps.pos[i].x = urand() * L; ps.pos[i].y = urand() * L; ps.pos[i].z = urand() * L;
            ps.vel[i].x = ps.vel[i].y = ps.vel[i].z = 0; ps.mass[i] = 1; ps.charge[i] = 1; ps.species_id[i] = i & 1;
        }
        double m0 = used_mb();
        GpuCtx ctx;
        if (gpu_ctx_init(&ctx, &ps, 256) || gpu_upload_state(&ctx, &ps)) {
            printf("  N=%d: context does not fit\n", n); particle_system_free(&ps); continue;
        }
        double base_mb = used_mb() - m0;
        int la = fmmg_auto_level(n, 64);
        printf("  N=%d (auto level %d)\n", n, la);
        double best = 1e30; int bestlev = -1, bestprec = -1;
        for (int prec = pmax; prec >= pmin; prec--)
            for (int lev = la - 1; lev <= la + 1; lev++) {
                if (lev < 2) continue;
                double t = run_level(&ctx, L, lev, prec, reps, base_mb);
                if (t > 0 && t < best) { best = t; bestlev = lev; bestprec = prec; }
            }
        if (bestlev >= 0)
            printf("    fastest: lev %d %s %.2f ms\n", bestlev, bestprec ? "mixed" : "fp64", best);
        if (ndev >= 2 && bestlev >= 0) {   /* md-sim-58: the FMM over 2 .. ndev GPUs at the fastest level */
            Vec3 *F1 = (Vec3 *)malloc(sizeof(Vec3) * n), *Fg = (Vec3 *)malloc(sizeof(Vec3) * n);
            gpu_fmm_set_mixed(bestprec);
            double t1 = -1.0;
            for (int G = 1; G <= ndev; G++) {
                if (G > 1 && gpu_multi_init(&ctx, G) != 0) { gpu_multi_free(); break; }
                if (gpu_fmm_init(&ctx, 8, 2, 1, L, bestlev) != 0) { cudaGetLastError(); gpu_multi_free(); break; }
                gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_);                        /* warm-up */
                double tt[16];
                int rr = reps < 16 ? reps : 16;
                for (int r = 0; r < rr; r++) {
                    double t0 = wall();
                    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_);
                    tt[r] = 1e3 * (wall() - t0);
                }
                double tg = median(tt, rr);
                gpu_download_forces(&ctx, G == 1 ? F1 : Fg);
                if (G > 1) {   /* md-sim-60: one timed call, stages per GPU */
                    gpu_fmm_set_timing(1);
                    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_);
                    gpu_fmm_set_timing(0);
                    char line[1024]; int len = 0; double tmax = 0.0, tc = 0.0;
                    for (int h = 0; h < G; h++) {
                        double t[6];
                        tc = gpu_fmm_get_timing_gpu(h, t);
                        if (t[5] > tmax) tmax = t[5];
                        len += snprintf(line + len, sizeof(line) - len, "\n        GPU %d: sort %.2f up %.2f m2l %.2f l2p %.2f p2p %.2f (R %d) = %.2f ms",
                                        h, t[0], t[1], t[2], t[3], t[4], gpu_fmm_p2p_tsplit(h), t[5]);
                    }
                    snprintf(g_stage_lines[G], sizeof(g_stage_lines[G]), "      %d GPUs, one timed call: on GPU 0 %.2f ms, slowest GPU %.2f ms, gather+wait %.2f ms%s",
                             G, tc, tmax, tc - tmax, line);
                }
                gpu_fmm_free();
                gpu_multi_free();
                if (G == 1) { t1 = tg; printf("    FMM over GPUs (lev %d %s): 1 GPU %.2f ms", bestlev, bestprec ? "mixed" : "fp64", tg); continue; }
                int same = memcmp(F1, Fg, sizeof(Vec3) * n) == 0;
                if (!same) g_multi_diff++;
                printf("  | %d GPUs %.2f ms x%.2f %s", G, tg, t1 / tg, same ? "identical" : "DIFFERENT");
            }
            printf("\n");
            for (int G = 2; G <= ndev && G < 9; G++) if (g_stage_lines[G][0]) { printf("%s\n", g_stage_lines[G]); g_stage_lines[G][0] = 0; }
            const char *bt = getenv("BENCH_TSPLIT");
            if (bt && atoi(bt) > 0) {   /* diagnostic: forced P2P target split; must stay bit-identical */
                setenv("MD_FMM_P2P_TSPLIT", bt, 1);
                printf("    diagnostic P2P target split R=%d (must be bit-identical):", atoi(bt));
                for (int G = 1; G <= ndev; G++) {
                    if (G > 1 && gpu_multi_init(&ctx, G) != 0) { gpu_multi_free(); break; }
                    if (gpu_fmm_init(&ctx, 8, 2, 1, L, bestlev) != 0) { cudaGetLastError(); gpu_multi_free(); break; }
                    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_);
                    double tt[16]; int rr = reps < 16 ? reps : 16;
                    for (int r = 0; r < rr; r++) { double t0 = wall(); gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); tt[r] = 1e3 * (wall() - t0); }
                    double tg = median(tt, rr);
                    gpu_download_forces(&ctx, Fg);
                    gpu_fmm_free(); gpu_multi_free();
                    int same = memcmp(F1, Fg, sizeof(Vec3) * n) == 0;
                    if (!same) g_multi_diff++;
                    printf("  %d GPU%s %.2f ms (x%.2f vs default 1 GPU) %s", G, G > 1 ? "s" : "", tg, t1 / tg, same ? "identical" : "DIFFERENT");
                }
                printf("\n");
                unsetenv("MD_FMM_P2P_TSPLIT");
            }
            const char *bs = getenv("BENCH_SPLIT");
            if (bs && atoi(bs) > 0) {   /* diagnostic: more P2P blocks per leaf (not the production split) */
                setenv("MD_FMM_P2P_SPLIT", bs, 1);
                printf("    diagnostic p2p_split=%d (not bit-identical to the default):", atoi(bs));
                for (int G = 1; G <= ndev; G++) {
                    if (G > 1 && gpu_multi_init(&ctx, G) != 0) { gpu_multi_free(); break; }
                    if (gpu_fmm_init(&ctx, 8, 2, 1, L, bestlev) != 0) { cudaGetLastError(); gpu_multi_free(); break; }
                    gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_);
                    double tt[16]; int rr = reps < 16 ? reps : 16;
                    for (int r = 0; r < rr; r++) { double t0 = wall(); gpu_compute_forces(&ctx, L, rmin2_, 1e18, gamma_); tt[r] = 1e3 * (wall() - t0); }
                    double tg = median(tt, rr);
                    gpu_fmm_free(); gpu_multi_free();
                    printf("  %d GPU%s %.2f ms (x%.2f vs default 1 GPU)", G, G > 1 ? "s" : "", tg, t1 / tg);
                }
                printf("\n");
                unsetenv("MD_FMM_P2P_SPLIT");
            }
            gpu_fmm_set_mixed(0);
            free(F1); free(Fg);
        }
        if (ndev >= 2) {
            if (gpu_multi_init(&ctx, 2) == 0) {
                const GpuPart *q = gpu_multi_part(1);
                size_t b = (size_t)n * sizeof(double), bh = (size_t)(q->i1 - q->i0) * sizeof(double);
                double t[16];
                for (int r = 0; r < reps && r < 16; r++) {
                    double t0 = wall();
                    gpu_multi_push(1, q->pos_x, ctx.d_pos_x, b);
                    gpu_multi_push(1, q->pos_y, ctx.d_pos_y, b);
                    gpu_multi_push(1, q->pos_z, ctx.d_pos_z, b);
                    gpu_multi_sync("push");
                    double t1 = wall();
                    gpu_multi_pull(1, ctx.d_frc_x + q->i0, q->frc_x + q->i0, bh);
                    gpu_multi_pull(1, ctx.d_frc_y + q->i0, q->frc_y + q->i0, bh);
                    gpu_multi_pull(1, ctx.d_frc_z + q->i0, q->frc_z + q->i0, bh);
                    gpu_multi_sync("pull");
                    t[r] = 1e3 * (wall() - t0);
                    (void)t1;
                }
                int rr = reps < 16 ? reps : 16;
                double tc = median(t, rr);
                printf("    2 GPUs, replicated data: positions out (%.0f MB) + half the forces back (%.0f MB): %.2f ms"
                       " (%.1f GB/s, peer copies %s)\n",
                       3 * b / 1048576.0, 3 * bh / 1048576.0, tc, (3.0 * b + 3.0 * bh) / (tc * 1e-3) / 1e9,
                       gpu_multi_direct() ? "direct" : "through host memory");
                if (bestlev >= 0)
                    printf("    -> B1 bound: (fastest %.2f ms)/2 + copies %.2f ms = %.2f ms, speed-up at most x%.2f\n",
                           best, tc, best / 2 + tc, best / (best / 2 + tc));
            }
            gpu_multi_free();
        }
        gpu_ctx_free(&ctx);
        particle_system_free(&ps);
    }
    if (g_p2m_diff) { printf("FAIL: the new P2M changed the forces beyond round-off (1e-14) at %d level(s)\n", g_p2m_diff); return 1; }
    if (g_m2l_diff) { printf("FAIL: the one-launch M2L changed the forces at %d level(s)\n", g_m2l_diff); return 1; }
    printf("PASS: M2L in one launch == per-level launches == automatic (forces bit-identical) at every N and level\n");
    if (g_bg_diff) { printf("FAIL: the new background sum changed the forces at %d level(s)\n", g_bg_diff); return 1; }
    printf("PASS: new background sum == md-sim-61 one-thread sum (forces bit-identical) at every N and level\n");
    if (g_multi_diff) { printf("FAIL: the FMM over several GPUs differs from 1 GPU in %d case(s)\n", g_multi_diff); return 1; }
    if (ndev >= 2) printf("PASS: FMM over 2..%d GPUs == 1 GPU (forces bit-identical)\n", ndev);
    printf("PASS: new P2M == md-sim-56 P2M within round-off (max|dF|/max|F| <= 1e-14) at every N and level\n");
    return 0;
}
