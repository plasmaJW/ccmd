/* CPU emulation of the GPU FMM (src/fmm_gpu_core.h): the kernel bodies are
 * called in plain loops, in the order src/fmm_gpu.cu launches them, with a
 * stable counting sort in place of the CUB radix sort (same permutation).
 * Compared element by element with the CPU reference FMM (src/fmm_cpu.c) at
 * the same p, ws and leaf level: the two compute the same sums in a
 * different order, so forces and energy must agree to rounding (~1e-13).
 * Also checks bitwise determinism (two calls give identical bits).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "fmm.h"
#include "../src/fmm_gpu_core.h"
#include "../src/fmm_gpu_tables.h"
#include "pair_scale.h"

static int fail = 0;
static void check(const char *what, double val, double lim)
{
    int ok = val <= lim;
    printf("  %-62s %.3e  (limit %.0e) %s\n", what, val, lim, ok ? "ok" : "FAIL");
    if (!ok) fail = 1;
}
static unsigned long long rs = 0x9E3779B97F4A7C15ULL;
static double urand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (rs >> 11) * (1.0 / 9007199254740992.0); }

/* the emulated device run; returns total energy */
static double g_abs_pe;
static int g_force_split = 0;   /* > 0: use this p2p_split instead of the automatic one */
static int g_m2l_old = 0;       /* md-sim-69: 1 = M2L + L2L per level (md-sim-68 k_m2l), 0 = k_m2l_all then k_l2l */
static int g_K = 1;             /* md-sim-85: roots along z (box L x L x K L) */
static double emu_run(const ParticleSystem *ps, int p, int ws, int periodic, double L, int lev,
                      double rmin2, double gamma, Vec3 *F, int mixed)
{
    int n = ps->n;
    FmmTables tb;
    const int K = periodic ? g_K : 1;
    if (periodic) fmmg_build_tables_box(&tb, p, ws, 1, L, K, lev);
    double org[3] = { 0, 0, 0 };
    if (!periodic) {   /* host computes the bounding cube, as fmm_cpu.c */
        double lo[3] = { INFINITY, INFINITY, INFINITY }, hi[3] = { -INFINITY, -INFINITY, -INFINITY };
        for (int i = 0; i < n; i++) {
            double x[3] = { ps->pos[i].x, ps->pos[i].y, ps->pos[i].z };
            for (int a = 0; a < 3; a++) { lo[a] = fmin(lo[a], x[a]); hi[a] = fmax(hi[a], x[a]); }
        }
        L = fmax(hi[0] - lo[0], fmax(hi[1] - lo[1], hi[2] - lo[2]));
        L = L * (1.0 + 1e-9) + 1e-300;
        for (int a = 0; a < 3; a++) org[a] = 0.5 * (lo[a] + hi[a]) - 0.5 * L;
        fmmg_build_tables(&tb, p, ws, 0, L, lev);
    }
    FmmDev d;
    memset(&d, 0, sizeof(d));
    d.n = n; d.p = p; d.ws = ws; d.periodic = periodic; d.lev = lev; d.nside = 1 << lev;
    d.nleaf = d.nside * d.nside * d.nside * K; d.nc = tb.nc; d.nc2 = tb.nc2; d.ns_off = tb.ns_off; d.nc_total = tb.nc_total;
    d.L = L; d.hleaf = L / d.nside;
    d.K = K; d.Lz = L * K;
    d.scale64z = (float)(d.Lz * MD_TWO_POW_M64); d.Lzf = (float)d.Lz; d.invLzf = (float)(1.0 / d.Lz);
    d.scale40z = (float)(d.Lz / 16777216.0);
    double *x = malloc(sizeof(double) * n), *y = malloc(sizeof(double) * n), *z = malloc(sizeof(double) * n);
    for (int i = 0; i < n; i++) { x[i] = ps->pos[i].x; y[i] = ps->pos[i].y; z[i] = ps->pos[i].z; }
    d.x = x; d.y = y; d.z = z; d.q = ps->charge;
    d.key = malloc(sizeof(int) * n); d.perm = malloc(sizeof(int) * n);
    d.key_s = malloc(sizeof(int) * n); d.perm_s = malloc(sizeof(int) * n);
    d.ub = malloc(sizeof(double) * (3 * n + 3)); d.u = malloc(sizeof(double) * 3 * n); d.qs = malloc(sizeof(double) * n);
    d.leaf_start = malloc(sizeof(int) * (d.nleaf + 1));
    d.lev_off = tb.lev_off;
    d.M = malloc(sizeof(fmm_c) * d.nc * d.nc_total); d.Lc = malloc(sizeof(fmm_c) * d.nc * d.nc_total);
    d.Rtab = tb.Rtab; d.Itab = tb.Itab; d.T = tb.T; d.rs = tb.rs; d.is = tb.is; d.Itf = tb.Itf;
    d.X = malloc(sizeof(uint64_t) * 3 * n); d.Mf = malloc(sizeof(fmm_cf) * d.nc * d.nc_total);
    d.scale64 = (float)(L * MD_TWO_POW_M64);
    d.Lf = (float)L; d.invLf = (float)(1.0 / L); d.scale40 = (float)(L / 16777216.0);
    d.mixed_m2l = mixed && periodic;
    d.mixed_p2p = (mixed && periodic) ? (d.nside >= 2 * (ws + 1) ? 1 : 2) : 0;
    d.p2p_split = g_force_split > 0 ? g_force_split : fmmg_p2p_split_count(n, d.nleaf, ws);
    d.p2p_part = d.p2p_split > 1 ? malloc(sizeof(double) * 4 * (size_t)n * d.p2p_split) : NULL;
    d.bg = malloc(sizeof(double) * 5 * (d.nleaf + 1));
    d.phi = malloc(sizeof(double) * n); d.grad = malloc(sizeof(double) * 3 * n);
    double *fx = malloc(sizeof(double) * n), *fy = malloc(sizeof(double) * n), *fz = malloc(sizeof(double) * n), *pe = malloc(sizeof(double) * n);
    d.fx = fx; d.fy = fy; d.fz = fz; d.pe = pe;
    for (int a = 0; a < 3; a++) d.ub[3 * n + a] = org[a];
    fmm_c W[FMM_NC(FMM_GPU_PMAX)];

    /* ---- the launch sequence of fmm_gpu.cu ---- */
    for (int i = 0; i < n; i++) fmmg_keys(&d, i);
    {   /* stable sort by key == CUB radix sort */
        int *cnt = calloc(d.nleaf + 1, sizeof(int));
        for (int i = 0; i < n; i++) cnt[d.key[i] + 1]++;
        for (int c = 0; c < d.nleaf; c++) cnt[c + 1] += cnt[c];
        for (int i = 0; i < n; i++) { int k = cnt[d.key[i]]++; d.key_s[k] = d.key[i]; d.perm_s[k] = d.perm[i]; }
        free(cnt);
    }
    for (int k = 0; k < n; k++) fmmg_gather(&d, k);
    for (int c = 0; c <= d.nleaf; c++) fmmg_leafstart(&d, c);
    int nh = FMM_NH(p);
    for (int c = 0; c < d.nleaf; c++) for (int t = 0; t < nh; t++) fmmg_p2m(&d, c, t);
    for (int l = lev - 1; l >= 0; l--) for (int c = 0; c < (K << (3 * l)); c++) for (int t = 0; t < nh; t++) fmmg_m2m(&d, l, c, t);
    if (d.mixed_m2l) for (int l = 1; l <= lev; l++) for (int c = 0; c < (K << (3 * l)); c++) for (int t = 0; t < d.nc; t++) fmmg_mf(&d, l, c, t);
    for (int rt = 0; rt < K; rt++) for (int t = 0; t < nh; t++) fmmg_root(&d, rt, t);
    if (g_m2l_old) for (int l = 1; l <= lev; l++) for (int c = 0; c < (K << (3 * l)); c++) for (int t = 0; t < nh; t++) {
        const int G = FMM_M2L_GROUPS;          /* as k_m2l: G partial sums, added in order */
        double pr[FMM_M2L_GROUPS], pi[FMM_M2L_GROUPS], br = 0.0, bi = 0.0;
        for (int g = 0; g < G; g++) fmmg_m2l_part(&d, l, c, t, g, G, &pr[g], &pi[g]);
        for (int g = 0; g < G; g++) { br += pr[g]; bi += pi[g]; }
        fmmg_m2l_finish(&d, l, c, t, br, bi);
    } else {   /* md-sim-69, as k_m2l_all (all levels; raw sums in Lc's own slots) then k_l2l level by level */
        for (int l = lev; l >= 1; l--) for (int c = 0; c < (K << (3 * l)); c++) for (int t = 0; t < nh; t++) {
            const int G = FMM_M2L_GROUPS;
            double pr[FMM_M2L_GROUPS], pi[FMM_M2L_GROUPS], br = 0.0, bi = 0.0;
            for (int g = 0; g < G; g++) fmmg_m2l_part(&d, l, c, t, g, G, &pr[g], &pi[g]);
            for (int g = 0; g < G; g++) { br += pr[g]; bi += pi[g]; }
            int k, ll;
            fmmg_half_nm(t, &k, &ll);
            fmm_c *Lo = d.Lc + (size_t)(d.lev_off[l] + c) * d.nc;
            Lo[FMM_IDX(k, ll)].re = br; Lo[FMM_IDX(k, ll)].im = bi;
        }
        for (int l = 1; l <= lev; l++) for (int c = 0; c < (K << (3 * l)); c++) for (int t = 0; t < nh; t++) {
            int k, ll;
            fmmg_half_nm(t, &k, &ll);
            const fmm_c v = d.Lc[(size_t)(d.lev_off[l] + c) * d.nc + FMM_IDX(k, ll)];
            fmmg_m2l_finish(&d, l, c, t, v.re, v.im);
        }
    }
    if (periodic) { for (int c = 0; c < d.nleaf; c++) fmmg_bgleaf(&d, c); fmmg_bgtotal(&d); }
    for (int k = 0; k < n; k++) fmmg_l2p(&d, k, W);
    /* P2P exactly as k_p2p: p2p_split blocks per leaf, targets in rounds, source tiles */
    const int T = FMM_P2P_TILE, want_pe = !mixed, S = d.p2p_split, Wn = 2 * ws + 1;
    for (int c = 0; c < d.nleaf; c++) for (int s = 0; s < S; s++) {
        int start = d.leaf_start[c], cnt = d.leaf_start[c + 1] - start, q0, q1;
        fmmg_p2p_range(ws, S, s, &q0, &q1);
        for (int r0 = 0; r0 < cnt; r0 += T)
            for (int tid = 0; tid < T && r0 + tid < cnt; tid++) {
                int k = start + r0 + tid;
                double f[4] = { 0, 0, 0, 0 };
                for (int q = q0; q < q1; q++) {
                    int ox = q / (Wn * Wn) - ws, oy = (q / Wn) % Wn - ws, oz = q % Wn - ws;
                    int sc; double sh[3];
                    if (!fmmg_neighbour(&d, c, ox, oy, oz, &sc, sh)) continue;
                    float shL[3] = { (float)sh[0], (float)sh[1], (float)sh[2] };
                    int js = d.leaf_start[sc], jn = d.leaf_start[sc + 1], self = !ox && !oy && !oz;
                    for (int j0 = js; j0 < jn; j0 += T) {
                        int m = jn - j0 < T ? jn - j0 : T;
                        if (d.mixed_p2p == 1) {
                            float pf[3];
                            fmmg_p2p_tile32(d.X + 3 * j0, d.X + 3 * j0 + 1, d.X + 3 * j0 + 2, 3, d.qs + j0, m, j0, k, self,
                                            d.X + 3 * k, (float)(gamma * d.qs[k]), d.scale64, K > 1 ? d.scale64z : d.scale64,
                                            (float)rmin2, (float)(1.0 / rmin2), pf);
                            f[0] += pf[0]; f[1] += pf[1]; f[2] += pf[2];
                        } else if (d.mixed_p2p == 2) {
                            float pf[3];
                            fmmg_p2p_tile32s(d.X + 3 * j0, d.X + 3 * j0 + 1, d.X + 3 * j0 + 2, 3, d.qs + j0, m, j0, k, self,
                                             d.X + 3 * k, (float)(gamma * d.qs[k]), &d, shL, (float)rmin2, (float)(1.0 / rmin2), pf);
                            f[0] += pf[0]; f[1] += pf[1]; f[2] += pf[2];
                        } else {
                            fmmg_p2p_tile64(d.u + 3 * j0, d.u + 3 * j0 + 1, d.u + 3 * j0 + 2, 3, d.qs + j0, m, j0, k, self,
                                            d.u + 3 * k, sh, d.qs[k], rmin2, gamma, want_pe, f);
                        }
                    }
                }
                if (S == 1) fmmg_p2p_final(&d, k, f, gamma, want_pe);
                else memcpy(d.p2p_part + ((size_t)s * n + k) * 4, f, sizeof f);
            }
    }
    if (S > 1) for (int k = 0; k < n; k++) fmmg_p2p_reduce(&d, k, gamma, want_pe);
    free(d.p2p_part);

    double u = 0;
    g_abs_pe = 0;
    for (int i = 0; i < n; i++) { F[i].x = fx[i]; F[i].y = fy[i]; F[i].z = fz[i]; u += pe[i]; double gp = gamma * ps->charge[i] * d.phi[i]; g_abs_pe += 0.5 * (fabs(gp) + fabs(2.0 * pe[i] - gp)); }
    free(x); free(y); free(z); free(d.key); free(d.perm); free(d.key_s); free(d.perm_s); free(d.ub); free(d.u); free(d.qs);
    free(d.X); free(d.Mf); free(d.leaf_start); free(d.M); free(d.Lc); free(d.bg); free(d.phi); free(d.grad); free(fx); free(fy); free(fz); free(pe);
    fmmg_free_tables(&tb);
    return u;
}

static void compare(const char *name, ParticleSystem *ps, int p, int ws, int periodic, double L, int lev)
{
    int n = ps->n;
    double rmin2 = 1e-4, gamma = 0.6;
    Vec3 *Fe = malloc(sizeof(Vec3) * n), *Fe2 = malloc(sizeof(Vec3) * n), *Fc = malloc(sizeof(Vec3) * n);
    double ue = emu_run(ps, p, ws, periodic, L, lev, rmin2, gamma, Fe, 0);
    g_m2l_old = 1;   /* md-sim-69: the second call with the per-level M2L of md-sim-68: must be bit-identical */
    double ue2 = emu_run(ps, p, ws, periodic, L, lev, rmin2, gamma, Fe2, 0);
    g_m2l_old = 0;
    FmmCtx f; double uc;
    fmm_init_box(&f, n, p, ws, periodic, L, periodic ? g_K : 1, lev, 0);
    fmm_compute(&f, ps, Fc, rmin2, gamma, &uc);
    fmm_free(&f);
    double e2 = 0, s2 = 0; int same = (ue == ue2);
    for (int i = 0; i < n; i++) {
        double dx = Fe[i].x - Fc[i].x, dy = Fe[i].y - Fc[i].y, dz = Fe[i].z - Fc[i].z;
        e2 += dx * dx + dy * dy + dz * dz; s2 += Fc[i].x * Fc[i].x + Fc[i].y * Fc[i].y + Fc[i].z * Fc[i].z;
        if (memcmp(&Fe[i], &Fe2[i], sizeof(Vec3))) same = 0;
    }
    char buf[128];
    snprintf(buf, sizeof buf, "%s K=%d p=%d ws=%d lev=%d: force rel RMS (emulated GPU vs fmm_cpu)", name, periodic ? g_K : 1, p, ws, lev);
    check(buf, sqrt(e2 / s2), 1e-12);
    /* the energy is a sum of large cancelling parts (periodic: near block ~ +N/L,
     * c0 Q and background ~ -N/L): compare with the size of the parts,
     * sum_i (|near_i| + |far_i|) / 2 */
    snprintf(buf, sizeof buf, "%s p=%d ws=%d lev=%d: |U_gpu - U_cpu| / sum |parts|", name, p, ws, lev);
    check(buf, fabs(ue - uc) / g_abs_pe, 1e-13);
    snprintf(buf, sizeof buf, "%s: M2L all levels then L2L == per level, bitwise (0 = yes)", name);
    check(buf, same ? 0.0 : 1.0, 0.0);
    free(Fe); free(Fe2); free(Fc);
}

/* mixed precision (P2P fixed point + FP32, M2L FP32) vs the FP64 path: the
 * error must be at the level of force_mixed.h (~3e-7), well below the FMM
 * truncation error at p = 8 */
static void compare_mixed(ParticleSystem *ps, int p, int ws, double L, int lev, double lim)
{
    int n = ps->n;
    Vec3 *Fm = malloc(sizeof(Vec3) * n), *Fd = malloc(sizeof(Vec3) * n);
    emu_run(ps, p, ws, 1, L, lev, 1e-4, 0.6, Fm, 1);
    emu_run(ps, p, ws, 1, L, lev, 1e-4, 0.6, Fd, 0);
    double e2 = 0, s2 = 0;
    for (int i = 0; i < n; i++) {
        double dx = Fm[i].x - Fd[i].x, dy = Fm[i].y - Fd[i].y, dz = Fm[i].z - Fd[i].z;
        e2 += dx * dx + dy * dy + dz * dz; s2 += Fd[i].x * Fd[i].x + Fd[i].y * Fd[i].y + Fd[i].z * Fd[i].z;
    }
    char buf[128];
    int nside = 1 << lev;
    snprintf(buf, sizeof buf, "mixed vs fp64, K=%d p=%d ws=%d lev=%d (P2P %s, M2L fp32): force rel RMS", g_K, p, ws, lev,
             nside >= 2 * (ws + 1) ? "fixed-point fp32" : "fixed point + image index, fp32");
    check(buf, sqrt(e2 / s2), lim);
    free(Fm); free(Fd);
}

/* md-sim-45: the A2 criterion of compare_fmm_gpu (error over the pair-force
 * scale, tests/pair_scale.h) on a strongly ordered state, a BCC lattice with
 * Gaussian displacements sigma = 0.04 a (the net force cancels: sum|F|^2 /
 * sum S ~ 0.01). The rel RMS over the net force is printed for information:
 * it is ~10x larger here than in a random state for the same arithmetic. */
static double gauss_(void) { double u1 = urand(), u2 = urand(); return sqrt(-2.0 * log(u1 + 1e-300)) * cos(2.0 * M_PI * u2); }
static void compare_mixed_lattice(int m, int lev, double lim)
{
    int n = 2 * m * m * m;
    double L = cbrt((double)n), a = L / m;
    ParticleSystem ps; particle_system_alloc(&ps, n);
    int k = 0;
    for (int x = 0; x < m; x++) for (int y = 0; y < m; y++) for (int z = 0; z < m; z++) for (int b = 0; b < 2; b++, k++) {
        ps.pos[k].x = (x + 0.5 * b) * a + 0.04 * a * gauss_();
        ps.pos[k].y = (y + 0.5 * b) * a + 0.04 * a * gauss_();
        ps.pos[k].z = (z + 0.5 * b) * a + 0.04 * a * gauss_();
        ps.charge[k] = 1; ps.mass[k] = 1; ps.species_id[k] = 0;
    }
    Vec3 *Fm = malloc(sizeof(Vec3) * n), *Fd = malloc(sizeof(Vec3) * n);
    emu_run(&ps, 8, 2, 1, L, lev, 1e-4, 0.05, Fm, 1);
    emu_run(&ps, 8, 2, 1, L, lev, 1e-4, 0.05, Fd, 0);
    double s2 = pair_force_scale2(&ps, L, 1e-4, 0.05, 4.0), e2 = 0, f2 = 0;
    for (int i = 0; i < n; i++) {
        double dx = Fm[i].x - Fd[i].x, dy = Fm[i].y - Fd[i].y, dz = Fm[i].z - Fd[i].z;
        e2 += dx * dx + dy * dy + dz * dz; f2 += Fd[i].x * Fd[i].x + Fd[i].y * Fd[i].y + Fd[i].z * Fd[i].z;
    }
    char buf[128];
    snprintf(buf, sizeof buf, "mixed vs fp64, BCC N=%d lev=%d%s: error / pair-force scale", n, lev,
             (1 << lev) >= 6 ? "" : " (small box, image)");
    check(buf, pair_rel_error(&ps, Fm, Fd, s2), lim);
    printf("     (info) rel RMS over the net force %.3e, sum|F|^2 / sum S = %.4f\n", sqrt(e2 / f2), f2 / s2);
    free(Fm); free(Fd); particle_system_free(&ps);
}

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
        ps->species_id[i] = sp;
    }
    fclose(f);
    return 0;
}

/* usage: tests/emulate_fmm_gpu                 (unit test, make test)
 *        tests/emulate_fmm_gpu state.in p ws    (mixed vs fp64 on a real state, auto leaf level) */
int main(int argc, char **argv)
{
    if (argc > 1) {
        ParticleSystem ps;
        if (load_state(argv[1], &ps)) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
        int p = argc > 2 ? atoi(argv[2]) : 8, ws = argc > 3 ? atoi(argv[3]) : 2;
        compare_mixed(&ps, p, ws, cbrt((double)ps.n), fmmg_auto_level(ps.n, 64), 1.0);
        return 0;
    }
    printf("CPU emulation of the GPU FMM data flow (fmm_gpu_core.h) vs CPU reference FMM\n");
    int n = 1500; double L = cbrt((double)n);
    ParticleSystem ps; particle_system_alloc(&ps, n);
    for (int i = 0; i < n; i++) {
        ps.pos[i].x = urand() * L; ps.pos[i].y = urand() * L; ps.pos[i].z = urand() * L;
        ps.charge[i] = (i % 4 == 0) ? 2.0 : 1.0; ps.mass[i] = 1; ps.species_id[i] = i % 4 == 0;
    }
    ps.pos[1].x = ps.pos[0].x + 0.003; ps.pos[1].y = ps.pos[0].y; ps.pos[1].z = ps.pos[0].z;   /* soft core */
    ps.pos[2].x = -0.4 * L; ps.pos[3].z = 2.3 * L;                                            /* unwrapped */
    compare("periodic", &ps, 8, 2, 1, L, 2);
    compare("periodic", &ps, 10, 1, 1, L, 2);
    compare("periodic", &ps, 6, 1, 1, L, 3);
    compare("periodic", &ps, 8, 2, 1, L, 1);
    compare("periodic", &ps, 8, 2, 1, L, 0);
    compare("free", &ps, 8, 2, 0, 0.0, 2);
    compare("free", &ps, 10, 1, 0, 0.0, 3);
    compare_mixed(&ps, 8, 1, L, 2, 2e-6);
    compare_mixed(&ps, 8, 2, L, 3, 2e-6);
    compare_mixed(&ps, 8, 2, L, 2, 2e-6);     /* small box (md-sim-39): nside 4 < 6 */
    compare_mixed(&ps, 8, 2, L, 1, 2e-6);
    compare_mixed(&ps, 8, 1, L, 1, 2e-6);
    compare_mixed(&ps, 8, 2, L, 0, 2e-6);
    compare_mixed_lattice(8, 3, 1e-6);       /* md-sim-45: the compare_fmm_gpu A2 criterion */
    compare_mixed_lattice(8, 1, 2e-6);
    {   /* split P2P (md-sim-39): every split count gives the CPU reference; split 1 = the md-sim-38 order */
        g_force_split = 1;  compare("periodic split=1", &ps, 8, 2, 1, L, 1);
        g_force_split = 7;  compare("periodic split=7", &ps, 8, 2, 1, L, 1);
        g_force_split = 125; compare("periodic split=125", &ps, 8, 2, 1, L, 1);
        g_force_split = 0;
        printf("  automatic split for n=%d: level 0 %d, level 1 %d, level 2 %d, level 3 %d (ws=2)\n", n,
               fmmg_p2p_split_count(n, 1, 2), fmmg_p2p_split_count(n, 8, 2), fmmg_p2p_split_count(n, 64, 2),
               fmmg_p2p_split_count(n, 512, 2));
    }
    particle_system_free(&ps);
    {   /* md-sim-85: box L x L x K L (K roots along z) against fmm_init_box, fp64 to rounding, mixed vs fp64 */
        const int Ks[3] = { 2, 3, 8 };
        for (int ik = 0; ik < 3; ik++) {
            g_K = Ks[ik];
            int nk = 500 * g_K; double Lk = cbrt(500.0);
            ParticleSystem pk; particle_system_alloc(&pk, nk);
            for (int i = 0; i < nk; i++) {
                pk.pos[i].x = urand() * Lk; pk.pos[i].y = urand() * Lk; pk.pos[i].z = urand() * Lk * g_K;
                pk.charge[i] = (i % 4 == 0) ? 2.0 : 1.0; pk.mass[i] = 1; pk.species_id[i] = i % 4 == 0;
            }
            pk.pos[1].x = pk.pos[0].x + 0.003; pk.pos[1].y = pk.pos[0].y; pk.pos[1].z = pk.pos[0].z;
            pk.pos[2].z = -0.4 * Lk * g_K; pk.pos[3].z = 2.3 * Lk * g_K;                    /* unwrapped along z */
            compare("box_aspect", &pk, 8, 2, 1, Lk, 1);
            compare("box_aspect", &pk, 8, 2, 1, Lk, 0);
            if (g_K == 3) { compare("box_aspect", &pk, 6, 1, 1, Lk, 2); compare("box_aspect", &pk, 8, 2, 1, Lk, 2); }
            compare_mixed(&pk, 8, 2, Lk, 1, 2e-6);                                          /* small box: image index */
            if (g_K == 3) compare_mixed(&pk, 8, 1, Lk, 2, 2e-6);                            /* fixed point (nside 4 >= 4) */
            particle_system_free(&pk);
        }
        g_K = 1;
    }
    if (fail) { printf("FAIL: emulated GPU FMM\n"); return 1; }
    printf("PASS: emulated GPU FMM data flow == CPU reference FMM (periodic + free, ws 1/2, levels 0-3, split P2P, box_aspect 2/3/8), deterministic; mixed precision within 2e-6 (also small boxes)\n");
    return 0;
}
