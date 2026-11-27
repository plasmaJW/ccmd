/* FMM milestone M2: CPU reference FMM (src/fmm_cpu.c, src/fmm_lattice.c).
 *  1. lattice tensor: Ewald self constant xi(L=1) = -2.837297479; alpha
 *     independence; degrees 1-3 and odd degrees vanish; equals the plain
 *     (absolutely convergent) lattice sum for degrees >= 12
 *  2. Madelung energies of sc / bcc / fcc with background (same references as
 *     test_ewald), zero force on the perfect lattice
 *  3. free space vs direct sum (N = 1000)
 *  4. periodic vs Ewald (N = 500, two species with charges 1 and 2, one pair
 *     inside the soft core): forces and energy, ws = 1 and 2, leaf levels 0-2
 *     (level 0 = no tree: near block by P2P + lattice operator alone)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "fmm.h"
#include "ewald.h"
#include "force_core.h"

static int fail = 0;
static void check(const char *what, double val, double lim)
{
    int ok = val <= lim;
    printf("  %-64s %.3e  (limit %.0e) %s\n", what, val, lim, ok ? "ok" : "FAIL");
    if (!ok) fail = 1;
}
static unsigned long long rs = 0x2545F4914F6CDD1DULL;
static double urand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (rs >> 11) * (1.0 / 9007199254740992.0); }

static double norm_diff(const fmm_c *a, const fmm_c *b, int pp, int nlo, int only_odd_or_low)
{
    double e = 0;
    for (int n = nlo; n <= pp; n++) {
        if (only_odd_or_low && !(n <= 3 || (n & 1))) continue;
        for (int m = -n; m <= n; m++) {
            double w = pow(2.0, n + 1) / sqrt(tgamma(n - m + 1.0) * tgamma(n + m + 1.0));   /* units of one image at 2L */
            fmm_c x = a[FMM_IDX(n, m)], y = b ? b[FMM_IDX(n, m)] : (fmm_c){ 0, 0 };
            e = fmax(e, w * hypot(x.re - y.re, x.im - y.im));
        }
    }
    return e;
}

static void t1_lattice(void)
{
    int pp = 32;
    fmm_c *T1 = malloc(sizeof(fmm_c) * FMM_NC(pp)), *T2 = malloc(sizeof(fmm_c) * FMM_NC(pp)), *D = calloc(FMM_NC(pp), sizeof(fmm_c)),
          *W = malloc(sizeof(fmm_c) * FMM_NC(pp));
    double xi;
    printf("1. lattice tensor (L = 1, ws = 1, degrees <= %d)\n", pp);
    fmm_lattice_tensor(pp, 1, 1.0, 0.8, T1, &xi);
    check("|xi - (-2.837297479)|  (Ewald self constant, sc)", fabs(xi + 2.837297479), 1e-9);
    fmm_lattice_tensor(pp, 1, 1.0, 0.55, T2, NULL);
    check("alpha 0.8 vs 0.55: max normalized difference, all degrees", norm_diff(T1, T2, pp, 1, 0), 1e-11);
    check("degrees 1-3 and all odd degrees vanish (normalized)", norm_diff(T1, NULL, pp, 1, 1), 1e-12);
    int R = 30;
    for (int i = -R; i <= R; i++) for (int j = -R; j <= R; j++) for (int k = -R; k <= R; k++) {
        if (abs(i) <= 1 && abs(j) <= 1 && abs(k) <= 1) continue;
        fmm_irregular(i, j, k, pp, W);
        for (int t = 0; t < FMM_NC(pp); t++) { D[t].re += W[t].re; D[t].im += W[t].im; }
    }
    check("degrees 12-32 vs plain lattice sum (|n| <= 30), normalized", norm_diff(T1, D, pp, 12, 0), 1e-9);
    free(T1); free(T2); free(D); free(W);
}

static void lattice(ParticleSystem *ps, const double (*b)[3], int nb, int rep)
{
    particle_system_alloc(ps, nb * rep * rep * rep);
    int k = 0;
    for (int x = 0; x < rep; x++) for (int y = 0; y < rep; y++) for (int z = 0; z < rep; z++)
        for (int j = 0; j < nb; j++) {
            ps->pos[k].x = x + b[j][0] + 0.25; ps->pos[k].y = y + b[j][1] + 0.25; ps->pos[k].z = z + b[j][2] + 0.25;
            ps->vel[k].x = ps->vel[k].y = ps->vel[k].z = 0.0;
            ps->mass[k] = 1.0; ps->charge[k] = 1.0; ps->species_id[k] = 0; k++;
        }
}

static void t2_madelung(void)
{
    printf("2. Madelung energies with background (FMM periodic, p = 16, ws = 2)\n");
    const double sc[1][3] = {{0, 0, 0}};
    const double bcc[2][3] = {{0, 0, 0}, {.5, .5, .5}};
    const double fcc[4][3] = {{0, 0, 0}, {.5, .5, 0}, {.5, 0, .5}, {0, .5, .5}};
    const struct { const char *name; const double (*b)[3]; int nb; double ref; } lat[3] = {
        {"sc", sc, 1, -0.8800594}, {"bcc", bcc, 2, -0.8959293}, {"fcc", fcc, 4, -0.8958736}};
    for (int t = 0; t < 3; t++) {
        ParticleSystem ps;
        int rep = 4;
        lattice(&ps, lat[t].b, lat[t].nb, rep);
        double L = rep, aws = cbrt(3.0 / (4.0 * M_PI * (ps.n / (L * L * L))));
        FmmCtx f;
        fmm_init(&f, ps.n, 16, 2, 1, L, 1, 0);
        Vec3 *F = malloc(sizeof(Vec3) * ps.n);
        double pe;
        fmm_compute(&f, &ps, F, 1e-12, 1.0, &pe);
        char buf[96];
        snprintf(buf, sizeof(buf), "%s: |U/N a_ws - (%.7f)|  (U/N a_ws = %.7f)", lat[t].name, lat[t].ref, pe / ps.n * aws);
        check(buf, fabs(pe / ps.n * aws - lat[t].ref), 2e-7);
        double fm = 0; for (int i = 0; i < ps.n; i++) fm = fmax(fm, fabs(F[i].x) + fabs(F[i].y) + fabs(F[i].z));
        snprintf(buf, sizeof(buf), "%s: max |F| on the perfect lattice", lat[t].name);
        check(buf, fm, 1e-9);
        free(F); fmm_free(&f); particle_system_free(&ps);
    }
}

static double rel_rms(const Vec3 *a, const Vec3 *r, int n)
{
    double e = 0, s = 0;
    for (int i = 0; i < n; i++) {
        double dx = a[i].x - r[i].x, dy = a[i].y - r[i].y, dz = a[i].z - r[i].z;
        e += dx * dx + dy * dy + dz * dz; s += r[i].x * r[i].x + r[i].y * r[i].y + r[i].z * r[i].z;
    }
    return sqrt(e / s);
}

static void t3_free(void)
{
    printf("3. free space vs direct sum (N = 1000 like charges, gamma = 0.7)\n");
    int n = 1000; double L = 10, gamma = 0.7, rmin2 = 1e-4;
    ParticleSystem ps; particle_system_alloc(&ps, n);
    for (int i = 0; i < n; i++) { ps.pos[i].x = urand() * L; ps.pos[i].y = urand() * L; ps.pos[i].z = urand() * L; ps.charge[i] = 1; }
    Vec3 *Fr = malloc(sizeof(Vec3) * n), *F = malloc(sizeof(Vec3) * n);
    double er = 0;
    for (int i = 0; i < n; i++) {
        double fx = 0, fy = 0, fz = 0;
        for (int j = 0; j < n; j++) if (j != i) {
            double dx = ps.pos[i].x - ps.pos[j].x, dy = ps.pos[i].y - ps.pos[j].y, dz = ps.pos[i].z - ps.pos[j].z, r2 = dx * dx + dy * dy + dz * dz;
            double ff = md_softcore_factor(r2, rmin2, gamma); fx += ff * dx; fy += ff * dy; fz += ff * dz;
            er += 0.5 * md_softcore_potential(r2, rmin2, gamma, 0.0);
        }
        Fr[i].x = fx; Fr[i].y = fy; Fr[i].z = fz;
    }
    for (int ws = 1; ws <= 2; ws++) {
        FmmCtx f; double u;
        int p = ws == 1 ? 14 : 10;
        fmm_init(&f, n, p, ws, 0, 0.0, 2, 0);
        fmm_compute(&f, &ps, F, rmin2, gamma, &u);
        char buf[96];
        snprintf(buf, sizeof(buf), "ws=%d p=%d leaf level 2: force rel RMS", ws, p);
        check(buf, rel_rms(F, Fr, n), 1e-6);
        snprintf(buf, sizeof(buf), "ws=%d p=%d: |U - U_direct| / |U|", ws, p);
        check(buf, fabs(u - er) / fabs(er), 1e-8);
        fmm_free(&f);
    }
    free(Fr); free(F); particle_system_free(&ps);
}

static void t4_periodic(void)
{
    printf("4. periodic vs Ewald (tol 1e-14): N = 500, charges 1 and 2, one pair inside the soft core\n");
    int n = 500; double L = cbrt((double)n), gamma = 0.5, rmin2 = 1e-4;
    ParticleSystem ps; particle_system_alloc(&ps, n);
    for (int i = 0; i < n; i++) {
        ps.pos[i].x = urand() * L; ps.pos[i].y = urand() * L; ps.pos[i].z = urand() * L;
        ps.charge[i] = (i % 3 == 0) ? 2.0 : 1.0; ps.mass[i] = 1;
    }
    ps.pos[1].x = ps.pos[0].x + 0.004; ps.pos[1].y = ps.pos[0].y; ps.pos[1].z = ps.pos[0].z;   /* r < rmin = 0.01 */
    ps.pos[2].x = -0.3 * L; ps.pos[3].y = 1.7 * L;                                            /* unwrapped coordinates */
    Vec3 *Fr = malloc(sizeof(Vec3) * n), *F = malloc(sizeof(Vec3) * n);
    EwaldCtx e; double er;
    ewald_init(&e, n, L, 1e-14, 0, 0, 0, ps.charge);
    ewald_compute(&e, &ps, Fr, rmin2, gamma, &er);
    ewald_free(&e);
    const struct { int ws, p, lev; double lim; } cs[] = { {1, 16, 1, 1e-6}, {2, 12, 1, 1e-8}, {2, 16, 0, 1e-8}, {1, 16, 2, 1e-6}, {2, 20, 1, 1e-11} };
    for (int c = 0; c < 5; c++) {
        FmmCtx f; double u;
        fmm_init(&f, n, cs[c].p, cs[c].ws, 1, L, cs[c].lev, 0);
        fmm_compute(&f, &ps, F, rmin2, gamma, &u);
        char buf[96];
        snprintf(buf, sizeof(buf), "ws=%d p=%d leaf level %d: force rel RMS", cs[c].ws, cs[c].p, cs[c].lev);
        check(buf, rel_rms(F, Fr, n), cs[c].lim);
        snprintf(buf, sizeof(buf), "ws=%d p=%d leaf level %d: |U - U_Ewald| / N", cs[c].ws, cs[c].p, cs[c].lev);
        check(buf, fabs(u - er) / n, cs[c].lim);
        double f01 = hypot(F[0].x - Fr[0].x, F[0].y - Fr[0].y) / hypot(Fr[0].x, Fr[0].y);
        snprintf(buf, sizeof(buf), "  soft-core pair: relative force error on particle 0");
        check(buf, f01, cs[c].lim);
        fmm_free(&f);
    }
    free(Fr); free(F); particle_system_free(&ps);
}

int main(void)
{
    t1_lattice(); t2_madelung(); t3_free(); t4_periodic();
    if (fail) { printf("FAIL: CPU reference FMM\n"); return 1; }
    printf("PASS: CPU reference FMM (lattice tensor, Madelung, free space = direct, periodic = Ewald)\n");
    return 0;
}
