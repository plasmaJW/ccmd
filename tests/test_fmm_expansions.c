/* V0: unit tests of the FMM expansion operators (src/fmm_core.h), FMM milestone M1.
 *
 *  1. solid harmonics from the Cartesian recurrences vs the trigonometric definition
 *  2. addition theorem 1/|x-y| = sum conj(R(y)) I(x)
 *  3. gradients of L2P / M2P vs central finite differences
 *  4. P2M -> M2P vs direct sum, error vs p against the bound Q/(R-a) (a/R)^{p+1}
 *  5. M2M is exact (P2M at c then M2M to c' == P2M at c')
 *  6. P2M -> M2L -> L2P vs direct sum, error vs p against Q/(R-a-b) ((a+b)/R)^{p+1}
 *  7. L2L is exact (re-expansion of the same degree-p polynomial)
 *  8. homogeneity: I_n^m(s x) = s^{-(n+1)} I_n^m(x)
 *  9. full chain P2M -> M2M -> M2L -> L2L -> L2P in the cell geometry of a uniform
 *     octree (ws=1: nearest M2L offset 2 cells, ws=2: 3 cells): relative RMS field
 *     error vs p, printed as a table (input for the ws / p choice in M2)
 * usage: tests/test_fmm_expansions [-v]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "../src/fmm_core.h"

#define PMAX 24
static int fails = 0, verbose = 0;
static void check(int ok, const char *what, double val, double tol)
{
    if (!ok) fails++;
    if (!ok || verbose) printf("  %-4s %-58s %.3e (tol %.1e)\n", ok ? "ok" : "FAIL", what, val, tol);
}

static unsigned long long rs = 88172645463325252ULL;
static double urand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (rs >> 11) * (1.0 / 9007199254740992.0); }
static void in_ball(double a, double *v)
{
    do { for (int k = 0; k < 3; k++) v[k] = (2 * urand() - 1) * a; } while (v[0]*v[0] + v[1]*v[1] + v[2]*v[2] > a * a);
}

/* associated Legendre with Condon-Shortley phase, m >= 0, by the standard recurrence */
static double plm(int n, int m, double x)
{
    double pmm = 1.0, s = sqrt((1 - x) * (1 + x)), f = 1.0;
    for (int i = 1; i <= m; i++) { pmm *= -f * s; f += 2.0; }
    if (n == m) return pmm;
    double p1 = x * (2 * m + 1) * pmm;
    if (n == m + 1) return p1;
    double p0 = pmm, pn = 0;
    for (int l = m + 2; l <= n; l++) { pn = (x * (2 * l - 1) * p1 - (l + m - 1) * p0) / (l - m); p0 = p1; p1 = pn; }
    return pn;
}
static double fact(int n) { double f = 1; for (int i = 2; i <= n; i++) f *= i; return f; }

typedef struct { double x[3], q; } P;
static void direct(const P *s, int ns, const double *x, double *phi, double *g)
{
    *phi = 0; g[0] = g[1] = g[2] = 0;
    for (int j = 0; j < ns; j++) {
        double d[3] = { x[0] - s[j].x[0], x[1] - s[j].x[1], x[2] - s[j].x[2] };
        double r2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2], ir = 1 / sqrt(r2), ir3 = ir * ir * ir;
        *phi += s[j].q * ir;
        for (int k = 0; k < 3; k++) g[k] -= s[j].q * d[k] * ir3;    /* grad of q/r */
    }
}

static fmm_c W[FMM_NC(2 * PMAX + 1)], W2[FMM_NC(2 * PMAX + 1)];

static void t1_harmonics(void)
{
    int p = 16; double e_r = 0, e_i = 0;
    for (int t = 0; t < 50; t++) {
        double v[3]; in_ball(2.0, v);
        double r = sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]), ct = v[2] / r, ph = atan2(v[1], v[0]);
        fmm_regular(v[0], v[1], v[2], p, W); fmm_irregular(v[0], v[1], v[2], p, W2);
        for (int n = 0; n <= p; n++)
            for (int m = -n; m <= n; m++) {
                double Pnm = m >= 0 ? plm(n, m, ct) : ((-m) & 1 ? -1 : 1) * fact(n + m) / fact(n - m) * plm(n, -m, ct);
                double Rr = pow(r, n) * Pnm / fact(n + m), Ir = fact(n - m) * Pnm / pow(r, n + 1);
                fmm_c a = W[FMM_IDX(n, m)], b = W2[FMM_IDX(n, m)];
                double sR = fabs(Rr) + pow(r, n) / fact(n + abs(m)) * 1e-300, er = hypot(a.re - Rr * cos(m * ph), a.im - Rr * sin(m * ph));
                double ei = hypot(b.re - Ir * cos(m * ph), b.im - Ir * sin(m * ph));
                /* scale: the size of all coefficients of that order */
                double scR = 0, scI = 0;
                for (int mm = -n; mm <= n; mm++) { scR = fmax(scR, hypot(W[FMM_IDX(n, mm)].re, W[FMM_IDX(n, mm)].im)); scI = fmax(scI, hypot(W2[FMM_IDX(n, mm)].re, W2[FMM_IDX(n, mm)].im)); }
                (void)sR;
                e_r = fmax(e_r, er / scR); e_i = fmax(e_i, ei / scI);
            }
    }
    check(e_r < 1e-12, "1. R_n^m recurrence vs trig definition (p=16, max rel)", e_r, 1e-12);
    check(e_i < 1e-12, "1. I_n^m recurrence vs trig definition (p=16, max rel)", e_i, 1e-12);
}

static void t2_addition(void)
{
    double emax = 0;
    for (int t = 0; t < 50; t++) {
        double x[3], y[3]; in_ball(1.0, y);
        do in_ball(4.0, x); while (x[0]*x[0] + x[1]*x[1] + x[2]*x[2] < 9.0);   /* |y|/|x| <= 1/3 */
        int p = 36;
        fmm_regular(y[0], y[1], y[2], p, W); fmm_irregular(x[0], x[1], x[2], p, W2);
        double s = 0;
        for (int i = 0; i < FMM_NC(p); i++) s += W[i].re * W2[i].re + W[i].im * W2[i].im;   /* Re conj(R) I */
        double d = sqrt(pow(x[0] - y[0], 2) + pow(x[1] - y[1], 2) + pow(x[2] - y[2], 2));
        emax = fmax(emax, fabs(s * d - 1));
    }
    check(emax < 1e-14, "2. 1/|x-y| = sum conj(R(y)) I(x), p=36, |y|/|x|<=1/3", emax, 1e-14);
}

static void t3_gradients(void)
{
    int p = 10; fmm_c L[FMM_NC(10)], M[FMM_NC(10)];
    /* random but real-field-consistent coefficients: build them from charges */
    fmm_zero(M, p); fmm_zero(L, p);
    for (int j = 0; j < 20; j++) {
        double v[3]; in_ball(1.0, v);
        fmm_p2m(urand() - 0.5, v[0], v[1], v[2], p, M, W);
        double u[3] = { v[0] + 6, v[1] - 3, v[2] + 2 };
        fmm_c Mj[FMM_NC(10)]; fmm_zero(Mj, p);
        fmm_p2m(1.0, 0, 0, 0, p, Mj, W);
        fmm_m2l(Mj, -u[0], -u[1], -u[2], p, L, W);   /* local expansion about 0 of a charge at u */
    }
    double h = 1e-5, eL = 0, eM = 0;
    for (int t = 0; t < 20; t++) {
        double y[3], g[3], gp, gm, phi; in_ball(1.0, y);
        fmm_l2p(L, y[0], y[1], y[2], p, &phi, g, W);
        for (int k = 0; k < 3; k++) {
            double yp[3] = { y[0], y[1], y[2] }, ym[3] = { y[0], y[1], y[2] };
            yp[k] += h; ym[k] -= h;
            fmm_l2p(L, yp[0], yp[1], yp[2], p, &gp, NULL, W); fmm_l2p(L, ym[0], ym[1], ym[2], p, &gm, NULL, W);
            eL = fmax(eL, fabs((gp - gm) / (2 * h) - g[k]) / sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2]));
        }
        double x[3]; in_ball(3.0, x); x[0] += 4;
        fmm_m2p(M, x[0], x[1], x[2], p, &phi, g, W);
        for (int k = 0; k < 3; k++) {
            double xp[3] = { x[0], x[1], x[2] }, xm[3] = { x[0], x[1], x[2] };
            xp[k] += h; xm[k] -= h;
            fmm_m2p(M, xp[0], xp[1], xp[2], p, &gp, NULL, W); fmm_m2p(M, xm[0], xm[1], xm[2], p, &gm, NULL, W);
            eM = fmax(eM, fabs((gp - gm) / (2 * h) - g[k]) / sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2]));
        }
    }
    check(eL < 1e-7, "3. L2P gradient vs finite difference (rel)", eL, 1e-7);
    check(eM < 1e-7, "3. M2P gradient vs finite difference (rel)", eM, 1e-7);
}

/* cluster of n charges in a ball of radius a about c; mixed signs if mixed */
static void cluster(P *s, int n, const double *c, double a, int mixed, double *Qabs)
{
    *Qabs = 0;
    for (int j = 0; j < n; j++) {
        double v[3]; in_ball(a, v);
        for (int k = 0; k < 3; k++) s[j].x[k] = c[k] + v[k];
        s[j].q = mixed ? 2 * urand() - 1 : 0.5 + urand();
        *Qabs += fabs(s[j].q);
    }
}

static void t4_p2m(void)
{
    enum { NS = 60 }; P s[NS]; double c[3] = { 0.3, -0.2, 0.1 }, Q; int bad = 0; double worst = 0, e20 = 0;
    for (int mixed = 0; mixed < 2; mixed++) {
        cluster(s, NS, c, 1.0, mixed, &Q);
        double R = 3.0;
        for (int p = 0; p <= 20; p++) {
            fmm_c M[FMM_NC(20)]; fmm_zero(M, p);
            for (int j = 0; j < NS; j++) fmm_p2m(s[j].q, s[j].x[0] - c[0], s[j].x[1] - c[1], s[j].x[2] - c[2], p, M, W);
            double emax = 0;
            for (int t = 0; t < 40; t++) {
                double u[3], x[3], phi, g[3], phd, gd[3]; in_ball(1.0, u);
                double nu = sqrt(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]);
                for (int k = 0; k < 3; k++) x[k] = c[k] + R * u[k] / nu;     /* on the sphere |x-c| = R */
                fmm_m2p(M, x[0] - c[0], x[1] - c[1], x[2] - c[2], p, &phi, g, W);
                direct(s, NS, x, &phd, gd);
                emax = fmax(emax, fabs(phi - phd));
            }
            double bound = Q / (R - 1.0) * pow(1.0 / R, p + 1);
            if (emax > bound * (1 + 1e-10) + 1e-15 * Q) bad++;
            worst = fmax(worst, emax / bound);
            if (p == 20) e20 = fmax(e20, emax / Q);
        }
    }
    check(bad == 0, "4. P2M->M2P error <= Q/(R-a)(a/R)^{p+1}, p=0..20 (max err/bound)", worst, 1.0);
    check(e20 < 1e-11, "4. P2M->M2P at p=20, a/R=1/3 (max err / Q)", e20, 1e-11);
}

static void t5_m2m(void)
{
    enum { NS = 40 }; P s[NS]; double c[3] = { 0, 0, 0 }, c2[3] = { 0.4, -0.3, 0.25 }, Q; int p = 14;
    cluster(s, NS, c, 1.0, 1, &Q);
    fmm_c M[FMM_NC(14)], M2[FMM_NC(14)], Md[FMM_NC(14)];
    fmm_zero(M, p); fmm_zero(M2, p); fmm_zero(Md, p);
    for (int j = 0; j < NS; j++) {
        fmm_p2m(s[j].q, s[j].x[0] - c[0], s[j].x[1] - c[1], s[j].x[2] - c[2], p, M, W);
        fmm_p2m(s[j].q, s[j].x[0] - c2[0], s[j].x[1] - c2[1], s[j].x[2] - c2[2], p, Md, W);
    }
    fmm_m2m(M, c[0] - c2[0], c[1] - c2[1], c[2] - c2[2], p, M2, W);
    double e = 0;
    for (int n = 0; n <= p; n++) {
        double sc = 0; for (int m = -n; m <= n; m++) sc = fmax(sc, hypot(Md[FMM_IDX(n, m)].re, Md[FMM_IDX(n, m)].im));
        for (int m = -n; m <= n; m++) e = fmax(e, hypot(M2[FMM_IDX(n, m)].re - Md[FMM_IDX(n, m)].re, M2[FMM_IDX(n, m)].im - Md[FMM_IDX(n, m)].im) / sc);
    }
    check(e < 1e-12, "5. M2M exact: M2M(P2M at c) == P2M at c' (p=14, max rel per order)", e, 1e-12);
}

static void build_local(const P *s, int ns, const double *cM, const double *cL, int p, fmm_c *L)
{
    fmm_c M[FMM_NC(PMAX)]; fmm_zero(M, p); fmm_zero(L, p);
    for (int j = 0; j < ns; j++) fmm_p2m(s[j].q, s[j].x[0] - cM[0], s[j].x[1] - cM[1], s[j].x[2] - cM[2], p, M, W);
    fmm_m2l(M, cL[0] - cM[0], cL[1] - cM[1], cL[2] - cM[2], p, L, W);
}

static void t6_m2l(void)
{
    enum { NS = 50 }; P s[NS]; double cM[3] = { 0, 0, 0 }, cL[3] = { 3.2, 2.1, -1.4 }, Q;
    double R = sqrt(cL[0]*cL[0] + cL[1]*cL[1] + cL[2]*cL[2]), a = 1.0, b = 0.8; int bad = 0; double worst = 0, eg = 0;
    for (int mixed = 0; mixed < 2; mixed++) {
        cluster(s, NS, cM, a, mixed, &Q);
        for (int p = 0; p <= 22; p++) {
            fmm_c L[FMM_NC(PMAX)]; build_local(s, NS, cM, cL, p, L);
            double emax = 0, e2 = 0, n2 = 0;
            for (int t = 0; t < 40; t++) {
                double y[3], x[3], phi, g[3], phd, gd[3]; in_ball(b, y);
                for (int k = 0; k < 3; k++) x[k] = cL[k] + y[k];
                fmm_l2p(L, y[0], y[1], y[2], p, &phi, g, W);
                direct(s, NS, x, &phd, gd);
                emax = fmax(emax, fabs(phi - phd));
                for (int k = 0; k < 3; k++) { e2 += (g[k] - gd[k]) * (g[k] - gd[k]); n2 += gd[k] * gd[k]; }
            }
            double bound = Q / (R - a - b) * pow((a + b) / R, p + 1);
            if (emax > bound * (1 + 1e-10) + 1e-15 * Q) bad++;
            worst = fmax(worst, emax / bound);
            if (p == 22) eg = fmax(eg, sqrt(e2 / n2));
        }
    }
    check(bad == 0, "6. P2M->M2L->L2P error <= Q/(R-a-b)((a+b)/R)^{p+1} (max err/bound)", worst, 1.0);
    check(eg < 1e-10, "6. same, field rel RMS at p=22, (a+b)/R=0.44", eg, 1e-10);
}

static void t7_l2l(void)
{
    enum { NS = 30 }; P s[NS]; double cM[3] = { 0, 0, 0 }, cL[3] = { 5, -1, 2 }, cL2[3] = { 5.3, -0.75, 1.8 }, Q; int p = 12;
    cluster(s, NS, cM, 1.0, 1, &Q);
    fmm_c L[FMM_NC(PMAX)], L2[FMM_NC(PMAX)];
    build_local(s, NS, cM, cL, p, L);
    fmm_zero(L2, p);
    fmm_l2l(L, cL2[0] - cL[0], cL2[1] - cL[1], cL2[2] - cL[2], p, L2, W);
    double e = 0;
    for (int t = 0; t < 40; t++) {
        double y[3], p1, p2, g1[3], g2[3]; in_ball(0.6, y);
        double x[3] = { cL2[0] + y[0], cL2[1] + y[1], cL2[2] + y[2] };
        fmm_l2p(L, x[0] - cL[0], x[1] - cL[1], x[2] - cL[2], p, &p1, g1, W);
        fmm_l2p(L2, y[0], y[1], y[2], p, &p2, g2, W);
        e = fmax(e, fabs(p1 - p2) / fabs(p1));
        for (int k = 0; k < 3; k++) e = fmax(e, fabs(g1[k] - g2[k]) / sqrt(g1[0]*g1[0] + g1[1]*g1[1] + g1[2]*g1[2]));
    }
    check(e < 1e-12, "7. L2L exact: same polynomial about c and c' (p=12, phi & grad rel)", e, 1e-12);
}

static void t8_scaling(void)
{
    int p = 20; double x[3] = { 1.3, -0.7, 2.2 }, s = 2.0, e = 0;
    fmm_irregular(x[0], x[1], x[2], p, W); fmm_irregular(s * x[0], s * x[1], s * x[2], p, W2);
    for (int n = 0; n <= p; n++)
        for (int m = -n; m <= n; m++) {
            double f = pow(s, n + 1);
            fmm_c a = W[FMM_IDX(n, m)], b = W2[FMM_IDX(n, m)];
            e = fmax(e, hypot(b.re * f - a.re, b.im * f - a.im) / hypot(a.re, a.im) * (hypot(a.re, a.im) > 1e-300));
        }
    check(e < 1e-13, "8. I_n^m(2x) = 2^{-(n+1)} I_n^m(x) (p=20, max rel)", e, 1e-13);
}

/* 9. cell geometry: unit cells, 8 children of side 1/2, K particles per child,
 * like charges (plasma). source cell at integer offset d, target cell at 0. */
static double chain_error(const int *d, int p, int K, int reps)
{
    static P src[8 * 64], tgt[8 * 64];
    double e2 = 0, n2 = 0;
    for (int r = 0; r < reps; r++) {
        int ns = 0, nt = 0;
        fmm_c Mc[8][FMM_NC(PMAX)], Ms[FMM_NC(PMAX)], Lt[FMM_NC(PMAX)], Lc[FMM_NC(PMAX)];
        fmm_zero(Ms, p); fmm_zero(Lt, p);
        for (int ch = 0; ch < 8; ch++) {
            double cc[3] = { (ch & 1 ? 0.25 : -0.25), (ch & 2 ? 0.25 : -0.25), (ch & 4 ? 0.25 : -0.25) };
            fmm_zero(Mc[ch], p);
            for (int j = 0; j < K; j++, ns++) {
                for (int k = 0; k < 3; k++) src[ns].x[k] = d[k] + cc[k] + (urand() - 0.5) * 0.5;
                src[ns].q = 1.0;
                fmm_p2m(1.0, src[ns].x[0] - d[0] - cc[0], src[ns].x[1] - d[1] - cc[1], src[ns].x[2] - d[2] - cc[2], p, Mc[ch], W);
            }
            fmm_m2m(Mc[ch], cc[0], cc[1], cc[2], p, Ms, W);          /* child centre - cell centre */
        }
        fmm_m2l(Ms, -d[0], -d[1], -d[2], p, Lt, W);                  /* c_L - c_M = 0 - d */
        for (int ch = 0; ch < 8; ch++) {
            double cc[3] = { (ch & 1 ? 0.25 : -0.25), (ch & 2 ? 0.25 : -0.25), (ch & 4 ? 0.25 : -0.25) };
            fmm_zero(Lc, p);
            fmm_l2l(Lt, cc[0], cc[1], cc[2], p, Lc, W);
            for (int j = 0; j < K; j++, nt++) {
                double y[3], phi, g[3], phd, gd[3];
                for (int k = 0; k < 3; k++) { y[k] = (urand() - 0.5) * 0.5; tgt[nt].x[k] = cc[k] + y[k]; }
                fmm_l2p(Lc, y[0], y[1], y[2], p, &phi, g, W);
                direct(src, 8 * K, tgt[nt].x, &phd, gd);
                for (int k = 0; k < 3; k++) { e2 += (g[k] - gd[k]) * (g[k] - gd[k]); n2 += gd[k] * gd[k]; }
            }
        }
    }
    return sqrt(e2 / n2);
}

static void t9_chain(void)
{
    const int offs[5][3] = { { 2, 0, 0 }, { 2, 1, 1 }, { 2, 2, 2 }, { 3, 0, 0 }, { 3, 3, 3 } };
    const char *lab[5] = { "(2,0,0) ws1 nearest", "(2,1,1)", "(2,2,2)", "(3,0,0) ws2 nearest", "(3,3,3)" };
    const int ps[] = { 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 }; int np = 10;
    double E[5][10];
    printf("  9. full chain P2M->M2M->M2L->L2L->L2P, unit cells, 64 like charges/cell,\n"
           "     relative RMS field error from ONE source cell at offset d (4 configurations)\n");
    printf("     %-22s", "offset d \\ p");
    for (int i = 0; i < np; i++) printf(" %8d", ps[i]);
    printf("   ratio sqrt3/|d|\n");
    for (int o = 0; o < 5; o++) {
        printf("     %-22s", lab[o]);
        for (int i = 0; i < np; i++) { E[o][i] = chain_error(offs[o], ps[i], 8, 4); printf(" %8.1e", E[o][i]); }
        double dd = sqrt((double)(offs[o][0]*offs[o][0] + offs[o][1]*offs[o][1] + offs[o][2]*offs[o][2]));
        printf("   %.3f\n", sqrt(3.0) / dd);
    }
    /* measured geometric rate for the ws=1 nearest offset, p = 4..16 */
    double rate1 = pow(E[0][7] / E[0][1], 1.0 / (ps[7] - ps[1])), rate2 = pow(E[3][7] / E[3][1], 1.0 / (ps[7] - ps[1]));
    printf("     measured error ratio per order (p 4..16): d=(2,0,0) %.3f, d=(3,0,0) %.3f\n", rate1, rate2);
    for (int o = 0; o < 5; o++) {
        double dd = sqrt((double)(offs[o][0]*offs[o][0] + offs[o][1]*offs[o][1] + offs[o][2]*offs[o][2])), rho = sqrt(3.0) / dd;
        int ok = 1;
        for (int i = 0; i < np; i++) if (E[o][i] > pow(rho, ps[i] + 1) && E[o][i] > 1e-13) ok = 0;
        char w[96]; snprintf(w, sizeof w, "9. chain error <= (sqrt3/|d|)^{p+1}, d=%s", lab[o]);
        check(ok, w, E[o][np - 1], pow(rho, ps[np - 1] + 1));
    }
    for (int i = 1; i < np; i++) if (E[0][i] > E[0][i - 1] && E[0][i] > 1e-13) { fails++; printf("  FAIL 9. error not decreasing with p at d=(2,0,0)\n"); break; }
}

/* operator cost on this CPU (informative, naive O(p^4) M2M/M2L/L2L) */
static void timing(void)
{
    static fmm_c A[FMM_NC(PMAX)], B[FMM_NC(PMAX)];
    printf("  cost per call on this CPU (1 core, us):  p   P2M    M2M    M2L    L2L    L2P\n");
    for (int p = 4; p <= 16; p += 4) {
        double t[5];
        for (int op = 0; op < 5; op++) {
            int reps = op == 0 || op == 4 ? 200000 / p : 20000 / (p * p / 4 + 1);
            fmm_zero(A, p); A[0].re = 1; fmm_zero(B, p);
            clock_t c0 = clock();
            double ph, g[3], acc = 0;
            for (int r = 0; r < reps; r++) {
                double e = 1e-3 * (r & 7);
                switch (op) {
                case 0: fmm_p2m(1.0, 0.1 + e, 0.2, 0.3, p, B, W); break;
                case 1: fmm_m2m(A, 0.25 + e, 0.25, 0.25, p, B, W); break;
                case 2: fmm_m2l(A, 2.0 + e, 0.0, 0.0, p, B, W); break;
                case 3: fmm_l2l(A, 0.25 + e, 0.25, 0.25, p, B, W); break;
                case 4: fmm_l2p(A, 0.1 + e, 0.2, 0.3, p, &ph, g, W); acc += ph; break;
                }
            }
            t[op] = (double)(clock() - c0) / CLOCKS_PER_SEC / reps * 1e6;
            if (acc == 12345.678) printf("%g", B[0].re);
        }
        printf("  %43d %6.2f %6.1f %6.1f %6.1f %6.2f\n", p, t[0], t[1], t[2], t[3], t[4]);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "-v")) verbose = 1;
    printf("FMM expansion operators (src/fmm_core.h), V0 unit tests\n");
    t1_harmonics(); t2_addition(); t3_gradients(); t4_p2m(); t5_m2m();
    t6_m2l(); t7_l2l(); t8_scaling(); t9_chain();
    if (verbose) timing();
    if (fails) { printf("FAIL: %d FMM expansion check(s) failed\n", fails); return 1; }
    printf("PASS: FMM expansion operators (V0)\n");
    return 0;
}
