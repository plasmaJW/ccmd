/* Checks the tensorial Hermite machinery in include/hermite.h, which both the
 * md-sim moment output (hmoments.c) and tools/vel_dist rely on:
 *
 *  1. the Sonine recurrence used at run time equals the explicit coefficient
 *     formula, Ji & Held 2006 Eq. (13);
 *  2. with an exact Gauss-Hermite quadrature over f_M = pi^{-3/2} exp(-s^2):
 *       <P^{lk}_c P^{l'k'}_c'> = 0 for (l,k) != (l',k')       (orthogonality)
 *       < (M.P^{lk}/sigma_k^l) P^{lk}_c > = M_c                 (normalization)
 *     for random symmetric traceless M -- i.e. a Grad expansion built with
 *     hm_sigma reproduces exactly the moments it was built from, which is
 *     what vel_dist assumes;
 *  3. hm_compute on a small hand-made ensemble equals a direct evaluation of
 *     the Fortran formulas (Analysis.cuf P11, P20, P31).
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "hermite.h"
#include "hmoments.h"
#include "particle.h"

#define NQ 24

/* Gauss-Hermite nodes/weights for weight exp(-x^2) (Numerical Recipes gauher) */
static void gauher(double *x, double *w, int n)
{
    const double pim4 = 0.7511255444649425;
    double z = 0, z1, p1, p2, p3, pp;
    int m = (n + 1) / 2;
    for (int i = 0; i < m; i++) {
        if (i == 0)      z = sqrt(2.0 * n + 1) - 1.85575 * pow(2.0 * n + 1, -0.16667);
        else if (i == 1) z -= 1.14 * pow((double)n, 0.426) / z;
        else if (i == 2) z = 1.86 * z - 0.86 * x[0];
        else if (i == 3) z = 1.91 * z - 0.91 * x[1];
        else             z = 2.0 * z - x[i - 2];
        for (int its = 0; its < 100; its++) {
            p1 = pim4; p2 = 0.0;
            for (int j = 0; j < n; j++) {
                p3 = p2; p2 = p1;
                p1 = z * sqrt(2.0 / (j + 1)) * p2 - sqrt((double)j / (j + 1)) * p3;
            }
            pp = sqrt(2.0 * n) * p2;
            z1 = z;
            z = z1 - p1 / pp;
            if (fabs(z - z1) <= 1e-15) break;
        }
        x[i] = z; x[n - 1 - i] = -z;
        w[i] = 2.0 / (pp * pp); w[n - 1 - i] = w[i];
    }
}

static double xq[NQ], wq[NQ];

/* random symmetric traceless tensor of rank l (stored components) */
static void random_traceless(int l, double *M)
{
    for (int c = 0; c < hm_ncomp(l); c++) M[c] = 2.0 * rand() / RAND_MAX - 1.0;
    double tr[3];
    if (l == 2) {
        double m = (M[0] + M[1] + M[2]) / 3.0;
        for (int c = 0; c < 3; c++) M[c] -= m;
    } else if (l == 3 && hm_traces(3, M, tr) == 3) {
        for (int c = 0; c < 10; c++) {
            int i = hm_idx3[c][0], j = hm_idx3[c][1], k = hm_idx3[c][2];
            M[c] -= (((i == j) ? tr[k] : 0) + ((i == k) ? tr[j] : 0) + ((j == k) ? tr[i] : 0)) / 5.0;
        }
    }
}

int main(void)
{
    int fail = 0;

    /* 1. recurrence vs explicit coefficients */
    double worst = 0.0;
    for (int l = 0; l <= 3; l++)
        for (double x = 0.0; x < 12.0; x += 0.37) {
            double L[HM_KMAX + 1];
            hm_sonine_all(l, 6, x, L);
            for (int k = 0; k <= 6; k++) {
                double e = 0.0;
                for (int m = 0; m <= k; m++) e += hm_sonine_coef(l, k, m) * pow(x, m);
                double d = fabs(e - L[k]) / (1.0 + fabs(e));
                if (d > worst) worst = d;
            }
        }
    printf("Sonine recurrence vs Eq.(13) coefficients: max rel diff %.2e\n", worst);
    if (worst > 1e-12) fail = 1;

    /* 2. orthogonality and normalization by exact quadrature */
    gauher(xq, wq, NQ);
#define KM 3
    double worst_orth = 0.0, worst_norm = 0.0;
    srand(12345);
    for (int l = 0; l <= 3; l++)
        for (int k = 0; k <= KM; k++) {
            double M[HM_MAXC];
            random_traceless(l, M);
            double sig = hm_sigma(l, k);
            /* accumulate <(M.P^{lk}/sig) P^{l'k'}_c'> for all l',k',c' */
            static double acc[4][KM + 1][HM_MAXC];
            for (int a = 0; a < 4; a++) for (int b = 0; b <= KM; b++) for (int c = 0; c < HM_MAXC; c++) acc[a][b][c] = 0;
            for (int i = 0; i < NQ; i++) for (int j = 0; j < NQ; j++) for (int q = 0; q < NQ; q++) {
                double s[3] = {xq[i], xq[j], xq[q]};
                double s2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
                double w = wq[i] * wq[j] * wq[q] * pow(M_PI, -1.5);
                double L[HM_KMAX + 1], P[HM_MAXC];
                hm_sonine_all(l, k, s2, L);
                hm_tensor(l, s, s2, P);
                double dot = 0.0;
                for (int c = 0; c < hm_ncomp(l); c++) dot += hm_mult(l, c) * M[c] * P[c];
                double g = dot * L[k] / sig;
                for (int l2 = 0; l2 <= 3; l2++) {
                    double L2[HM_KMAX + 1], P2[HM_MAXC];
                    hm_sonine_all(l2, KM, s2, L2);
                    hm_tensor(l2, s, s2, P2);
                    for (int k2 = 0; k2 <= KM; k2++)
                        for (int c = 0; c < hm_ncomp(l2); c++) acc[l2][k2][c] += w * g * P2[c] * L2[k2];
                }
            }
            for (int l2 = 0; l2 <= 3; l2++) for (int k2 = 0; k2 <= KM; k2++)
                for (int c = 0; c < hm_ncomp(l2); c++) {
                    if (l2 == l && k2 == k) {
                        double d = fabs(acc[l2][k2][c] - M[c]);
                        if (d > worst_norm) worst_norm = d;
                    } else {
                        double d = fabs(acc[l2][k2][c]);
                        if (d > worst_orth) worst_orth = d;
                    }
                }
        }
    printf("Grad expansion reproduces its moments (l<=3, k<=%d): max |error| %.2e\n", KM, worst_norm);
    printf("Orthogonality between different (l,k): max |overlap| %.2e\n", worst_orth);
    if (worst_norm > 1e-10 || worst_orth > 1e-10) fail = 1;

    /* 3. hm_compute vs the Fortran formulas, on a small ensemble */
    ParticleSystem ps;
    int n = 7;
    particle_system_alloc(&ps, n);
    srand(7);
    for (int i = 0; i < n; i++) {
        ps.vel[i].x = 2.0 * rand() / RAND_MAX - 1.0 + 0.3;
        ps.vel[i].y = 2.0 * rand() / RAND_MAX - 1.0;
        ps.vel[i].z = 2.0 * rand() / RAND_MAX - 1.0;
        ps.mass[i] = 1.0;
        ps.species_id[i] = 0;
    }
    double vT, V[3], m11[3], m20[6], m31[10];
    hm_compute(&ps, 0, 1, 1, 1, m11, &vT, V);   /* total frame, like Fortran */
    hm_compute(&ps, 0, 1, 2, 0, m20, NULL, NULL);
    hm_compute(&ps, 0, 1, 3, 1, m31, NULL, NULL);
    double f11[3] = {0}, f20[6] = {0}, f31[10] = {0};
    for (int i = 0; i < n; i++) {
        double v[3] = {ps.vel[i].x, ps.vel[i].y, ps.vel[i].z};
        double s[3] = {v[0] / vT, v[1] / vT, v[2] / vT};
        double ssq = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
        for (int a = 0; a < 3; a++) f11[a] += s[a] * (2.5 - ssq) / n;                 /* P11 */
        for (int c = 0; c < 6; c++) {                                                  /* P20 */
            int a = hm_idx2[c][0], b = hm_idx2[c][1];
            f20[c] += (s[a] * s[b] - (a == b ? ssq / 3.0 : 0.0)) / n;
        }
        /* P31 as written in Analysis.cuf: diagonal, (i,i,j), (i,j,j), (1,2,3) */
        double P30[3][3][3];
        for (int a = 0; a < 3; a++) P30[a][a][a] = s[a] * (s[a] * s[a] - 0.6 * ssq);
        for (int a = 0; a < 2; a++) for (int b = a + 1; b < 3; b++) {
            P30[a][a][b] = P30[a][b][a] = P30[b][a][a] = s[b] * (s[a] * s[a] - ssq / 5.0);
            P30[a][b][b] = P30[b][a][b] = P30[b][b][a] = s[a] * (s[b] * s[b] - ssq / 5.0);
        }
        P30[0][1][2] = s[0] * s[1] * s[2];
        for (int c = 0; c < 10; c++)
            f31[c] += P30[hm_idx3[c][0]][hm_idx3[c][1]][hm_idx3[c][2]] * (4.5 - ssq) / n;
    }
    double d = 0.0;
    for (int a = 0; a < 3; a++) d = fmax(d, fabs(f11[a] - m11[a]));
    for (int c = 0; c < 6; c++) d = fmax(d, fabs(f20[c] - m20[c]));
    for (int c = 0; c < 10; c++) d = fmax(d, fabs(f31[c] - m31[c]));
    printf("hm_compute vs Fortran P11/P20/P31 formulas: max |diff| %.2e\n", d);
    if (d > 1e-13) fail = 1;
    particle_system_free(&ps);

    if (fail) {
        printf("FAIL: tensorial Hermite polynomials / moments\n");
        return 1;
    }
    printf("PASS: tensorial Hermite polynomials, Grad normalization and moment output\n");
    return 0;
}
