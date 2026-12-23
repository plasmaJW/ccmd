/* Periodic far-field operator for the FMM (milestone M2), docs/FMM.txt.
 *
 * Ewald Green function (tinfoil, uniform background, k = 0 removed):
 *   psi(r) = sum_n erfc(a|r+nL|)/|r+nL| + (4 pi/V) sum_{k!=0} e^{ik.r} e^{-k^2/4a^2}/k^2 - pi/(V a^2)
 * Split psi(r) = sum_{|n|_inf <= ws} 1/|r + nL| + psi_far(r). Near r = 0,
 *   psi_far(r) = c0 + (2 pi / 3V) r^2 + h(r),
 * because lap psi_far = 4 pi / V there (the background), the traceless
 * quadratic part vanishes by cubic symmetry and odd parts by inversion
 * symmetry; h is harmonic with degrees >= 4. The FMM applies h as one M2L
 * with the table T_n^m = sum_{far n} I_n^m(nL) (fmm_m2l_table), the r^2
 * term analytically (fmm_cpu.c), and c0 as T_0^0.
 *
 * Lattice sums of I_n^m (n >= 1) by Ewald splitting + Hobson's theorem: for a
 * harmonic homogeneous polynomial R_n^m and radial f,
 *   R_n^m(d) f(|r|) = R_n^m(r) ((1/r) d/dr)^n f(r),
 * and with f = 1/r:  I_n^m(x) = C_n^m R_n^m(d)(1/r),
 *   C_n^m = (-1)^n (n-m)! (n+m)! / (2n-1)!!.
 * Hence, with G_n = ((1/r)d/dr)^n [erfc(a r)/r] = (-1)^n B_n and
 * E_n = ((1/r)d/dr)^n [erf(a r)/r] = (-1)^n A_n,
 *   T_n^m = C_n^m [ sum_{far} R(s) G_n(|s|) - sum_{near, s!=0} R(s) E_n(|s|)
 *                   + (4 pi / V) i^n sum_{k!=0} R(k) e^{-k^2/4a^2}/k^2 ]
 * (the self term erf(ar)/r contributes nothing for n >= 1 because R(0) = 0).
 *   B_n = [(2n-1) B_{n-1} + (2a^2)^n e^{-a^2 r^2}/(a sqrt(pi))] / r^2   (no cancellation)
 *   A_n = (2a/sqrt(pi)) (2a^2)^n int_0^1 t^{2n} e^{-a^2 r^2 t^2} dt         (no cancellation)
 * Both are evaluated without subtracting nearly equal numbers, so the far
 * remainder T keeps full relative accuracy at high degree (the near images,
 * 2^n times larger, never enter as a difference).
 * c0 = sum_far erfc(a s)/s - sum_near erf(a s)/s + (4pi/V) sum_k e^{..}/k^2 - 2a/sqrt(pi) - pi/(V a^2).
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "fmm.h"

/* int_0^1 t^{2n} e^{-b t^2} dt = sum_k (-b)^k / (k! (2n + 2k + 1)), b <= ~10 */
static double tint(int n, double b)
{
    double s = 0.0, term = 1.0;
    for (int k = 0; k < 200; k++) {
        double c = term / (2 * n + 2 * k + 1);
        s += c;
        if (fabs(c) < 1e-18 * fabs(s) && k > 2 * b) break;
        term *= -b / (k + 1);
    }
    return s;
}

int fmm_lattice_tensor(int pp, int ws, double L, double alpha, fmm_c *T, double *xi_out)
{
    if (alpha <= 0.0) alpha = 0.8 / L;
    double V = L * L * L, a2 = alpha * alpha, sqpi = sqrt(M_PI);
    int nc = FMM_NC(pp);
    double *acc_re = calloc(nc, sizeof(double)), *acc_im = calloc(nc, sizeof(double));
    fmm_c *R = malloc(sizeof(fmm_c) * nc);
    double *B = malloc(sizeof(double) * (pp + 1));
    if (!acc_re || !acc_im || !R || !B) return -1;

    /* real space: images out to erfc(a r) e-negligible: a r <= 6.5 */
    int nr = (int)ceil(6.5 / (alpha * L)) + ws + 1;
    double c0 = 0.0, xi = 0.0;
    for (int i = -nr; i <= nr; i++)
        for (int j = -nr; j <= nr; j++)
            for (int k = -nr; k <= nr; k++) {
                if (!i && !j && !k) continue;
                int near = abs(i) <= ws && abs(j) <= ws && abs(k) <= ws;
                double sx = i * L, sy = j * L, sz = k * L, s2 = sx * sx + sy * sy + sz * sz, s = sqrt(s2);
                double g = exp(-a2 * s2);
                xi += erfc(alpha * s) / s;
                if (near) {
                    c0 -= erf(alpha * s) / s;
                    /* E_n = (-1)^n A_n */
                    for (int n = 0; n <= pp; n++)
                        B[n] = (2 * alpha / sqpi) * pow(2 * a2, n) * tint(n, a2 * s2) * ((n & 1) ? -1.0 : 1.0);
                } else {
                    if (alpha * s > 7.0) continue;
                    c0 += erfc(alpha * s) / s;
                    double b = erfc(alpha * s) / s;
                    B[0] = b;
                    for (int n = 1; n <= pp; n++) {
                        b = ((2 * n - 1) * b + pow(2 * a2, n) * g / (alpha * sqpi)) / s2;
                        B[n] = b * ((n & 1) ? -1.0 : 1.0);           /* G_n */
                    }
                }
                fmm_regular(sx, sy, sz, pp, R);
                double sg = near ? -1.0 : 1.0;
                for (int n = 1; n <= pp; n++)
                    for (int m = -n; m <= n; m++) {
                        acc_re[FMM_IDX(n, m)] += sg * R[FMM_IDX(n, m)].re * B[n];
                        acc_im[FMM_IDX(n, m)] += sg * R[FMM_IDX(n, m)].im * B[n];
                    }
            }
    /* reciprocal space: k = 2 pi m / L; terms k^{n-2} e^{-k^2/4a^2}, negligible beyond k^2/4a^2 ~ 60 + n */
    double u = 2.0 * M_PI / L;
    int nk = (int)ceil(2.0 * alpha * sqrt(60.0 + pp) / u) + 1;
    double rec0 = 0.0;
    for (int i = -nk; i <= nk; i++)
        for (int j = -nk; j <= nk; j++)
            for (int k = -nk; k <= nk; k++) {
                if (!i && !j && !k) continue;
                double kx = u * i, ky = u * j, kz = u * k, k2 = kx * kx + ky * ky + kz * kz;
                double w = 4.0 * M_PI / V * exp(-k2 / (4.0 * a2)) / k2;
                if (w == 0.0) continue;
                rec0 += w;
                fmm_regular(kx, ky, kz, pp, R);
                for (int n = 1; n <= pp; n++) {
                    /* i^n */
                    int q = n & 3;
                    for (int m = -n; m <= n; m++) {
                        double re = R[FMM_IDX(n, m)].re * w, im = R[FMM_IDX(n, m)].im * w, tr, ti;
                        switch (q) { case 0: tr = re; ti = im; break; case 1: tr = -im; ti = re; break;
                                     case 2: tr = -re; ti = -im; break; default: tr = im; ti = -re; }
                        acc_re[FMM_IDX(n, m)] += tr;
                        acc_im[FMM_IDX(n, m)] += ti;
                    }
                }
            }
    double cself = -2.0 * alpha / sqpi - M_PI / (V * a2);
    c0 += rec0 + cself;
    xi += rec0 + cself;
    T[0].re = c0; T[0].im = 0.0;
    for (int n = 1; n <= pp; n++) {
        double df = 1.0;                                   /* (2n-1)!! */
        for (int t = 2 * n - 1; t > 1; t -= 2) df *= t;
        for (int m = -n; m <= n; m++) {
            double C = ((n & 1) ? -1.0 : 1.0) * tgamma(n - m + 1.0) * tgamma(n + m + 1.0) / df;
            T[FMM_IDX(n, m)].re = C * acc_re[FMM_IDX(n, m)];
            T[FMM_IDX(n, m)].im = C * acc_im[FMM_IDX(n, m)];
        }
    }
    if (xi_out) *xi_out = xi;
    free(acc_re); free(acc_im); free(R); free(B);
    return 0;
}

/* md-sim-84 (docs/BOX_ASPECT.txt): box L x L x K L made of K cubic roots of side L stacked
 * along z. T_delta is the far operator from root s to root t with delta = (t - s) mod K:
 *   T_delta = sum over displacements d = (i L, j L, kk L), kk = delta (mod K),
 *             max(|i|, |j|, |kk|) > ws, of I(d)   (d = target centre - source image centre),
 * Ewald-regularized exactly as above with V = K L^3, k = 2 pi (i / L, j / L, l / (K L)) and the
 * reciprocal terms carrying the phase e^{i k.d0}, d0 = (0, 0, delta L). Odd degrees and the
 * traceless quadratic part do not vanish here; the isotropic r^2 part stays analytic (fmm_cpu.c,
 * each particle measured from the centre of its own root). The self term -2 a/sqrt(pi) and the
 * excluded d = 0 belong to delta = 0 only. K = 1 is fmm_lattice_tensor (callers use that one). */
int fmm_lattice_tensor_box(int pp, int ws, double L, int K, int delta, double alpha, fmm_c *T, double *xi_out)
{
    if (K < 1 || delta < 0 || delta >= K) return -1;
    if (alpha <= 0.0) alpha = 0.8 / L;
    double Lz = L * K, V = L * L * Lz, a2 = alpha * alpha, sqpi = sqrt(M_PI);
    int nc = FMM_NC(pp);
    double *acc_re = calloc(nc, sizeof(double)), *acc_im = calloc(nc, sizeof(double));
    fmm_c *R = malloc(sizeof(fmm_c) * nc);
    double *B = malloc(sizeof(double) * (pp + 1));
    if (!acc_re || !acc_im || !R || !B) { free(acc_re); free(acc_im); free(R); free(B); return -1; }

    int nr = (int)ceil(6.5 / (alpha * L)) + ws + 1;
    double c0 = 0.0, xi = 0.0;
    for (int i = -nr; i <= nr; i++)
        for (int j = -nr; j <= nr; j++)
            for (int kk = -nr; kk <= nr; kk++) {
                if (((kk - delta) % K + K) % K != 0) continue;   /* not an image of this root pair */
                if (!i && !j && !kk) continue;                   /* delta = 0: the particle's own root */
                int near = abs(i) <= ws && abs(j) <= ws && abs(kk) <= ws;
                double sx = i * L, sy = j * L, sz = kk * L, s2 = sx * sx + sy * sy + sz * sz, s = sqrt(s2);
                double g = exp(-a2 * s2);
                xi += erfc(alpha * s) / s;
                if (near) {
                    c0 -= erf(alpha * s) / s;
                    for (int n = 0; n <= pp; n++)
                        B[n] = (2 * alpha / sqpi) * pow(2 * a2, n) * tint(n, a2 * s2) * ((n & 1) ? -1.0 : 1.0);
                } else {
                    if (alpha * s > 7.0) continue;
                    c0 += erfc(alpha * s) / s;
                    double b = erfc(alpha * s) / s;
                    B[0] = b;
                    for (int n = 1; n <= pp; n++) {
                        b = ((2 * n - 1) * b + pow(2 * a2, n) * g / (alpha * sqpi)) / s2;
                        B[n] = b * ((n & 1) ? -1.0 : 1.0);
                    }
                }
                fmm_regular(sx, sy, sz, pp, R);
                double sg = near ? -1.0 : 1.0;
                for (int n = 1; n <= pp; n++)
                    for (int m = -n; m <= n; m++) {
                        acc_re[FMM_IDX(n, m)] += sg * R[FMM_IDX(n, m)].re * B[n];
                        acc_im[FMM_IDX(n, m)] += sg * R[FMM_IDX(n, m)].im * B[n];
                    }
            }
    double u = 2.0 * M_PI / L, uz = 2.0 * M_PI / Lz;
    int nk = (int)ceil(2.0 * alpha * sqrt(60.0 + pp) / u) + 1;
    int nkz = (int)ceil(2.0 * alpha * sqrt(60.0 + pp) / uz) + 1;
    double rec0 = 0.0;
    for (int i = -nk; i <= nk; i++)
        for (int j = -nk; j <= nk; j++)
            for (int l = -nkz; l <= nkz; l++) {
                if (!i && !j && !l) continue;
                double kx = u * i, ky = u * j, kz = uz * l, k2 = kx * kx + ky * ky + kz * kz;
                double w = 4.0 * M_PI / V * exp(-k2 / (4.0 * a2)) / k2;
                if (w == 0.0) continue;
                /* phase e^{i k.d0}, k.d0 = 2 pi l delta / K (reduced mod K first: exact for large l) */
                int lm = (int)(((long)l * delta) % K);
                double th = 2.0 * M_PI * (double)lm / (double)K, cth = cos(th), sth = sin(th);
                rec0 += w * cth;
                fmm_regular(kx, ky, kz, pp, R);
                for (int n = 1; n <= pp; n++) {
                    int q = n & 3;
                    for (int m = -n; m <= n; m++) {
                        double r0 = R[FMM_IDX(n, m)].re * w, i0 = R[FMM_IDX(n, m)].im * w;
                        double re = r0 * cth - i0 * sth, im = r0 * sth + i0 * cth, tr, ti;   /* x e^{i th} */
                        switch (q) { case 0: tr = re; ti = im; break; case 1: tr = -im; ti = re; break;
                                     case 2: tr = -re; ti = -im; break; default: tr = im; ti = -re; }
                        acc_re[FMM_IDX(n, m)] += tr;
                        acc_im[FMM_IDX(n, m)] += ti;
                    }
                }
            }
    double cself = (delta == 0 ? -2.0 * alpha / sqpi : 0.0) - M_PI / (V * a2);
    c0 += rec0 + cself;
    xi += rec0 + cself;
    T[0].re = c0; T[0].im = 0.0;
    for (int n = 1; n <= pp; n++) {
        double df = 1.0;
        for (int t = 2 * n - 1; t > 1; t -= 2) df *= t;
        for (int m = -n; m <= n; m++) {
            double C = ((n & 1) ? -1.0 : 1.0) * tgamma(n - m + 1.0) * tgamma(n + m + 1.0) / df;
            T[FMM_IDX(n, m)].re = C * acc_re[FMM_IDX(n, m)];
            T[FMM_IDX(n, m)].im = C * acc_im[FMM_IDX(n, m)];
        }
    }
    if (xi_out) *xi_out = (delta == 0) ? xi : 0.0;
    free(acc_re); free(acc_im); free(R); free(B);
    return 0;
}
