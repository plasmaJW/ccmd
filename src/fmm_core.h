#ifndef FMM_CORE_H
#define FMM_CORE_H
/* FMM expansion operators for the Laplace kernel 1/r (FMM milestone M1).
 *
 * Shared by the CPU reference and (from M3) the GPU code: every function is
 * MD_HD (host+device inline), allocation-free, and takes its scratch space
 * from the caller.
 *
 * Basis: complex solid harmonics with the normalisation that makes every
 * translation a plain convolution (no phase factors):
 *   R_n^m(x) = r^n     P_n^m(cos t) e^{i m phi} / (n+m)!     regular
 *   I_n^m(x) = (n-m)!  P_n^m(cos t) e^{i m phi} / r^{n+1}    irregular
 * P_n^m: associated Legendre WITH the Condon-Shortley phase, for signed m
 * (P_n^{-m} = (-1)^m (n-m)!/(n+m)! P_n^m), so that
 *   R_n^{-m} = (-1)^m conj(R_n^m),   I_n^{-m} = (-1)^m conj(I_n^m).
 * Identities used (all checked numerically in tests/test_fmm_expansions.c):
 *   1/|x-y|        = sum_{n,m} conj(R_n^m(y)) I_n^m(x)            |y| < |x|
 *   R_n^m(a+b)     = sum_{k<=n, l} R_k^l(a) R_{n-k}^{m-l}(b)       (finite)
 *   I_n^m(x-y)     = sum_{k, l} conj(R_k^l(y)) I_{n+k}^{m+l}(x)    |y| < |x|
 *   d/dz R_n^m = R_{n-1}^m,  (d/dx -/+ i d/dy) R_n^m = -/+ R_{n-1}^{m-/+1}
 *   d/dz I_n^m = -I_{n+1}^m, d/dx I_n^m = (I_{n+1}^{m+1} - I_{n+1}^{m-1})/2,
 *                            d/dy I_n^m = -i (I_{n+1}^{m+1} + I_{n+1}^{m-1})/2
 *   I_n^m(s x) = s^{-(n+1)} I_n^m(x)   (level-independent M2L up to a scale)
 * Both harmonics are computed from Cartesian recurrences (no trig, no sqrt
 * except |x| for I_0^0):
 *   R_m^m = -(x+iy)/(2m) R_{m-1}^{m-1},
 *   R_n^m = [(2n-1) z R_{n-1}^m - r^2 R_{n-2}^m] / (n^2 - m^2)
 *   I_m^m = -(2m-1)(x+iy)/r^2 I_{m-1}^{m-1},
 *   I_n^m = [(2n-1) z I_{n-1}^m - ((n-1)^2 - m^2) I_{n-2}^m] / r^2
 *
 * Expansions (potential phi(x) = sum_j q_j / |x - x_j|, pure Coulomb: the
 * soft core lives only in P2P, docs/FMM.txt):
 *   multipole about c:  M_n^m = sum_j q_j conj(R_n^m(x_j - c)),
 *                       phi(x) = sum M_n^m I_n^m(x - c)          (M2P)
 *   local about c:      phi(x) = sum L_n^m R_n^m(x - c)          (L2P)
 *   P2M  M_n^m  += q conj(R_n^m(x_j - c))
 *   M2M  M'_n^m += sum_{k,l} M_k^l conj(R_{n-k}^{m-l}(c - c'))         (exact)
 *   M2L  L_k^l  += (-1)^{k+l} sum_{n,m} M_n^m I_{n+k}^{m-l}(c_L - c_M)
 *   L2L  L'_k^l += sum_{n>=k, m} L_n^m R_{n-k}^{m-l}(c' - c)           (exact)
 * Storage: all (p+1)^2 coefficients, index n*n+n+m (m = -n..n). Real fields
 * only need m >= 0 (half the work); the full form is kept in this reference so
 * that the faster versions (M3, M5) can be checked against it.
 * Cost: P2M/L2P O(p^2) per particle, M2M/L2L/M2L O(p^4) per call.
 */
#include <math.h>

#ifdef __CUDACC__
  #define FMM_HD __host__ __device__ __forceinline__
#else
  #define FMM_HD static inline
#endif

typedef struct { double re, im; } fmm_c;

#define FMM_NC(p)     (((p) + 1) * ((p) + 1))
#define FMM_IDX(n, m) ((n) * (n) + (n) + (m))

/* coefficient (n,m) of an array of order >= n, zero if |m| > n */
FMM_HD fmm_c fmm_get(const fmm_c *a, int n, int m)
{
    fmm_c z = { 0.0, 0.0 };
    if (n < 0 || m > n || m < -n) return z;
    return a[FMM_IDX(n, m)];
}

/* regular solid harmonics R_n^m(x,y,z), n = 0..p, into R[FMM_NC(p)] */
FMM_HD void fmm_regular(double x, double y, double z, int p, fmm_c *R)
{
    double r2 = x * x + y * y + z * z;
    R[0].re = 1.0; R[0].im = 0.0;
    for (int m = 0; m <= p; m++) {
        if (m > 0) {                     /* R_m^m = -(x+iy)/(2m) R_{m-1}^{m-1} */
            fmm_c a = R[FMM_IDX(m - 1, m - 1)];
            double s = -0.5 / m;
            R[FMM_IDX(m, m)].re = s * (x * a.re - y * a.im);
            R[FMM_IDX(m, m)].im = s * (x * a.im + y * a.re);
        }
        for (int n = m + 1; n <= p; n++) {
            fmm_c a = R[FMM_IDX(n - 1, m)];
            fmm_c b = { 0.0, 0.0 };
            if (n - 2 >= m) b = R[FMM_IDX(n - 2, m)];
            double d = 1.0 / ((double)n * n - (double)m * m);
            R[FMM_IDX(n, m)].re = ((2 * n - 1) * z * a.re - r2 * b.re) * d;
            R[FMM_IDX(n, m)].im = ((2 * n - 1) * z * a.im - r2 * b.im) * d;
        }
    }
    for (int n = 1; n <= p; n++)
        for (int m = 1; m <= n; m++) {
            fmm_c a = R[FMM_IDX(n, m)];
            double s = (m & 1) ? -1.0 : 1.0;
            R[FMM_IDX(n, -m)].re = s * a.re;
            R[FMM_IDX(n, -m)].im = -s * a.im;
        }
}

/* irregular solid harmonics I_n^m(x,y,z), n = 0..p, into I[FMM_NC(p)]; x != 0 */
FMM_HD void fmm_irregular(double x, double y, double z, int p, fmm_c *I)
{
    double r2 = x * x + y * y + z * z, ir2 = 1.0 / r2;
    I[0].re = sqrt(ir2); I[0].im = 0.0;
    for (int m = 0; m <= p; m++) {
        if (m > 0) {                     /* I_m^m = -(2m-1)(x+iy)/r^2 I_{m-1}^{m-1} */
            fmm_c a = I[FMM_IDX(m - 1, m - 1)];
            double s = -(2 * m - 1) * ir2;
            I[FMM_IDX(m, m)].re = s * (x * a.re - y * a.im);
            I[FMM_IDX(m, m)].im = s * (x * a.im + y * a.re);
        }
        for (int n = m + 1; n <= p; n++) {
            fmm_c a = I[FMM_IDX(n - 1, m)];
            fmm_c b = { 0.0, 0.0 };
            if (n - 2 >= m) b = I[FMM_IDX(n - 2, m)];
            double c = (double)(n - 1) * (n - 1) - (double)m * m;
            I[FMM_IDX(n, m)].re = ((2 * n - 1) * z * a.re - c * b.re) * ir2;
            I[FMM_IDX(n, m)].im = ((2 * n - 1) * z * a.im - c * b.im) * ir2;
        }
    }
    for (int n = 1; n <= p; n++)
        for (int m = 1; m <= n; m++) {
            fmm_c a = I[FMM_IDX(n, m)];
            double s = (m & 1) ? -1.0 : 1.0;
            I[FMM_IDX(n, -m)].re = s * a.re;
            I[FMM_IDX(n, -m)].im = -s * a.im;
        }
}

FMM_HD void fmm_zero(fmm_c *a, int p)
{
    for (int i = 0; i < FMM_NC(p); i++) { a[i].re = 0.0; a[i].im = 0.0; }
}

/* P2M: M += q conj(R(d)), d = x_j - c. work: FMM_NC(p) */
FMM_HD void fmm_p2m(double q, double dx, double dy, double dz, int p, fmm_c *M, fmm_c *work)
{
    fmm_regular(dx, dy, dz, p, work);
    for (int i = 0; i < FMM_NC(p); i++) { M[i].re += q * work[i].re; M[i].im -= q * work[i].im; }
}

/* M2M: Mout (about c') += M (about c) shifted; d = c - c'. work: FMM_NC(p) */
FMM_HD void fmm_m2m(const fmm_c *M, double dx, double dy, double dz, int p, fmm_c *Mout, fmm_c *work)
{
    fmm_regular(dx, dy, dz, p, work);
    for (int n = 0; n <= p; n++)
        for (int m = -n; m <= n; m++) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k <= n; k++)
                for (int l = -k; l <= k; l++) {
                    int j = n - k, ml = m - l;
                    if (ml > j || ml < -j) continue;
                    fmm_c a = M[FMM_IDX(k, l)], b = work[FMM_IDX(j, ml)];   /* a * conj(b) */
                    sr += a.re * b.re + a.im * b.im;
                    si += a.im * b.re - a.re * b.im;
                }
            Mout[FMM_IDX(n, m)].re += sr;
            Mout[FMM_IDX(n, m)].im += si;
        }
}

/* M2L with a precomputed kernel table T (order >= 2p):
 *   L_k^l += (-1)^{k+l} sum_{n,m} M_n^m T_{n+k}^{m-l}.
 * T = I(c_L - c_M) gives the ordinary M2L; T = the lattice tensor of
 * fmm_lattice.c gives the periodic far field (sum of M2L over the far images
 * of the box, which only has even degrees, so the sign convention for
 * I(-s) = (-1)^n I(s) does not matter there). */
FMM_HD void fmm_m2l_table(const fmm_c *M, const fmm_c *T, int p, fmm_c *L)
{
    for (int k = 0; k <= p; k++)
        for (int l = -k; l <= k; l++) {
            double sr = 0.0, si = 0.0;
            for (int n = 0; n <= p; n++)
                for (int m = -n; m <= n; m++) {
                    fmm_c a = M[FMM_IDX(n, m)], b = T[FMM_IDX(n + k, m - l)];  /* |m-l| <= n+k always */
                    sr += a.re * b.re - a.im * b.im;
                    si += a.re * b.im + a.im * b.re;
                }
            double s = ((k + l) & 1) ? -1.0 : 1.0;
            L[FMM_IDX(k, l)].re += s * sr;
            L[FMM_IDX(k, l)].im += s * si;
        }
}

/* M2L: L (about c_L) += M (about c_M); d = c_L - c_M. work: FMM_NC(2p) */
FMM_HD void fmm_m2l(const fmm_c *M, double dx, double dy, double dz, int p, fmm_c *L, fmm_c *work)
{
    fmm_irregular(dx, dy, dz, 2 * p, work);
    fmm_m2l_table(M, work, p, L);
}

/* L2L: Lout (about c') += L (about c) shifted; d = c' - c. work: FMM_NC(p) */
FMM_HD void fmm_l2l(const fmm_c *L, double dx, double dy, double dz, int p, fmm_c *Lout, fmm_c *work)
{
    fmm_regular(dx, dy, dz, p, work);
    for (int k = 0; k <= p; k++)
        for (int l = -k; l <= k; l++) {
            double sr = 0.0, si = 0.0;
            for (int n = k; n <= p; n++)
                for (int m = -n; m <= n; m++) {
                    int j = n - k, ml = m - l;
                    if (ml > j || ml < -j) continue;
                    fmm_c a = L[FMM_IDX(n, m)], b = work[FMM_IDX(j, ml)];
                    sr += a.re * b.re - a.im * b.im;
                    si += a.re * b.im + a.im * b.re;
                }
            Lout[FMM_IDX(k, l)].re += sr;
            Lout[FMM_IDX(k, l)].im += si;
        }
}

/* Re(sum_{n,m} A_n^m B_{n'}^{m'}) helper */
FMM_HD double fmm_re_mul(fmm_c a, fmm_c b) { return a.re * b.re - a.im * b.im; }
FMM_HD double fmm_im_mul(fmm_c a, fmm_c b) { return a.re * b.im + a.im * b.re; }

/* L2P: potential and gradient of the local expansion at y = x - c.
 * grad may be NULL. work: FMM_NC(p) */
FMM_HD void fmm_l2p(const fmm_c *L, double dx, double dy, double dz, int p,
                    double *phi, double *grad, fmm_c *work)
{
    fmm_regular(dx, dy, dz, p, work);
    double ph = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
    for (int n = 0; n <= p; n++)
        for (int m = -n; m <= n; m++) {
            fmm_c a = L[FMM_IDX(n, m)];
            ph += fmm_re_mul(a, work[FMM_IDX(n, m)]);
            if (n == 0 || !grad) continue;
            fmm_c rp = fmm_get(work, n - 1, m + 1), rm = fmm_get(work, n - 1, m - 1), r0 = fmm_get(work, n - 1, m);
            /* dR/dx = (R^{m+1} - R^{m-1})/2, dR/dy = -i (R^{m+1} + R^{m-1})/2 (order n-1) */
            gx += 0.5 * (fmm_re_mul(a, rp) - fmm_re_mul(a, rm));
            gy += 0.5 * (fmm_im_mul(a, rp) + fmm_im_mul(a, rm));   /* Re(a * (-i) s) = Im(a s) */
            gz += fmm_re_mul(a, r0);
        }
    *phi = ph;
    if (grad) { grad[0] = gx; grad[1] = gy; grad[2] = gz; }
}

/* M2P: potential and gradient of the multipole expansion at y = x - c.
 * grad may be NULL. work: FMM_NC(p+1) */
FMM_HD void fmm_m2p(const fmm_c *M, double dx, double dy, double dz, int p,
                    double *phi, double *grad, fmm_c *work)
{
    fmm_irregular(dx, dy, dz, p + 1, work);
    double ph = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
    for (int n = 0; n <= p; n++)
        for (int m = -n; m <= n; m++) {
            fmm_c a = M[FMM_IDX(n, m)];
            ph += fmm_re_mul(a, work[FMM_IDX(n, m)]);
            if (!grad) continue;
            fmm_c ip = work[FMM_IDX(n + 1, m + 1)], im = work[FMM_IDX(n + 1, m - 1)], i0 = work[FMM_IDX(n + 1, m)];
            gx += 0.5 * (fmm_re_mul(a, ip) - fmm_re_mul(a, im));
            gy += 0.5 * (fmm_im_mul(a, ip) + fmm_im_mul(a, im));
            gz -= fmm_re_mul(a, i0);
        }
    *phi = ph;
    if (grad) { grad[0] = gx; grad[1] = gy; grad[2] = gz; }
}

#endif /* FMM_CORE_H */
