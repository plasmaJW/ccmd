#ifndef HERMITE_H
#define HERMITE_H

/* Irreducible tensorial Hermite polynomials P^{lk}(s) = P^l(s) L_k^{(l+1/2)}(s^2)
 * and their normalization, following
 *   J.-Y. Ji and E. D. Held, Phys. Plasmas 13, 102103 (2006), Eqs. (8)-(17)
 *   J.-Y. Ji and E. D. Held, Phys. Plasmas 15, 102101 (2008), Eqs. (1)-(3)
 *
 * Conventions used everywhere in md-sim and tools/vel_dist:
 *
 *   s       = w / v_T,  v_T = sqrt(2T/m),  w = v (total frame) or v - V (random frame)
 *   M^{lk}  = < P^l(s) L_k^{(l+1/2)}(s^2) >          ("M-hat" of Ji & Held 2006)
 *   f(s)    = f_M(s) [ 1 + sum_{lk} (1/sigma_k^l) M^{lk} . P^l(s) L_k^{(l+1/2)}(s^2) ]
 *   sigma_k^l = sigma_l lambda_k^l,  sigma_l = l!/(2l+1)!!,
 *               lambda_k^l = (l+k+1/2)! / (k! (1/2)!)
 *
 * The 2008 paper's moment is M^{lk} / sqrt(sigma_k^l) (and uses the random
 * velocity); multiply by hm_sigma(l,k)^(-1/2) to convert.
 *
 * This is the same quantity the Fortran code writes to M02.csv ... M32.csv
 * (Analysis.cuf, P02..P32), except that the Fortran P13 has a typo in its
 * constant term (6.5675 instead of 6.5625).
 *
 * Tensors are stored by their distinct components, in the order the Fortran
 * code writes them:
 *   l=0:  (scalar)
 *   l=1:  x y z
 *   l=2:  xx yy zz xy xz yz
 *   l=3:  xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz
 * A full contraction A.B over all index tuples is sum_c mult_c A_c B_c, with
 * mult_c the number of index permutations of component c (hm_mult).
 *
 * Header-only, plain C99, no dependency on the rest of md-sim, so the
 * stand-alone generator can be built from this file alone.
 */

#include <math.h>
#include <string.h>

#define HM_LMAX 3        /* tensors up to rank 3 */
#define HM_KMAX 9        /* Sonine order up to 9 */
#define HM_MAXC 10       /* components of a rank-3 tensor */

static const int hm_ncomp_tab[HM_LMAX + 1] = {1, 3, 6, 10};

/* index tuples of the stored components (0=x, 1=y, 2=z) */
static const int hm_idx2[6][2] = {{0,0},{1,1},{2,2},{0,1},{0,2},{1,2}};
static const int hm_idx3[10][3] = {
    {0,0,0},{0,0,1},{0,0,2},{0,1,1},{0,1,2},{0,2,2},{1,1,1},{1,1,2},{1,2,2},{2,2,2}
};
static const char *const hm_lab1[3]  = {"x", "y", "z"};
static const char *const hm_lab2[6]  = {"xx", "yy", "zz", "xy", "xz", "yz"};
static const char *const hm_lab3[10] = {"xxx", "xxy", "xxz", "xyy", "xyz", "xzz",
                                        "yyy", "yyz", "yzz", "zzz"};
static const double hm_mult2[6]  = {1, 1, 1, 2, 2, 2};
static const double hm_mult3[10] = {1, 3, 3, 3, 6, 3, 1, 3, 3, 1};

static inline int hm_ncomp(int l) { return hm_ncomp_tab[l]; }

static inline const char *hm_label(int l, int c)
{
    switch (l) {
    case 1:  return hm_lab1[c];
    case 2:  return hm_lab2[c];
    case 3:  return hm_lab3[c];
    default: return "";
    }
}

static inline double hm_mult(int l, int c)
{
    switch (l) {
    case 2:  return hm_mult2[c];
    case 3:  return hm_mult3[c];
    default: return 1.0;
    }
}

/* component index for a label like "xyy" (any order: "yxy" works too), or -1 */
static inline int hm_comp_from_label(int l, const char *lab)
{
    if ((int)strlen(lab) != l) return -1;
    int cnt[3] = {0, 0, 0};
    for (int i = 0; i < l; i++) {
        if (lab[i] < 'x' || lab[i] > 'z') return -1;
        cnt[lab[i] - 'x']++;
    }
    for (int c = 0; c < hm_ncomp(l); c++) {
        int cc[3] = {0, 0, 0};
        for (int i = 0; i < l; i++) {
            int a = (l == 1) ? c : (l == 2) ? hm_idx2[c][i] : hm_idx3[c][i];
            cc[a]++;
        }
        if (cc[0] == cnt[0] && cc[1] == cnt[1] && cc[2] == cnt[2]) return c;
    }
    return -1;
}

/* Sonine (generalized Laguerre) coefficient c_{km}^l, Ji & Held 2006 Eq. (13):
 *   L_k^{(l+1/2)}(x) = sum_m c_km x^m,
 *   c_km = (-1)^m (l+k+1/2)! / ((k-m)! (l+m+1/2)! m!)                       */
static inline double hm_sonine_coef(int l, int k, int m)
{
    double a = l + 0.5;
    double c = tgamma(a + k + 1.0) / (tgamma((double)(k - m) + 1.0) * tgamma(a + m + 1.0)
                                     * tgamma((double)m + 1.0));
    return (m % 2) ? -c : c;
}

/* L_k^{(l+1/2)}(x) for k = 0..kmax, by the three-term recurrence
 *   (k+1) L_{k+1} = (2k+1+a-x) L_k - (k+a) L_{k-1},  a = l+1/2             */
static inline void hm_sonine_all(int l, int kmax, double x, double *L)
{
    double a = l + 0.5;
    L[0] = 1.0;
    if (kmax >= 1) L[1] = 1.0 + a - x;
    for (int k = 1; k < kmax; k++) {
        L[k + 1] = ((2.0 * k + 1.0 + a - x) * L[k] - (k + a) * L[k - 1]) / (k + 1.0);
    }
}

/* sigma_k^l = sigma_l lambda_k^l, Ji & Held 2006 Eq. (17) */
static inline double hm_sigma(int l, int k)
{
    double sig_l = 1.0;                       /* l!/(2l+1)!! */
    for (int i = 1; i <= l; i++) sig_l *= (double)i / (2.0 * i + 1.0);
    double lam = tgamma(l + k + 1.5) / (tgamma(k + 1.0) * tgamma(1.5));
    return sig_l * lam;
}

/* Components of the symmetric traceless P^l(s), Ji & Held 2006 Eqs. (14)-(16):
 *   P^0 = 1, P^1 = s, P^2 = ss - s^2 I/3,
 *   P^3_ijk = s_i s_j s_k - (s^2/5)(d_ij s_k + d_ik s_j + d_jk s_i)          */
static inline void hm_tensor(int l, const double s[3], double s2, double *P)
{
    switch (l) {
    case 0:
        P[0] = 1.0;
        break;
    case 1:
        P[0] = s[0]; P[1] = s[1]; P[2] = s[2];
        break;
    case 2:
        for (int c = 0; c < 6; c++) {
            int i = hm_idx2[c][0], j = hm_idx2[c][1];
            P[c] = s[i] * s[j] - ((i == j) ? s2 / 3.0 : 0.0);
        }
        break;
    case 3:
        for (int c = 0; c < 10; c++) {
            int i = hm_idx3[c][0], j = hm_idx3[c][1], k = hm_idx3[c][2];
            double tr = ((i == j) ? s[k] : 0.0) + ((i == k) ? s[j] : 0.0)
                      + ((j == k) ? s[i] : 0.0);
            P[c] = s[i] * s[j] * s[k] - 0.2 * s2 * tr;
        }
        break;
    }
}

/* Trace of a stored symmetric tensor over its first two indices:
 *   l=2: tr = T_xx + T_yy + T_zz                  (1 value)
 *   l=3: tr_k = T_xxk + T_yyk + T_zzk, k = x,y,z  (3 values)
 * A valid moment tensor must have all traces zero. Returns how many values
 * were written (0 for l < 2). */
static inline int hm_traces(int l, const double *T, double *tr)
{
    if (l == 2) {
        tr[0] = T[0] + T[1] + T[2];
        return 1;
    }
    if (l == 3) {
        for (int k = 0; k < 3; k++) {
            tr[k] = 0.0;
            for (int i = 0; i < 3; i++) {
                char lab[4] = {(char)('x' + i), (char)('x' + i), (char)('x' + k), 0};
                tr[k] += T[hm_comp_from_label(3, lab)];
            }
        }
        return 3;
    }
    return 0;
}

#endif /* HERMITE_H */
