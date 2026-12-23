#ifndef FORCE_CORE_H
#define FORCE_CORE_H

/* The pairwise force math, in ONE place, compiled by BOTH the CPU path
 * (force_cpu.c) and the GPU path (force_kernel.cu).
 *
 * This file exists because of a specific bug in the previous codebase:
 * the CPU and GPU force routines were written separately and drifted
 * apart (one clamped r2, the other clamped r), producing a ~3.6%
 * discrepancy that took a long time to locate. If the formula lives in
 * exactly one place and both paths #include it, that class of bug
 * cannot recur -- a change to the physics is a change to both paths by
 * construction.
 *
 * MD_HD expands to __host__ __device__ when compiled by nvcc, and to
 * nothing for a plain C compiler, so the same source is valid in both.
 */

#include <math.h>

#ifdef __CUDACC__
  #define MD_HD __host__ __device__ __forceinline__
#else
  #define MD_HD static inline
#endif

/* ---- md-sim-82: soft-core radius for attractive pairs ----------------------
 * Input key rmin2_attract (default 0 = off). When > 0, every pair with
 * q_i q_j < 0 uses rmin2_attract in place of rmin2 in ALL the pair functions of
 * this file and of force_mixed.h (force, potential, Ewald real space, Yukawa,
 * explicit images, FP32 mixed). Repulsive pairs keep rmin2. The sign test uses
 * the coeff argument, which every caller builds as gamma q_i q_j (gamma > 0).
 *   host  : md_rmin2_attract_host (weak definition here, set once by main.c)
 *   device: one __constant__ copy per CUDA translation unit and per device,
 *           filled by md_rmin2_attract_sync() before each kernel launch that
 *           reaches these functions (src/force_kernel.cu, ewald_gpu.cu, fmm_gpu.cu). */
#ifdef __cplusplus
extern "C" {
#endif
__attribute__((weak)) double md_rmin2_attract_host = 0.0;
/* md-sim-84 (docs/BOX_ASPECT.txt): box L_x = L_y = box_length, L_z = md_box_aspect_host * box_length.
 * Set once by main.c from the input key box_aspect (an integer K >= 1; 1 = cubic). Host code only:
 * every CPU routine that wraps or measures along z uses md_box_lz(box_length). With K = 1 the
 * product is exact, so cubic runs are unchanged to the last bit. */
__attribute__((weak)) double md_box_aspect_host = 1.0;
#ifdef __cplusplus
}
#endif
static inline double md_box_lz(double box_length) { return box_length * md_box_aspect_host; }
static inline double md_box_volume(double box_length) { return box_length * box_length * box_length * md_box_aspect_host; }

#ifdef __CUDACC__
#include <cuda_runtime.h>
static __constant__ double md_c_rmin2_attract;
static __constant__ float  md_c_rmin2_attract_f;
static __constant__ float  md_c_inv_rmin2_attract_f;
#ifndef MD_RMIN2_ATT_MAX_DEV
#define MD_RMIN2_ATT_MAX_DEV 64
#endif
static double md_rmin2_attract_on_dev[MD_RMIN2_ATT_MAX_DEV];   /* host side, this translation unit */
/* Uploads the host value to the current device if this translation unit has not done so yet. */
static inline int md_rmin2_attract_sync(void)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MD_RMIN2_ATT_MAX_DEV) return -1;
    const double a = md_rmin2_attract_host;
    if (md_rmin2_attract_on_dev[dev] == a) return 0;     /* both 0 at start: nothing to do */
    const float af = (float)a, iaf = a > 0.0 ? (float)(1.0 / a) : 0.0f;
    if (cudaMemcpyToSymbol(md_c_rmin2_attract, &a, sizeof a) != cudaSuccess ||
        cudaMemcpyToSymbol(md_c_rmin2_attract_f, &af, sizeof af) != cudaSuccess ||
        cudaMemcpyToSymbol(md_c_inv_rmin2_attract_f, &iaf, sizeof iaf) != cudaSuccess) return -1;
    md_rmin2_attract_on_dev[dev] = a;
    return 0;
}
#endif

/* rmin2 for one pair: rmin2_attract if the pair attracts and the key is set. */
MD_HD double md_pair_rmin2(double rmin2, double coeff)
{
#ifdef __CUDA_ARCH__
    const double a = md_c_rmin2_attract;
#else
    const double a = md_rmin2_attract_host;
#endif
    return (coeff < 0.0 && a > 0.0) ? a : rmin2;
}

/* Minimum-image displacement along one axis. */
MD_HD double md_min_image(double d, double box_length)
{
    return d - box_length * round(d / box_length);
}

/* Soft-core pair force magnitude factor f, such that F = f * rij.
 *
 *   r2_eff = max(r2, rmin2)
 *   r      = sqrt(r2)        <-- raw r, NOT r_eff, in the denominator
 *   f      = coeff / (r2_eff * r)
 *
 * coeff is gamma * charge_i * charge_j, computed by the caller.
 * Callers must apply the rmax cutoff themselves (r2 > rmax2 -> no
 * contribution) before calling this; it is kept out of here so the GPU
 * kernel can skip the whole pair early.
 */
MD_HD double md_softcore_factor(double r2, double rmin2, double coeff)
{
    rmin2 = md_pair_rmin2(rmin2, coeff);   /* md-sim-82 */
    double r2_eff = (r2 > rmin2) ? r2 : rmin2;
    double r      = sqrt(r2);
    return coeff / (r2_eff * r);
}

/* Soft-core pair potential, consistent with md_softcore_factor above and
 * with the shifted-cutoff option.
 *
 *   r >  rmax : 0                                      (handled by caller)
 *   r >= rmin : coeff / r
 *   r <  rmin : 2*coeff/rmin - coeff*r/rmin2           (linear inside the core)
 *
 * shift is subtracted from both branches; pass coeff/rmax for a shifted
 * potential (continuous at the cutoff) or 0.0 for the plain one.
 */
MD_HD double md_softcore_potential(double r2, double rmin2, double coeff, double shift)
{
    rmin2 = md_pair_rmin2(rmin2, coeff);   /* md-sim-82 */
    double r = sqrt(r2);
    if (r2 >= rmin2) {
        return coeff / r - shift;
    }
    double rmin = sqrt(rmin2);
    return 2.0 * coeff / rmin - coeff * r / rmin2 - shift;
}

/* ---- explicit periodic images (force_method=images) ----------------------
 * The previous Fortran code's scheme: every image j + n L (n integer vector)
 * within a SPHERE of radius rmax around i interacts, with the shifted
 * potential V - V(rmax). (d is the minimum-image displacement, so shells
 * |n_a| <= nimg with nimg = ceil(rmax/L + 1/2) cover the sphere.) With
 * rmax <= L/2 this is identical to minimum image with an rmax cutoff.
 * The particle's own images (j == i) are skipped by the callers: their
 * forces cancel in +n/-n pairs and they only add a constant energy. */
MD_HD int md_image_shells(double rmax2, double box_length)
{
    return (int)ceil(sqrt(rmax2) / box_length + 0.5);
}

MD_HD void md_images_force(double dx, double dy, double dz, double box_length, int nimg,
                           double rmin2, double rmax2, double coeff,
                           double *fx, double *fy, double *fz)
{
    for (int a = -nimg; a <= nimg; a++)
        for (int b = -nimg; b <= nimg; b++)
            for (int c = -nimg; c <= nimg; c++) {
                double ex = dx + a * box_length, ey = dy + b * box_length, ez = dz + c * box_length;
                double r2 = ex * ex + ey * ey + ez * ez;
                if (r2 > rmax2) continue;
                double f = md_softcore_factor(r2, rmin2, coeff);
                *fx += f * ex; *fy += f * ey; *fz += f * ez;
            }
}

MD_HD double md_images_potential(double dx, double dy, double dz, double box_length, int nimg,
                                 double rmin2, double rmax2, double coeff, double shift)
{
    double u = 0.0;
    for (int a = -nimg; a <= nimg; a++)
        for (int b = -nimg; b <= nimg; b++)
            for (int c = -nimg; c <= nimg; c++) {
                double ex = dx + a * box_length, ey = dy + b * box_length, ez = dz + c * box_length;
                double r2 = ex * ex + ey * ey + ez * ez;
                if (r2 > rmax2) continue;
                u += md_softcore_potential(r2, rmin2, coeff, shift);
            }
    return u;
}

/* md-sim-84: the same two sums in a box L x L x Lz (CPU path; nimgz shells along z).
 * With Lz = L and nimgz = nimg they are the functions above, operation for operation. */
MD_HD void md_images_force_box(double dx, double dy, double dz, double box_length, double box_lz, int nimg, int nimgz,
                               double rmin2, double rmax2, double coeff,
                               double *fx, double *fy, double *fz)
{
    for (int a = -nimg; a <= nimg; a++)
        for (int b = -nimg; b <= nimg; b++)
            for (int c = -nimgz; c <= nimgz; c++) {
                double ex = dx + a * box_length, ey = dy + b * box_length, ez = dz + c * box_lz;
                double r2 = ex * ex + ey * ey + ez * ez;
                if (r2 > rmax2) continue;
                double f = md_softcore_factor(r2, rmin2, coeff);
                *fx += f * ex; *fy += f * ey; *fz += f * ez;
            }
}

MD_HD double md_images_potential_box(double dx, double dy, double dz, double box_length, double box_lz, int nimg, int nimgz,
                                     double rmin2, double rmax2, double coeff, double shift)
{
    double u = 0.0;
    for (int a = -nimg; a <= nimg; a++)
        for (int b = -nimg; b <= nimg; b++)
            for (int c = -nimgz; c <= nimgz; c++) {
                double ex = dx + a * box_length, ey = dy + b * box_length, ez = dz + c * box_lz;
                double r2 = ex * ex + ey * ey + ez * ez;
                if (r2 > rmax2) continue;
                u += md_softcore_potential(r2, rmin2, coeff, shift);
            }
    return u;
}

/* ---- Ewald real-space pair term (force_method=ewald) ---------------------
 * Shared by the CPU (src/ewald.c) and GPU (src/ewald_gpu.cu) solvers.
 * F = f * r_ij with
 *   f = coeff * [erfc(a r)/r + (2a/sqrt(pi)) exp(-a^2 r^2)] / r^2
 * plus, inside the soft core (r < rmin), the difference between the
 * md-sim soft-core force and bare Coulomb, coeff * (1/(rmin2 r) - 1/r^3).
 * The potential is coeff*erfc(a r)/r plus the matching soft-core difference
 * coeff*(2/rmin - r/rmin2 - 1/r). The caller applies the cutoff r < rc and
 * skips r = 0. */
#define MD_TWO_OVER_SQRTPI 1.12837916709551257390

MD_HD double md_ewald_real_factor(double r2, double rmin2, double alpha, double coeff)
{
    rmin2 = md_pair_rmin2(rmin2, coeff);   /* md-sim-82 */
    double r = sqrt(r2);
    double f = coeff * (erfc(alpha * r) / r + MD_TWO_OVER_SQRTPI * alpha * exp(-alpha * alpha * r2)) / r2;
    if (r2 < rmin2) f += coeff * (1.0 / (rmin2 * r) - 1.0 / (r2 * r));
    return f;
}

MD_HD double md_ewald_real_potential(double r2, double rmin2, double alpha, double coeff)
{
    rmin2 = md_pair_rmin2(rmin2, coeff);   /* md-sim-82 */
    double r = sqrt(r2);
    double u = coeff * erfc(alpha * r) / r;
    if (r2 < rmin2) u += coeff * (2.0 / sqrt(rmin2) - r / rmin2 - 1.0 / r);
    return u;
}

/* ---- md-sim-71: Yukawa (screened Coulomb) pair, U = coeff exp(-kappa r) / r ---------------------------
 * kappa in code length units (input yukawa_kappa = kappa r0, docs/YUKAWA.txt). Soft core as for Coulomb:
 * inside rmin the force keeps its magnitude at rmin, F(rmin) = coeff e^{-kappa rmin} (1 + kappa rmin) / rmin^2,
 * and the potential is linear, U = U(rmin) + F(rmin) (rmin - r). kappa = 0 gives md_softcore_factor /
 * md_softcore_potential (the Coulomb code paths do not call these; kappa = 0 never comes here). */
MD_HD double md_yukawa_factor(double r2, double rmin2, double kappa, double coeff)
{
    rmin2 = md_pair_rmin2(rmin2, coeff);   /* md-sim-82 */
    double r = sqrt(r2);
    if (r2 >= rmin2) return coeff * exp(-kappa * r) * (1.0 + kappa * r) / (r2 * r);
    double rmin = sqrt(rmin2);
    return coeff * exp(-kappa * rmin) * (1.0 + kappa * rmin) / (rmin2 * r);
}

MD_HD double md_yukawa_potential(double r2, double rmin2, double kappa, double coeff, double shift)
{
    rmin2 = md_pair_rmin2(rmin2, coeff);   /* md-sim-82 */
    double r = sqrt(r2);
    if (r2 >= rmin2) return coeff * exp(-kappa * r) / r - shift;
    double rmin = sqrt(rmin2), e = exp(-kappa * rmin);
    return coeff * (e / rmin + e * (1.0 + kappa * rmin) * (rmin - r) / rmin2) - shift;
}

/* Ewald split of the Yukawa pair (Salin & Caillol, J. Chem. Phys. 113, 10459 (2000)):
 *   e^{-kr}/r = psi_r(r) + psi_k(r),
 *   psi_r(r) = [A + B] / (2r),  A = e^{kr} erfc(a r + k/2a),  B = e^{-kr} erfc(a r - k/2a)
 *   k space: (4 pi / V) sum_k e^{-(k^2 + kappa^2)/4a^2} / (k^2 + kappa^2) |rho_k|^2 / 2, k = 0 included
 * F = f r with f = -psi_r'(r)/r = (A + B)/(2 r^3) - [kappa (A - B) - (4a/sqrt(pi)) G] / (2 r^2),
 *   G = exp(-a^2 r^2 - kappa^2/4a^2). kappa -> 0: the Coulomb erfc formulas above.
 * Inside rmin the difference between the Yukawa soft core and the bare Yukawa pair is added (as for Coulomb). */
MD_HD double md_yukawa_ewald_real_factor(double r2, double rmin2, double alpha, double kappa, double coeff)
{
    rmin2 = md_pair_rmin2(rmin2, coeff);   /* md-sim-82 */
    double r = sqrt(r2), h = 0.5 * kappa / alpha;
    double A = exp(kappa * r) * erfc(alpha * r + h), B = exp(-kappa * r) * erfc(alpha * r - h);
    double G = exp(-alpha * alpha * r2 - h * h);
    double f = coeff * ((A + B) / (2.0 * r2 * r) - (kappa * (A - B) - 2.0 * MD_TWO_OVER_SQRTPI * alpha * G) / (2.0 * r2));
    if (r2 < rmin2) f += md_yukawa_factor(r2, rmin2, kappa, coeff) - coeff * exp(-kappa * r) * (1.0 + kappa * r) / (r2 * r);
    return f;
}

MD_HD double md_yukawa_ewald_real_potential(double r2, double rmin2, double alpha, double kappa, double coeff)
{
    rmin2 = md_pair_rmin2(rmin2, coeff);   /* md-sim-82 */
    double r = sqrt(r2), h = 0.5 * kappa / alpha;
    double u = coeff * (exp(kappa * r) * erfc(alpha * r + h) + exp(-kappa * r) * erfc(alpha * r - h)) / (2.0 * r);
    if (r2 < rmin2) u += md_yukawa_potential(r2, rmin2, kappa, coeff, 0.0) - coeff * exp(-kappa * r) / r;
    return u;
}

/* constant energies of the periodic Yukawa system (gamma and charges outside):
 *   self (per q_i^2):      -[a/sqrt(pi) e^{-kappa^2/4a^2} - (kappa/2) erfc(kappa/2a)]
 *   k = 0 term (per Q^2):  (2 pi / V) e^{-kappa^2/4a^2} / kappa^2        (Ewald only)
 *   background (per Q^2): -(2 pi / V) / kappa^2   uniform neutralizing background (docs/YUKAWA.txt); no force */
MD_HD double md_yukawa_self(double alpha, double kappa)
{
    double h = 0.5 * kappa / alpha;
    return -(alpha / sqrt(3.14159265358979323846) * exp(-h * h) - 0.5 * kappa * erfc(h));
}
MD_HD double md_yukawa_k0(double alpha, double kappa, double V)
{
    return 2.0 * 3.14159265358979323846 / V * exp(-0.25 * kappa * kappa / (alpha * alpha)) / (kappa * kappa);
}
MD_HD double md_yukawa_background(double kappa, double V)
{
    return -2.0 * 3.14159265358979323846 / (V * kappa * kappa);
}
/* k = 0 term + background together, without the cancellation of the two 1/kappa^2 terms at small kappa:
 * (2 pi / (V kappa^2)) (e^{-kappa^2/4a^2} - 1) -> -pi / (2 a^2 V), the Coulomb background term */
MD_HD double md_yukawa_k0_background(double alpha, double kappa, double V)
{
    return 2.0 * 3.14159265358979323846 / (V * kappa * kappa) * expm1(-0.25 * kappa * kappa / (alpha * alpha));
}

#endif /* FORCE_CORE_H */
