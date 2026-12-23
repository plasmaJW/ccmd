#ifndef FORCE_MIXED_H
#define FORCE_MIXED_H

/* Mixed-precision pair force (pair_precision = mixed).
 *
 * Why: on GeForce GPUs (RTX 4090: FP64 = 1/64 of FP32) the all-pairs
 * kernel is limited by FP64 arithmetic -- each pair needs three FP64
 * divisions for the minimum image plus a sqrt and a division for the
 * force, and FP64 division/sqrt expand to many instructions.
 *
 * What stays exact, what becomes FP32:
 *   - Positions stay FP64 on the device (integration is untouched).
 *   - Before each force call the positions are mapped to 64-bit fixed
 *     point: X = frac(x/L) * 2^64 (unsigned). The pair displacement is the
 *     integer difference X_i - X_j read as a SIGNED 64-bit number, which is
 *     the minimum image for free (two's-complement wrap-around), with no
 *     rounding at all.
 *   - Only that exact displacement is rounded to FP32 (relative error
 *     6e-8 regardless of r, also for a close pair across the boundary).
 *     Plain FP32 coordinates would NOT do: at L = 34 their resolution is
 *     2e-6, a 1e-4 relative error for a pair at r = 0.02.
 *   - r^2, 1/r (rsqrtf + one Newton step), the soft-core factor and the
 *     products are FP32. Per-tile partial sums are FP32, added to FP64
 *     accumulators once per tile.
 *   - F_ij = -F_ji holds exactly per pair (the integer displacement is
 *     exactly antisymmetric and the FP32 operations are sign-symmetric).
 *
 * The FP64 path (force_core.h) remains the reference. The CPU test
 * tests/emulate_mixed.c includes this header to measure the error of this
 * exact arithmetic on real dumps without a GPU.
 *
 * MD_FIX_SHIFT32 selects a 32-bit fixed-point variant (benchmark only):
 * the high 32 bits of the same fixed-point number, resolution L / 2^32.
 */

#include <stdint.h>
#include <math.h>
#include "force_core.h"   /* md-sim-82: md_rmin2_attract_host / md_c_rmin2_attract_f */

#ifdef __CUDACC__
  #define MDM_HD __host__ __device__ __forceinline__
#else
  #define MDM_HD static inline
#endif

#define MD_TWO_POW64 18446744073709551616.0     /* 2^64 */
#define MD_TWO_POW_M64 5.42101086242752217e-20  /* 2^-64 */

/* FP64 position -> 64-bit fixed point fraction of the box, any x (also
 * outside [0, L)). */
MDM_HD uint64_t md_fix64(double x, double inv_box)
{
    double u = x * inv_box;
    u -= floor(u);
    if (u >= 1.0) u -= 1.0;          /* floor rounding for tiny negative x */
    if (u < 0.0)  u = 0.0;
#ifdef __CUDA_ARCH__
    return __double2ull_rz(u * MD_TWO_POW64);
#else
    return (uint64_t)(u * MD_TWO_POW64);
#endif
}

/* exact minimum-image displacement in fixed point -> FP32 length.
 * scale = (float)(L * 2^-64). */
MDM_HD float md_fixdiff_f(uint64_t a, uint64_t b, float scale)
{
    int64_t d = (int64_t)(a - b);    /* unsigned wrap, then two's complement */
#ifdef __CUDA_ARCH__
    return __ll2float_rn(d) * scale;
#else
    return (float)d * scale;
#endif
}

/* 32-bit variant: the high word of the 64-bit fixed point number.
 * scale32 = (float)(L * 2^-32). */
MDM_HD float md_fixdiff32_f(uint32_t a, uint32_t b, float scale32)
{
    int32_t d = (int32_t)(a - b);
#ifdef __CUDA_ARCH__
    return __int2float_rn(d) * scale32;
#else
    return (float)d * scale32;
#endif
}

/* 1/sqrt(r2) in FP32 with one Newton step (the hardware rsqrtf is accurate
 * to ~2 ulp; after the step ~1 ulp). */
MDM_HD float md_rsqrt_f(float r2)
{
#ifdef __CUDA_ARCH__
    float y = rsqrtf(r2);
#else
    float y = 1.0f / sqrtf(r2);
#endif
    return y * (1.5f - 0.5f * r2 * y * y);
}

/* md-sim-82: rmin2 (and its inverse) for one pair; see force_core.h, rmin2_attract. */
/* Returns 1 if the pair switched to rmin2_attract. */
MDM_HD int md_pair_rmin2_f(float coeff, float *rmin2, float *inv_rmin2)
{
#ifdef __CUDA_ARCH__
    if (coeff < 0.0f && md_c_rmin2_attract_f > 0.0f) { *rmin2 = md_c_rmin2_attract_f; *inv_rmin2 = md_c_inv_rmin2_attract_f; return 1; }
#else
    if (coeff < 0.0f && md_rmin2_attract_host > 0.0) {
        *rmin2 = (float)md_rmin2_attract_host; *inv_rmin2 = (float)(1.0 / md_rmin2_attract_host);
        return 1;
    }
#endif
    return 0;
}

/* Soft-core factor in FP32, same physics as md_softcore_factor:
 *   f = coeff / (max(r2, rmin2) * r)
 * written without a division: coeff * (1/r) * (1/max(r2, rmin2)). */
MDM_HD float md_softcore_factor_f(float r2, float rmin2, float inv_rmin2, float coeff)
{
    md_pair_rmin2_f(coeff, &rmin2, &inv_rmin2);   /* md-sim-82 */
    float ir = md_rsqrt_f(r2);
    return (r2 > rmin2) ? coeff * ir * ir * ir : coeff * ir * inv_rmin2;
}

/* Ewald real-space factor in FP32, same physics as md_ewald_real_factor. */
#define MD_TWO_OVER_SQRTPI_F 1.12837916709551257f
MDM_HD float md_ewald_real_factor_f(float r2, float rmin2, float inv_rmin2, float alpha, float coeff)
{
    const int att = md_pair_rmin2_f(coeff, &rmin2, &inv_rmin2);   /* md-sim-82 */
    float ir = md_rsqrt_f(r2);
    float r = r2 * ir;
    /* md-sim-82: inside the (larger) attractive core, erfc(a r)/r^3 and the soft-core correction 1/r^3 nearly
     * cancel in FP32. Same value written with erfc - 1 = -erf (no cancellation). Only for pairs that use
     * rmin2_attract, so every other pair keeps the md-sim-81 arithmetic bit for bit. */
    if (att && r2 < rmin2)
        return coeff * (ir * inv_rmin2 - erff(alpha * r) * ir * ir * ir
                        + MD_TWO_OVER_SQRTPI_F * alpha * expf(-alpha * alpha * r2) * ir * ir);
    float f = coeff * (erfcf(alpha * r) * ir + MD_TWO_OVER_SQRTPI_F * alpha * expf(-alpha * alpha * r2)) * ir * ir;
    if (r2 < rmin2) f += coeff * (ir * inv_rmin2 - ir * ir * ir);
    return f;
}

/* md-sim-71: Yukawa pair and its Ewald real-space part in FP32 (same physics as md_yukawa_factor and
 * md_yukawa_ewald_real_factor in force_core.h) */
MDM_HD float md_yukawa_factor_f(float r2, float rmin2, float inv_rmin2, float kappa, float coeff)
{
    md_pair_rmin2_f(coeff, &rmin2, &inv_rmin2);   /* md-sim-82 */
    float ir = md_rsqrt_f(r2);
    if (r2 > rmin2) { float r = r2 * ir; return coeff * expf(-kappa * r) * (1.0f + kappa * r) * ir * ir * ir; }
    float rmin = sqrtf(rmin2);
    return coeff * expf(-kappa * rmin) * (1.0f + kappa * rmin) * ir * inv_rmin2;
}
MDM_HD float md_yukawa_ewald_real_factor_f(float r2, float rmin2, float inv_rmin2, float alpha, float kappa, float coeff)
{
    md_pair_rmin2_f(coeff, &rmin2, &inv_rmin2);   /* md-sim-82 */
    float ir = md_rsqrt_f(r2), r = r2 * ir, h = 0.5f * kappa / alpha;
    float A = expf(kappa * r) * erfcf(alpha * r + h), B = expf(-kappa * r) * erfcf(alpha * r - h);
    float G = expf(-alpha * alpha * r2 - h * h);
    float f = coeff * (0.5f * (A + B) * ir * ir * ir - 0.5f * (kappa * (A - B) - 2.0f * MD_TWO_OVER_SQRTPI_F * alpha * G) * ir * ir);
    if (r2 < rmin2) f += md_yukawa_factor_f(r2, rmin2, inv_rmin2, kappa, coeff) - coeff * expf(-kappa * r) * (1.0f + kappa * r) * ir * ir * ir;
    return f;
}

#endif /* FORCE_MIXED_H */
