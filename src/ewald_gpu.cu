/* GPU Ewald solver. See include/gpu_ewald.h for the structure and
 * src/ewald.c for the CPU reference it must reproduce. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include "gpu_ctx.h"
#include "gpu_ewald.h"
#include "force_core.h"   /* md_min_image, md_ewald_real_factor/potential */
#include "force_mixed.h"  /* pair_precision=mixed */
#include "gpu_force.h"    /* gpu_pair_precision, gpu_make_fixed */

#define SK_THREADS 256    /* threads per block of the structure-factor kernel (power of 2) */

typedef struct {
    int on;
    int nk;
    double L, alpha, rc2, V;
    double Lz;                    /* md-sim-84: L_z (EwaldCtx.Lz) */
    double kappa;                 /* md-sim-71: Yukawa (EwaldCtx.kappa); 0 = Coulomb */
    double q2sum, qsum;           /* sum Z^2, sum Z (for the constant energy terms) */
    double *d_kx, *d_ky, *d_kz, *d_kfac;   /* [nk] */
    double *d_sre, *d_sim;                 /* [nk] structure factor */
    double *h_kfac, *h_sre, *h_sim;        /* host copies for the k-space energy */
    int diag_only;                         /* md-sim-47: only for the virial (force_method=fmm, stress=on) */
    int nvir;                              /* particles the virial buffers hold */
    double *d_vir, *h_vir;                 /* [6 n] per-particle virial (half of each pair) */
    double *h_kx, *h_ky, *h_kz;            /* host k vectors for the k-space virial */
    int nsp;                               /* md-sim-79: species of the buffers below (0 = none yet) */
    double *d_sre_sp, *d_sim_sp;           /* [nsp nk] per-species structure factor */
    double *h_sre_sp, *h_sim_sp;
} GpuEwald;

static GpuEwald g = {0};

#define CK(call)                                                                  \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                    cudaGetErrorString(err_));                                    \
            return -1;                                                            \
        }                                                                         \
    } while (0)

/* ------------------------------------------------------------------ kernels */

/* Real-space part, overwriting frc. Same tiling as force_kernel. */
template <int YUK>
__global__ void ewald_real_kernel(const double * __restrict__ pos_x,
                                  const double * __restrict__ pos_y,
                                  const double * __restrict__ pos_z,
                                  const double * __restrict__ charge,
                                  double * __restrict__ frc_x,
                                  double * __restrict__ frc_y,
                                  double * __restrict__ frc_z,
                                  int n, double L, double Lz, double rc2, double rmin2,
                                  double alpha, double gamma, double kappa)
{
    extern __shared__ double sh[];
    double *s_x = sh, *s_y = sh + blockDim.x, *s_z = sh + 2 * blockDim.x, *s_q = sh + 3 * blockDim.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double xi = 0.0, yi = 0.0, zi = 0.0, qi = 0.0;
    if (i < n) { xi = pos_x[i]; yi = pos_y[i]; zi = pos_z[i]; qi = charge[i]; }
    double fx = 0.0, fy = 0.0, fz = 0.0;
    for (int tile = 0; tile * blockDim.x < n; tile++) {
        int jl = tile * blockDim.x + threadIdx.x;
        if (jl < n) { s_x[threadIdx.x] = pos_x[jl]; s_y[threadIdx.x] = pos_y[jl]; s_z[threadIdx.x] = pos_z[jl]; s_q[threadIdx.x] = charge[jl]; }
        __syncthreads();
        int tend = min((int)blockDim.x, n - tile * (int)blockDim.x);
        for (int k = 0; k < tend; k++) {
            int j = tile * blockDim.x + k;
            if (j == i) continue;
            double dx = md_min_image(xi - s_x[k], L);
            double dy = md_min_image(yi - s_y[k], L);
            double dz = md_min_image(zi - s_z[k], Lz);
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= rc2 || r2 == 0.0) continue;
            double f = YUK ? md_yukawa_ewald_real_factor(r2, rmin2, alpha, kappa, gamma * qi * s_q[k])
                           : md_ewald_real_factor(r2, rmin2, alpha, gamma * qi * s_q[k]);
            fx += f * dx; fy += f * dy; fz += f * dz;
        }
        __syncthreads();
    }
    if (i < n) { frc_x[i] = fx; frc_y[i] = fy; frc_z[i] = fz; }
}

/* Real-space part, mixed precision (include/force_mixed.h): exact fixed-point
 * displacement, FP32 erfc/exp and pair math, FP64 accumulation per tile. */
template <int YUK>
__global__ void ewald_real_kernel_mixed(const unsigned long long * __restrict__ fix,
                                        const double * __restrict__ charge,
                                        double * __restrict__ frc_x,
                                        double * __restrict__ frc_y,
                                        double * __restrict__ frc_z,
                                        int n, float scale, float scalez, float rc2, float rmin2, float inv_rmin2,
                                        float alpha, float gamma, float kappa)
{
    extern __shared__ unsigned long long shf[];
    unsigned long long *s_x = shf, *s_y = shf + blockDim.x, *s_z = shf + 2 * blockDim.x;
    float *s_q = (float *)(shf + 3 * blockDim.x);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long xi = 0, yi = 0, zi = 0;
    float qi = 0.0f;
    if (i < n) { xi = fix[3 * i]; yi = fix[3 * i + 1]; zi = fix[3 * i + 2]; qi = gamma * (float)charge[i]; }
    double fx = 0.0, fy = 0.0, fz = 0.0;
    for (int tile = 0; tile * blockDim.x < n; tile++) {
        int jl = tile * blockDim.x + threadIdx.x;
        if (jl < n) {
            s_x[threadIdx.x] = fix[3 * jl]; s_y[threadIdx.x] = fix[3 * jl + 1]; s_z[threadIdx.x] = fix[3 * jl + 2];
            s_q[threadIdx.x] = (float)charge[jl];
        }
        __syncthreads();
        int tend = min((int)blockDim.x, n - tile * (int)blockDim.x);
        float px = 0.0f, py = 0.0f, pz = 0.0f;
        for (int k = 0; k < tend; k++) {
            if (tile * (int)blockDim.x + k == i) continue;
            float dx = md_fixdiff_f(xi, s_x[k], scale);
            float dy = md_fixdiff_f(yi, s_y[k], scale);
            float dz = md_fixdiff_f(zi, s_z[k], scalez);
            float r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= rc2 || r2 == 0.0f) continue;
            float f = YUK ? md_yukawa_ewald_real_factor_f(r2, rmin2, inv_rmin2, alpha, kappa, qi * s_q[k])
                          : md_ewald_real_factor_f(r2, rmin2, inv_rmin2, alpha, qi * s_q[k]);
            px += f * dx; py += f * dy; pz += f * dz;
        }
        fx += px; fy += py; fz += pz;
        __syncthreads();
    }
    if (i < n) { frc_x[i] = fx; frc_y[i] = fy; frc_z[i] = fz; }
}

/* Real-space potential: half of each particle's pair sum (pairs counted once in total). */
template <int YUK>
__global__ void ewald_real_pot_kernel(const double * __restrict__ pos_x,
                                      const double * __restrict__ pos_y,
                                      const double * __restrict__ pos_z,
                                      const double * __restrict__ charge,
                                      double * __restrict__ pe,
                                      int n, double L, double Lz, double rc2, double rmin2,
                                      double alpha, double gamma, double kappa)
{
    extern __shared__ double sh[];
    double *s_x = sh, *s_y = sh + blockDim.x, *s_z = sh + 2 * blockDim.x, *s_q = sh + 3 * blockDim.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double xi = 0.0, yi = 0.0, zi = 0.0, qi = 0.0;
    if (i < n) { xi = pos_x[i]; yi = pos_y[i]; zi = pos_z[i]; qi = charge[i]; }
    double u = 0.0;
    for (int tile = 0; tile * blockDim.x < n; tile++) {
        int jl = tile * blockDim.x + threadIdx.x;
        if (jl < n) { s_x[threadIdx.x] = pos_x[jl]; s_y[threadIdx.x] = pos_y[jl]; s_z[threadIdx.x] = pos_z[jl]; s_q[threadIdx.x] = charge[jl]; }
        __syncthreads();
        int tend = min((int)blockDim.x, n - tile * (int)blockDim.x);
        for (int k = 0; k < tend; k++) {
            int j = tile * blockDim.x + k;
            if (j == i) continue;
            double dx = md_min_image(xi - s_x[k], L);
            double dy = md_min_image(yi - s_y[k], L);
            double dz = md_min_image(zi - s_z[k], Lz);
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= rc2 || r2 == 0.0) continue;
            u += YUK ? md_yukawa_ewald_real_potential(r2, rmin2, alpha, kappa, gamma * qi * s_q[k])
                     : md_ewald_real_potential(r2, rmin2, alpha, gamma * qi * s_q[k]);
        }
        __syncthreads();
    }
    if (i < n) pe[i] = 0.5 * u;
}

/* md-sim-79: real-space potential split by the species of the partner (as potential_species_kernel). */
template <int YUK, int NS>
__global__ void ewald_real_pot_species_kernel(const double * __restrict__ pos_x,
                                              const double * __restrict__ pos_y,
                                              const double * __restrict__ pos_z,
                                              const double * __restrict__ charge,
                                              const int * __restrict__ sp,
                                              double * __restrict__ pe_sp,
                                              int n, double L, double Lz, double rc2, double rmin2,
                                              double alpha, double gamma, double kappa)
{
    extern __shared__ double sh[];
    double *s_x = sh, *s_y = sh + blockDim.x, *s_z = sh + 2 * blockDim.x, *s_q = sh + 3 * blockDim.x;
    int *s_t = (int *)(sh + 4 * blockDim.x);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double xi = 0.0, yi = 0.0, zi = 0.0, qi = 0.0;
    if (i < n) { xi = pos_x[i]; yi = pos_y[i]; zi = pos_z[i]; qi = charge[i]; }
    double u[NS];
#pragma unroll
    for (int t = 0; t < NS; t++) u[t] = 0.0;
    for (int tile = 0; tile * blockDim.x < n; tile++) {
        int jl = tile * blockDim.x + threadIdx.x;
        if (jl < n) { s_x[threadIdx.x] = pos_x[jl]; s_y[threadIdx.x] = pos_y[jl]; s_z[threadIdx.x] = pos_z[jl];
                      s_q[threadIdx.x] = charge[jl]; s_t[threadIdx.x] = sp[jl]; }
        __syncthreads();
        int tend = min((int)blockDim.x, n - tile * (int)blockDim.x);
        for (int k = 0; k < tend; k++) {
            int j = tile * blockDim.x + k;
            if (j == i) continue;
            double dx = md_min_image(xi - s_x[k], L);
            double dy = md_min_image(yi - s_y[k], L);
            double dz = md_min_image(zi - s_z[k], Lz);
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= rc2 || r2 == 0.0) continue;
            double v = YUK ? md_yukawa_ewald_real_potential(r2, rmin2, alpha, kappa, gamma * qi * s_q[k])
                           : md_ewald_real_potential(r2, rmin2, alpha, gamma * qi * s_q[k]);
            const int tj = s_t[k];
#pragma unroll
            for (int t = 0; t < NS; t++) if (tj == t) u[t] += v;
        }
        __syncthreads();
    }
    if (i < n) {
#pragma unroll
        for (int t = 0; t < NS; t++) pe_sp[(size_t)t * n + i] = 0.5 * u[t];
    }
}

/* md-sim-79: structure factor per species, S_t(k) = sum_{i of species t} Z_i exp(i k.r_i), as ewald_sk_kernel */
template <int NS>
__global__ void ewald_sk_species_kernel(const double * __restrict__ pos_x,
                                        const double * __restrict__ pos_y,
                                        const double * __restrict__ pos_z,
                                        const double * __restrict__ charge,
                                        const int * __restrict__ sp, int n,
                                        const double * __restrict__ kx,
                                        const double * __restrict__ ky,
                                        const double * __restrict__ kz, int nk,
                                        double * __restrict__ sre, double * __restrict__ sim)
{
    __shared__ double r_re[NS][SK_THREADS], r_im[NS][SK_THREADS];
    for (int k = blockIdx.x; k < nk; k += gridDim.x) {
        double a = kx[k], b = ky[k], c = kz[k];
        double cre[NS], cim[NS];
#pragma unroll
        for (int t = 0; t < NS; t++) { cre[t] = 0.0; cim[t] = 0.0; }
        for (int i = threadIdx.x; i < n; i += SK_THREADS) {
            double s, co;
            sincos(a * pos_x[i] + b * pos_y[i] + c * pos_z[i], &s, &co);
            const int ti = sp[i];
            const double q = charge[i];
#pragma unroll
            for (int t = 0; t < NS; t++) if (ti == t) { cre[t] += q * co; cim[t] += q * s; }
        }
#pragma unroll
        for (int t = 0; t < NS; t++) { r_re[t][threadIdx.x] = cre[t]; r_im[t][threadIdx.x] = cim[t]; }
        __syncthreads();
        for (int w = SK_THREADS / 2; w > 0; w >>= 1) {
            if (threadIdx.x < w) {
#pragma unroll
                for (int t = 0; t < NS; t++) { r_re[t][threadIdx.x] += r_re[t][threadIdx.x + w]; r_im[t][threadIdx.x] += r_im[t][threadIdx.x + w]; }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
#pragma unroll
            for (int t = 0; t < NS; t++) { sre[(size_t)t * nk + k] = r_re[t][0]; sim[(size_t)t * nk + k] = r_im[t][0]; }
        }
        __syncthreads();
    }
}

/* md-sim-47: real-space virial, half of each pair on each particle:
 * vir[6 i + c] = 1/2 sum_j f_ij d_a d_b (xx, yy, zz, xy, xz, yz), FP64, same pairs as the force. */
__global__ void ewald_real_vir_kernel(const double * __restrict__ pos_x,
                                      const double * __restrict__ pos_y,
                                      const double * __restrict__ pos_z,
                                      const double * __restrict__ charge,
                                      double * __restrict__ vir,
                                      int n, double L, double Lz, double rc2, double rmin2,
                                      double alpha, double gamma)
{
    extern __shared__ double sh[];
    double *s_x = sh, *s_y = sh + blockDim.x, *s_z = sh + 2 * blockDim.x, *s_q = sh + 3 * blockDim.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double xi = 0.0, yi = 0.0, zi = 0.0, qi = 0.0;
    if (i < n) { xi = pos_x[i]; yi = pos_y[i]; zi = pos_z[i]; qi = charge[i]; }
    double w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0;
    for (int tile = 0; tile * blockDim.x < n; tile++) {
        int jl = tile * blockDim.x + threadIdx.x;
        if (jl < n) { s_x[threadIdx.x] = pos_x[jl]; s_y[threadIdx.x] = pos_y[jl]; s_z[threadIdx.x] = pos_z[jl]; s_q[threadIdx.x] = charge[jl]; }
        __syncthreads();
        int tend = min((int)blockDim.x, n - tile * (int)blockDim.x);
        for (int k = 0; k < tend; k++) {
            int j = tile * blockDim.x + k;
            if (j == i) continue;
            double dx = md_min_image(xi - s_x[k], L);
            double dy = md_min_image(yi - s_y[k], L);
            double dz = md_min_image(zi - s_z[k], Lz);
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= rc2 || r2 == 0.0) continue;
            double f = md_ewald_real_factor(r2, rmin2, alpha, gamma * qi * s_q[k]);
            w0 += f * dx * dx; w1 += f * dy * dy; w2 += f * dz * dz;
            w3 += f * dx * dy; w4 += f * dx * dz; w5 += f * dy * dz;
        }
        __syncthreads();
    }
    if (i < n) {
        double *v = vir + 6 * (size_t)i;
        v[0] = 0.5 * w0; v[1] = 0.5 * w1; v[2] = 0.5 * w2; v[3] = 0.5 * w3; v[4] = 0.5 * w4; v[5] = 0.5 * w5;
    }
}

/* Structure factor: block b handles k vectors b, b + gridDim.x, ...; the
 * threads stride over particles and the block reduces in shared memory.
 * Fixed reduction order -> deterministic result. */
__global__ void ewald_sk_kernel(const double * __restrict__ pos_x,
                                const double * __restrict__ pos_y,
                                const double * __restrict__ pos_z,
                                const double * __restrict__ charge, int n,
                                const double * __restrict__ kx,
                                const double * __restrict__ ky,
                                const double * __restrict__ kz, int nk,
                                double * __restrict__ sre, double * __restrict__ sim)
{
    __shared__ double r_re[SK_THREADS], r_im[SK_THREADS];
    for (int k = blockIdx.x; k < nk; k += gridDim.x) {
        double a = kx[k], b = ky[k], c = kz[k];
        double cre = 0.0, cim = 0.0;
        for (int i = threadIdx.x; i < n; i += SK_THREADS) {
            double s, co;
            sincos(a * pos_x[i] + b * pos_y[i] + c * pos_z[i], &s, &co);
            cre += charge[i] * co;
            cim += charge[i] * s;
        }
        r_re[threadIdx.x] = cre; r_im[threadIdx.x] = cim;
        __syncthreads();
        for (int w = SK_THREADS / 2; w > 0; w >>= 1) {
            if (threadIdx.x < w) { r_re[threadIdx.x] += r_re[threadIdx.x + w]; r_im[threadIdx.x] += r_im[threadIdx.x + w]; }
            __syncthreads();
        }
        if (threadIdx.x == 0) { sre[k] = r_re[0]; sim[k] = r_im[0]; }
        __syncthreads();
    }
}

/* k-space force, ADDED to frc. One thread per particle; the k table
 * (k, gamma*kfac*Re S, gamma*kfac*Im S) is staged through shared memory.
 *   F_i += sum_k gamma kfac_k Z_i (sin(k.r_i) Re S_k - cos(k.r_i) Im S_k) k
 * (kfac includes the factor 2 of the half-space sum), as in ewald_compute. */
__global__ void ewald_kforce_kernel(const double * __restrict__ pos_x,
                                    const double * __restrict__ pos_y,
                                    const double * __restrict__ pos_z,
                                    const double * __restrict__ charge,
                                    double * __restrict__ frc_x,
                                    double * __restrict__ frc_y,
                                    double * __restrict__ frc_z, int n,
                                    const double * __restrict__ kx,
                                    const double * __restrict__ ky,
                                    const double * __restrict__ kz,
                                    const double * __restrict__ kfac,
                                    const double * __restrict__ sre,
                                    const double * __restrict__ sim,
                                    int nk, double gamma)
{
    extern __shared__ double sh[];
    double *s_kx = sh, *s_ky = sh + blockDim.x, *s_kz = sh + 2 * blockDim.x;
    double *s_a = sh + 3 * blockDim.x, *s_b = sh + 4 * blockDim.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double xi = 0.0, yi = 0.0, zi = 0.0, qi = 0.0;
    if (i < n) { xi = pos_x[i]; yi = pos_y[i]; zi = pos_z[i]; qi = charge[i]; }
    double fx = 0.0, fy = 0.0, fz = 0.0;
    for (int t = 0; t * blockDim.x < nk; t++) {
        int kl = t * blockDim.x + threadIdx.x;
        if (kl < nk) {
            double w = gamma * kfac[kl];
            s_kx[threadIdx.x] = kx[kl]; s_ky[threadIdx.x] = ky[kl]; s_kz[threadIdx.x] = kz[kl];
            s_a[threadIdx.x] = w * sre[kl]; s_b[threadIdx.x] = w * sim[kl];
        }
        __syncthreads();
        int tend = min((int)blockDim.x, nk - t * (int)blockDim.x);
        for (int k = 0; k < tend; k++) {
            double s, c;
            sincos(s_kx[k] * xi + s_ky[k] * yi + s_kz[k] * zi, &s, &c);
            double gk = qi * (s * s_a[k] - c * s_b[k]);
            fx += gk * s_kx[k]; fy += gk * s_ky[k]; fz += gk * s_kz[k];
        }
        __syncthreads();
    }
    if (i < n) { frc_x[i] += fx; frc_y[i] += fy; frc_z[i] += fz; }
}

/* -------------------------------------------------------------- host side */

extern "C" int gpu_ewald_active(void) { return g.on && !g.diag_only; }
extern "C" int gpu_ewald_ready(void) { return g.on; }

/* md-sim-40: the self and background terms use the charge sums; species_energy
 * masks the charges, so the sums must follow (gpu_set_charges) */
extern "C" void gpu_ewald_set_charge_sums(const double *charge, int n)
{
    g.q2sum = 0.0; g.qsum = 0.0;
    for (int i = 0; i < n; i++) { g.q2sum += charge[i] * charge[i]; g.qsum += charge[i]; }
}

extern "C" int gpu_ewald_init(const EwaldCtx *e, const double *charge, int n)
{
    gpu_ewald_free();
    g.nk = e->nk; g.L = e->L; g.Lz = e->Lz; g.alpha = e->alpha; g.rc2 = e->rc2; g.V = e->V;
    g.kappa = e->kappa;   /* md-sim-71: kfac already holds the Yukawa factors (ewald_set_kappa) */
    g.q2sum = 0.0; g.qsum = 0.0;
    for (int i = 0; i < n; i++) { g.q2sum += charge[i] * charge[i]; g.qsum += charge[i]; }
    size_t b = (size_t)g.nk * sizeof(double);
    CK(cudaMalloc(&g.d_kx, b)); CK(cudaMalloc(&g.d_ky, b)); CK(cudaMalloc(&g.d_kz, b));
    CK(cudaMalloc(&g.d_kfac, b)); CK(cudaMalloc(&g.d_sre, b)); CK(cudaMalloc(&g.d_sim, b));
    CK(cudaMemcpy(g.d_kx, e->kx, b, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g.d_ky, e->ky, b, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g.d_kz, e->kz, b, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g.d_kfac, e->kfac, b, cudaMemcpyHostToDevice));
    g.h_kfac = (double *)malloc(b); g.h_sre = (double *)malloc(b); g.h_sim = (double *)malloc(b);
    if (!g.h_kfac || !g.h_sre || !g.h_sim) { fprintf(stderr, "gpu_ewald_init: host allocation failed\n"); return -1; }
    for (int k = 0; k < g.nk; k++) g.h_kfac[k] = e->kfac[k];
    g.h_kx = (double *)malloc(b); g.h_ky = (double *)malloc(b); g.h_kz = (double *)malloc(b);
    if (!g.h_kx || !g.h_ky || !g.h_kz) { fprintf(stderr, "gpu_ewald_init: host allocation failed\n"); return -1; }
    for (int k = 0; k < g.nk; k++) { g.h_kx[k] = e->kx[k]; g.h_ky[k] = e->ky[k]; g.h_kz[k] = e->kz[k]; }
    g.on = 1;
    return 0;
}

/* md-sim-47: the same tables, but the force/potential path stays with FMM */
extern "C" int gpu_ewald_init_diag(const EwaldCtx *e, const double *charge, int n)
{
    if (gpu_ewald_init(e, charge, n) != 0) return -1;
    g.diag_only = 1;
    return 0;
}

extern "C" void gpu_ewald_free(void)
{
    if (g.d_kx) { cudaFree(g.d_kx); cudaFree(g.d_ky); cudaFree(g.d_kz); cudaFree(g.d_kfac); cudaFree(g.d_sre); cudaFree(g.d_sim); }
    if (g.d_vir) cudaFree(g.d_vir);
    if (g.d_sre_sp) { cudaFree(g.d_sre_sp); cudaFree(g.d_sim_sp); }   /* md-sim-79 */
    free(g.h_sre_sp); free(g.h_sim_sp);
    free(g.h_kfac); free(g.h_sre); free(g.h_sim); free(g.h_vir); free(g.h_kx); free(g.h_ky); free(g.h_kz);
    GpuEwald z = {0};
    g = z;
}

static int launch_sk(GpuCtx *ctx)
{
    int grid = g.nk < 65535 ? g.nk : 65535;
    ewald_sk_kernel<<<grid, SK_THREADS>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z, ctx->d_charge, ctx->n,
                                          g.d_kx, g.d_ky, g.d_kz, g.nk, g.d_sre, g.d_sim);
    CK(cudaGetLastError());
    return 0;
}

extern "C" int gpu_ewald_forces(GpuCtx *ctx, double rmin2, double gamma)
{
    if (md_rmin2_attract_sync() != 0) return -1;   /* md-sim-82 */
    int block = ctx->block_size, grid = (ctx->n + block - 1) / block;
    if (gpu_pair_precision() == 1) {
        if (gpu_make_fixed_box(ctx, g.L, g.Lz) != 0) return -1;
        if (g.kappa > 0.0)
            ewald_real_kernel_mixed<1><<<grid, block, 4 * (size_t)block * sizeof(double)>>>(
                ctx->d_fix, ctx->d_charge, ctx->d_frc_x, ctx->d_frc_y, ctx->d_frc_z, ctx->n,
                (float)(g.L * MD_TWO_POW_M64), (float)(g.Lz * MD_TWO_POW_M64), (float)g.rc2, (float)rmin2, (float)(1.0 / rmin2),
                (float)g.alpha, (float)gamma, (float)g.kappa);
        else
            ewald_real_kernel_mixed<0><<<grid, block, 4 * (size_t)block * sizeof(double)>>>(
                ctx->d_fix, ctx->d_charge, ctx->d_frc_x, ctx->d_frc_y, ctx->d_frc_z, ctx->n,
                (float)(g.L * MD_TWO_POW_M64), (float)(g.Lz * MD_TWO_POW_M64), (float)g.rc2, (float)rmin2, (float)(1.0 / rmin2),
                (float)g.alpha, (float)gamma, 0.0f);
    } else {
        if (g.kappa > 0.0)
            ewald_real_kernel<1><<<grid, block, 4 * (size_t)block * sizeof(double)>>>(
                ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z, ctx->d_charge,
                ctx->d_frc_x, ctx->d_frc_y, ctx->d_frc_z, ctx->n, g.L, g.Lz, g.rc2, rmin2, g.alpha, gamma, g.kappa);
        else
            ewald_real_kernel<0><<<grid, block, 4 * (size_t)block * sizeof(double)>>>(
                ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z, ctx->d_charge,
                ctx->d_frc_x, ctx->d_frc_y, ctx->d_frc_z, ctx->n, g.L, g.Lz, g.rc2, rmin2, g.alpha, gamma, 0.0);
    }
    CK(cudaGetLastError());
    if (launch_sk(ctx) != 0) return -1;
    ewald_kforce_kernel<<<grid, block, 5 * (size_t)block * sizeof(double)>>>(
        ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z, ctx->d_charge,
        ctx->d_frc_x, ctx->d_frc_y, ctx->d_frc_z, ctx->n,
        g.d_kx, g.d_ky, g.d_kz, g.d_kfac, g.d_sre, g.d_sim, g.nk, gamma);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());   /* errors surface on the step that caused them */
    return 0;
}

extern "C" int gpu_ewald_potential(GpuCtx *ctx, double rmin2, double gamma, double *pe_out)
{
    if (md_rmin2_attract_sync() != 0) return -1;   /* md-sim-82 */
    int block = ctx->block_size, grid = (ctx->n + block - 1) / block;
    if (g.kappa > 0.0)
        ewald_real_pot_kernel<1><<<grid, block, 4 * (size_t)block * sizeof(double)>>>(
            ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z, ctx->d_charge, ctx->d_pe,
            ctx->n, g.L, g.Lz, g.rc2, rmin2, g.alpha, gamma, g.kappa);
    else
        ewald_real_pot_kernel<0><<<grid, block, 4 * (size_t)block * sizeof(double)>>>(
            ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z, ctx->d_charge, ctx->d_pe,
            ctx->n, g.L, g.Lz, g.rc2, rmin2, g.alpha, gamma, 0.0);
    CK(cudaGetLastError());
    if (launch_sk(ctx) != 0) return -1;
    size_t b = (size_t)g.nk * sizeof(double);
    CK(cudaMemcpy(ctx->h_buf_x, ctx->d_pe, (size_t)ctx->n * sizeof(double), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g.h_sre, g.d_sre, b, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g.h_sim, g.d_sim, b, cudaMemcpyDeviceToHost));
    double e_real = 0.0, e_k = 0.0;
    for (int i = 0; i < ctx->n; i++) e_real += ctx->h_buf_x[i];
    for (int k = 0; k < g.nk; k++) e_k += 0.5 * gamma * g.h_kfac[k] * (g.h_sre[k] * g.h_sre[k] + g.h_sim[k] * g.h_sim[k]);
    double e_self = -gamma * g.alpha / sqrt(M_PI) * g.q2sum;
    double e_bg = -gamma * M_PI * g.qsum * g.qsum / (2.0 * g.V * g.alpha * g.alpha);
    if (g.kappa > 0.0) {   /* md-sim-71: as ewald_compute */
        e_self = gamma * g.q2sum * md_yukawa_self(g.alpha, g.kappa);
        e_bg = gamma * g.qsum * g.qsum * md_yukawa_k0_background(g.alpha, g.kappa, g.V);
    }
    *pe_out = e_real + e_k + e_self + e_bg;
    return 0;
}

/* md-sim-79: species_energy in one pass (include/gpu_force.h gpu_potential_species): real space split by
 * the partner's species, S_t(k) per species, and the constant terms per species:
 *   k space  u_st += (s == t ? 1 : 2) 1/2 gamma sum_k kfac_k (Re S_s Re S_t + Im S_s Im S_t)
 *   self     u_ss += self term of sum_{i of s} Z_i^2
 *   background u_st += (s == t ? 1 : 2) x the background term with Q^2 -> Q_s Q_t
 * (the same split the masked calls give). Buffers on the first call (nk is fixed for the run). */
extern "C" int gpu_species_reduce(GpuCtx *ctx, double *A);
extern "C" int gpu_ewald_potential_species(GpuCtx *ctx, double rmin2, double gamma, double *ust, double *pe_out)
{
    const int ns = ctx->sp_ns, n = ctx->n;
    if (ns < 2 || ns > 4 || !ctx->d_sp) return 1;
    if (md_rmin2_attract_sync() != 0) return -1;   /* md-sim-82 */
    if (g.nsp != ns) {
        if (g.d_sre_sp) { cudaFree(g.d_sre_sp); cudaFree(g.d_sim_sp); }
        free(g.h_sre_sp); free(g.h_sim_sp);
        size_t b = (size_t)ns * g.nk * sizeof(double);
        CK(cudaMalloc(&g.d_sre_sp, b)); CK(cudaMalloc(&g.d_sim_sp, b));
        g.h_sre_sp = (double *)malloc(b); g.h_sim_sp = (double *)malloc(b);
        if (!g.h_sre_sp || !g.h_sim_sp) { fprintf(stderr, "gpu_ewald_potential_species: host allocation failed\n"); return -1; }
        g.nsp = ns;
    }
    int block = ctx->block_size, grid = (n + block - 1) / block;
    size_t shmem = 4 * (size_t)block * sizeof(double) + (size_t)block * sizeof(int);
#define RPS(Y, S) ewald_real_pot_species_kernel<Y, S><<<grid, block, shmem>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z, \
        ctx->d_charge, ctx->d_sp, ctx->d_pe_sp, n, g.L, g.Lz, g.rc2, rmin2, g.alpha, gamma, g.kappa)
    if (g.kappa > 0.0) { if (ns == 2) RPS(1, 2); else if (ns == 3) RPS(1, 3); else RPS(1, 4); }
    else               { if (ns == 2) RPS(0, 2); else if (ns == 3) RPS(0, 3); else RPS(0, 4); }
#undef RPS
    CK(cudaGetLastError());
    int kgrid = g.nk < 65535 ? g.nk : 65535;
#define SKS(S) ewald_sk_species_kernel<S><<<kgrid, SK_THREADS>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z, ctx->d_charge, \
        ctx->d_sp, n, g.d_kx, g.d_ky, g.d_kz, g.nk, g.d_sre_sp, g.d_sim_sp)
    if (ns == 2) SKS(2); else if (ns == 3) SKS(3); else SKS(4);
#undef SKS
    CK(cudaGetLastError());
    double A[16];
    if (gpu_species_reduce(ctx, A) != 0) return -1;
    size_t b = (size_t)ns * g.nk * sizeof(double);
    CK(cudaMemcpy(g.h_sre_sp, g.d_sre_sp, b, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g.h_sim_sp, g.d_sim_sp, b, cudaMemcpyDeviceToHost));
    double tot = 0.0;
    for (int s = 0; s < ns; s++)
        for (int t = s; t < ns; t++) {
            const double w = (s == t) ? 1.0 : 2.0;
            double u = (s == t) ? A[s * ns + s] : A[s * ns + t] + A[t * ns + s];
            const double *rs = g.h_sre_sp + (size_t)s * g.nk, *is = g.h_sim_sp + (size_t)s * g.nk;
            const double *rt = g.h_sre_sp + (size_t)t * g.nk, *it = g.h_sim_sp + (size_t)t * g.nk;
            double ek = 0.0;
            for (int k = 0; k < g.nk; k++) ek += 0.5 * gamma * g.h_kfac[k] * (rs[k] * rt[k] + is[k] * it[k]);
            u += w * ek;
            const double qq = ctx->sp_q[s] * ctx->sp_q[t];
            if (g.kappa > 0.0) {   /* as gpu_ewald_potential (md-sim-71) */
                if (s == t) u += gamma * ctx->sp_q2[s] * md_yukawa_self(g.alpha, g.kappa);
                u += w * gamma * qq * md_yukawa_k0_background(g.alpha, g.kappa, g.V);
            } else {
                if (s == t) u += -gamma * g.alpha / sqrt(M_PI) * ctx->sp_q2[s];
                u += w * (-gamma * M_PI * qq / (2.0 * g.V * g.alpha * g.alpha));
            }
            ust[s * ns + t] = u;
            tot += u;
        }
    *pe_out = tot;
    return 0;
}

/* md-sim-47: virial tensor W[6] (xx, yy, zz, xy, xz, yz) of the current device positions,
 * as ewald_virial on the host: real space on the device (FP64, per particle, summed on the host
 * in index order -> deterministic), k space from S(k) on the host, background E_bg delta_ab. */
extern "C" int gpu_ewald_virial(GpuCtx *ctx, double rmin2, double gamma, double W[6])
{
    if (!g.on) { fprintf(stderr, "gpu_ewald_virial: Ewald tables not initialised\n"); return -1; }
    if (g.kappa > 0.0) { fprintf(stderr, "gpu_ewald_virial: not implemented for the Yukawa pair\n"); return -1; }
    if (md_rmin2_attract_sync() != 0) return -1;   /* md-sim-82 */
    int n = ctx->n, block = ctx->block_size, grid = (n + block - 1) / block;
    if (g.nvir != n) {
        if (g.d_vir) cudaFree(g.d_vir);
        free(g.h_vir);
        g.d_vir = NULL; g.h_vir = NULL; g.nvir = 0;
        CK(cudaMalloc(&g.d_vir, 6 * (size_t)n * sizeof(double)));
        g.h_vir = (double *)malloc(6 * (size_t)n * sizeof(double));
        if (!g.h_vir) { fprintf(stderr, "gpu_ewald_virial: host allocation failed\n"); return -1; }
        g.nvir = n;
    }
    ewald_real_vir_kernel<<<grid, block, 4 * (size_t)block * sizeof(double)>>>(
        ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z, ctx->d_charge, g.d_vir,
        n, g.L, g.Lz, g.rc2, rmin2, g.alpha, gamma);
    CK(cudaGetLastError());
    if (launch_sk(ctx) != 0) return -1;
    size_t b = (size_t)g.nk * sizeof(double);
    CK(cudaMemcpy(g.h_vir, g.d_vir, 6 * (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g.h_sre, g.d_sre, b, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g.h_sim, g.d_sim, b, cudaMemcpyDeviceToHost));
    double w[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 0; i < n; i++)
        for (int c = 0; c < 6; c++) w[c] += g.h_vir[6 * (size_t)i + c];
    for (int k = 0; k < g.nk; k++) {
        double ek = 0.5 * gamma * g.h_kfac[k] * (g.h_sre[k] * g.h_sre[k] + g.h_sim[k] * g.h_sim[k]);
        double kx = g.h_kx[k], ky = g.h_ky[k], kz = g.h_kz[k], k2 = kx * kx + ky * ky + kz * kz;
        double c2 = 2.0 * (1.0 / k2 + 1.0 / (4.0 * g.alpha * g.alpha));
        w[0] += ek * (1.0 - c2 * kx * kx); w[1] += ek * (1.0 - c2 * ky * ky); w[2] += ek * (1.0 - c2 * kz * kz);
        w[3] -= ek * c2 * kx * ky;         w[4] -= ek * c2 * kx * kz;         w[5] -= ek * c2 * ky * kz;
    }
    double e_bg = -gamma * M_PI * g.qsum * g.qsum / (2.0 * g.V * g.alpha * g.alpha);
    for (int c = 0; c < 3; c++) w[c] += e_bg;
    for (int c = 0; c < 6; c++) W[c] = w[c];
    return 0;
}
