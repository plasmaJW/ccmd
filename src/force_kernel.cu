#include <stdio.h>
#include <cuda_runtime.h>
#include "gpu_ctx.h"
#include "gpu_force.h"
#include "force_core.h"   /* the SAME math the CPU path uses */
#include "gpu_ewald.h"
#include "gpu_fmm.h"   /* force_method=ewald dispatches to src/ewald_gpu.cu */
#include "force_mixed.h" /* pair_precision=mixed */
#include "gpu_multi.h"   /* md-sim-55: gpu_count > 1 */

/* 0 = fp64 (default), 1 = mixed. Set once before the run. */
static int g_pair_precision = 0;
extern "C" void gpu_set_pair_precision(int mode) { g_pair_precision = mode; }
extern "C" int  gpu_pair_precision(void) { return g_pair_precision; }

/* 0 = minimum image (default); > 0 = explicit image shells (force_method=images) */
static int g_image_shells = 0;
/* md-sim-71: Yukawa pair (docs/YUKAWA.txt). The kernels are templates on YUK: YUK = 0 is the Coulomb code
 * exactly as before (the Yukawa branch is not compiled into it). */
static double g_kappa = 0.0;
extern "C" void gpu_force_set_yukawa(double kappa) { g_kappa = kappa > 0.0 ? kappa : 0.0; }
extern "C" void gpu_set_image_shells(int nimg) { g_image_shells = nimg; }

/* Tiled all-pairs force kernel.
 *
 * Thread i owns particle i and accumulates its total force. The inner
 * loop walks the other particles in tiles of blockDim.x that are staged
 * through shared memory: each thread loads one particle into shared
 * memory, the block synchronizes, and then every thread in the block
 * reads all of that tile from shared memory instead of from global.
 * That turns O(N) global reads per thread into O(N/blockDim) and is the
 * standard structure for an N-body kernel.
 *
 * NOTE ON NEWTON'S THIRD LAW: unlike compute_forces_cpu, this kernel
 * computes every ordered pair (i,j) rather than each unordered pair
 * once. That doubles the arithmetic, and it is deliberate: the
 * third-law optimization requires writing a force contribution to
 * particle j from the thread that owns i, which across thousands of
 * concurrent threads means atomics or a scatter-reduce. On a GPU the
 * extra flops are far cheaper than the contention, and this way each
 * thread writes only its own output, so the kernel is race-free by
 * construction.
 *
 * A consequence worth stating: the GPU result will not be bitwise equal
 * to the CPU result, because the pair sums are accumulated in a
 * different order and floating-point addition is not associative. The
 * comparison test therefore checks a relative tolerance, not equality.
 */
template <int YUK>
__global__ void force_kernel(const double * __restrict__ pos_x,
                              const double * __restrict__ pos_y,
                              const double * __restrict__ pos_z,
                              const double * __restrict__ charge,
                              double * __restrict__ frc_x,
                              double * __restrict__ frc_y,
                              double * __restrict__ frc_z,
                              int n, double box_length,
                              double rmin2, double rmax2, double gamma, int nimg,
                              int i0, int i1, double kappa)
{
    extern __shared__ double shared[];
    double *s_x = shared;
    double *s_y = shared + blockDim.x;
    double *s_z = shared + 2 * blockDim.x;
    double *s_q = shared + 3 * blockDim.x;

    /* md-sim-55: this launch computes the forces on particles [i0, i1) only
     * (the whole system: i0 = 0, i1 = n); the partners j are always all n
     * particles, tiled the same way, so the sum for particle i is the same
     * whichever launch (GPU) computes it. i0 is a multiple of blockDim.x. */
    int i = i0 + blockIdx.x * blockDim.x + threadIdx.x;

    /* Threads with i >= i1 must still participate in the tile loads and
     * __syncthreads() below -- letting them return early would deadlock
     * the block at the barrier. They simply compute a force nobody
     * stores. */
    double xi = 0.0, yi = 0.0, zi = 0.0, qi = 0.0;
    if (i < i1) {
        xi = pos_x[i];
        yi = pos_y[i];
        zi = pos_z[i];
        qi = charge[i];
    }

    double fx = 0.0, fy = 0.0, fz = 0.0;

    for (int tile = 0; tile * blockDim.x < n; tile++) {
        int j_load = tile * blockDim.x + threadIdx.x;
        if (j_load < n) {
            s_x[threadIdx.x] = pos_x[j_load];
            s_y[threadIdx.x] = pos_y[j_load];
            s_z[threadIdx.x] = pos_z[j_load];
            s_q[threadIdx.x] = charge[j_load];
        }
        __syncthreads();

        int tile_end = n - tile * (int)blockDim.x;
        if (tile_end > (int)blockDim.x) {
            tile_end = blockDim.x;
        }

        for (int k = 0; k < tile_end; k++) {
            int j = tile * blockDim.x + k;
            if (j == i) {
                continue;   /* no self-interaction */
            }

            double dx = md_min_image(xi - s_x[k], box_length);
            double dy = md_min_image(yi - s_y[k], box_length);
            double dz = md_min_image(zi - s_z[k], box_length);

            if (nimg > 0) {   /* explicit images (uniform branch across the block) */
                md_images_force(dx, dy, dz, box_length, nimg, rmin2, rmax2,
                                gamma * qi * s_q[k], &fx, &fy, &fz);
                continue;
            }

            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > rmax2) {
                continue;   /* beyond interaction range */
            }

            double f = YUK ? md_yukawa_factor(r2, rmin2, kappa, gamma * qi * s_q[k])
                           : md_softcore_factor(r2, rmin2, gamma * qi * s_q[k]);
            fx += f * dx;
            fy += f * dy;
            fz += f * dz;
        }
        __syncthreads();
    }

    if (i < i1) {
        frc_x[i] = fx;
        frc_y[i] = fy;
        frc_z[i] = fz;
    }
}

/* ---- pair_precision = mixed ------------------------------------------------
 * FP64 positions -> 64-bit fixed point (ctx->d_fix), one thread per particle. */
__global__ void fix_kernel(const double * __restrict__ pos_x,
                           const double * __restrict__ pos_y,
                           const double * __restrict__ pos_z,
                           unsigned long long * __restrict__ fix, int n, double inv_box)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        fix[3 * i]     = md_fix64(pos_x[i], inv_box);
        fix[3 * i + 1] = md_fix64(pos_y[i], inv_box);
        fix[3 * i + 2] = md_fix64(pos_z[i], inv_box);
    }
}

/* md-sim-84: L x L x Lz box (box_aspect > 1): z is a fraction of Lz. Used by the GPU Ewald only. */
__global__ void fix_kernel_box(const double * __restrict__ pos_x,
                               const double * __restrict__ pos_y,
                               const double * __restrict__ pos_z,
                               unsigned long long * __restrict__ fix, int n, double inv_box, double inv_boxz)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        fix[3 * i]     = md_fix64(pos_x[i], inv_box);
        fix[3 * i + 1] = md_fix64(pos_y[i], inv_box);
        fix[3 * i + 2] = md_fix64(pos_z[i], inv_boxz);
    }
}

extern "C" int gpu_make_fixed_box(GpuCtx *ctx, double box_length, double box_lz)
{
    if (box_lz == box_length) return gpu_make_fixed(ctx, box_length);   /* cubic: the md-sim-83 kernel */
    int block = 256, grid = (ctx->n + block - 1) / block;
    fix_kernel_box<<<grid, block>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z, ctx->d_fix,
                                    ctx->n, 1.0 / box_length, 1.0 / box_lz);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "fix_kernel_box launch failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

extern "C" int gpu_make_fixed(GpuCtx *ctx, double box_length)
{
    int block = 256, grid = (ctx->n + block - 1) / block;
    fix_kernel<<<grid, block>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z, ctx->d_fix,
                                ctx->n, 1.0 / box_length);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "fix_kernel launch failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

/* Same tiling and the same physics as force_kernel (minimum image, rmax
 * cutoff, soft core), mixed-precision arithmetic as described in
 * include/force_mixed.h. Partial sums over one tile are FP32; each tile sum
 * is added to the FP64 accumulators. */
template <int YUK>
__global__ void force_kernel_mixed(const unsigned long long * __restrict__ fix,
                                   const double * __restrict__ charge,
                                   double * __restrict__ frc_x,
                                   double * __restrict__ frc_y,
                                   double * __restrict__ frc_z,
                                   int n, float scale, float rmin2, float inv_rmin2,
                                   float rmax2, float gamma, int i0, int i1, float kappa)
{
    extern __shared__ unsigned long long shf[];
    unsigned long long *s_x = shf, *s_y = shf + blockDim.x, *s_z = shf + 2 * blockDim.x;
    float *s_q = (float *)(shf + 3 * blockDim.x);

    int i = i0 + blockIdx.x * blockDim.x + threadIdx.x;   /* md-sim-55: targets [i0, i1), see force_kernel */
    unsigned long long xi = 0, yi = 0, zi = 0;
    float qi = 0.0f;
    if (i < i1) { xi = fix[3 * i]; yi = fix[3 * i + 1]; zi = fix[3 * i + 2]; qi = gamma * (float)charge[i]; }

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
            float dz = md_fixdiff_f(zi, s_z[k], scale);
            float r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > rmax2) continue;
            float f = YUK ? md_yukawa_factor_f(r2, rmin2, inv_rmin2, kappa, qi * s_q[k])
                          : md_softcore_factor_f(r2, rmin2, inv_rmin2, qi * s_q[k]);
            px += f * dx; py += f * dy; pz += f * dz;
        }
        fx += px; fy += py; fz += pz;
        __syncthreads();
    }
    if (i < i1) { frc_x[i] = fx; frc_y[i] = fy; frc_z[i] = fz; }
}

/* md-sim-55: the all-pairs force split over the GPUs of gpu_multi (replicated data, include/gpu_multi.h).
 * One host thread: copy the positions to the helpers, launch every GPU's kernel for its own
 * particle range (asynchronous), copy the helpers' forces back, wait. Bit-identical to one GPU. */
static int forces_multi(GpuCtx *ctx, double box_length, double rmin2, double rmax2, double gamma)
{
    const int G = gpu_multi_count(), n = ctx->n, block = ctx->block_size;
    const size_t shmem = 4 * (size_t)block * sizeof(double), bytes = (size_t)n * sizeof(double);
    const int mixed = (g_pair_precision == 1 && g_image_shells == 0);

    /* 1. positions to the helpers (a peer copy waits for the kernels queued on both devices) */
    if (mixed && gpu_make_fixed(ctx, box_length) != 0) return -1;
    for (int g = 1; g < G; g++) {
        const GpuPart *q = gpu_multi_part(g);
        if (mixed) {
            if (gpu_multi_push(g, q->fix, ctx->d_fix, 3 * (size_t)n * sizeof(unsigned long long)) != 0) return -1;
        } else {
            if (gpu_multi_push(g, q->pos_x, ctx->d_pos_x, bytes) != 0 ||
                gpu_multi_push(g, q->pos_y, ctx->d_pos_y, bytes) != 0 ||
                gpu_multi_push(g, q->pos_z, ctx->d_pos_z, bytes) != 0) return -1;
        }
    }
    /* 2. every GPU: forces on its own range. Helpers first, the primary last (it ends up current). */
    for (int g = G - 1; g >= 0; g--) {
        const GpuPart *q = gpu_multi_part(g);
        const int ni = q->i1 - q->i0, grid = (ni + block - 1) / block;
        if (gpu_multi_select(g) != 0) return -1;
        if (md_rmin2_attract_sync() != 0) return -1;   /* md-sim-82 */
        if (mixed) {
            if (g_kappa > 0.0)
                force_kernel_mixed<1><<<grid, block, shmem>>>(q->fix, q->charge, q->frc_x, q->frc_y, q->frc_z, n,
                                                            (float)(box_length * MD_TWO_POW_M64),
                                                            (float)rmin2, (float)(1.0 / rmin2),
                                                            (float)rmax2, (float)gamma, q->i0, q->i1, (float)g_kappa);
            else
                force_kernel_mixed<0><<<grid, block, shmem>>>(q->fix, q->charge, q->frc_x, q->frc_y, q->frc_z, n,
                                                            (float)(box_length * MD_TWO_POW_M64),
                                                            (float)rmin2, (float)(1.0 / rmin2),
                                                            (float)rmax2, (float)gamma, q->i0, q->i1, 0.0f);
        } else {
            if (g_kappa > 0.0)
                force_kernel<1><<<grid, block, shmem>>>(q->pos_x, q->pos_y, q->pos_z, q->charge,
                                                      q->frc_x, q->frc_y, q->frc_z,
                                                      n, box_length, rmin2, rmax2, gamma, g_image_shells,
                                                      q->i0, q->i1, g_kappa);
            else
                force_kernel<0><<<grid, block, shmem>>>(q->pos_x, q->pos_y, q->pos_z, q->charge,
                                                      q->frc_x, q->frc_y, q->frc_z,
                                                      n, box_length, rmin2, rmax2, gamma, g_image_shells,
                                                      q->i0, q->i1, 0.0);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "force_kernel launch failed on GPU %d: %s\n", g, cudaGetErrorString(err));
            gpu_multi_select(0);
            return -1;
        }
    }
    /* 3. the helpers' forces into the primary's arrays (waits for both kernels) */
    for (int g = 1; g < G; g++) {
        const GpuPart *q = gpu_multi_part(g);
        const size_t nb = (size_t)(q->i1 - q->i0) * sizeof(double);
        if (gpu_multi_pull(g, ctx->d_frc_x + q->i0, q->frc_x + q->i0, nb) != 0 ||
            gpu_multi_pull(g, ctx->d_frc_y + q->i0, q->frc_y + q->i0, nb) != 0 ||
            gpu_multi_pull(g, ctx->d_frc_z + q->i0, q->frc_z + q->i0, nb) != 0) return -1;
    }
    return gpu_multi_sync("force_kernel");
}

/* Launches the force kernel on the resident device state. Allocates
 * nothing -- all buffers come from the persistent GpuCtx. */
extern "C" int gpu_compute_forces(GpuCtx *ctx, double box_length,
                                   double rmin2, double rmax2, double gamma)
{
    if (gpu_ewald_active()) {
        return gpu_ewald_forces(ctx, rmin2, gamma);
    }
    if (gpu_fmm_active()) {
        return gpu_fmm_forces(ctx, rmin2, gamma);
    }
    if (gpu_multi_count() > 1) {   /* md-sim-55 */
        return forces_multi(ctx, box_length, rmin2, rmax2, gamma);
    }
    if (md_rmin2_attract_sync() != 0) return -1;   /* md-sim-82 */
    int block = ctx->block_size;
    int grid  = (ctx->n + block - 1) / block;
    size_t shmem = 4 * (size_t)block * sizeof(double);

    if (g_pair_precision == 1 && g_image_shells == 0) {
        if (gpu_make_fixed(ctx, box_length) != 0) return -1;
        if (g_kappa > 0.0)
            force_kernel_mixed<1><<<grid, block, shmem>>>(ctx->d_fix, ctx->d_charge,
                                                        ctx->d_frc_x, ctx->d_frc_y, ctx->d_frc_z, ctx->n,
                                                        (float)(box_length * MD_TWO_POW_M64),
                                                        (float)rmin2, (float)(1.0 / rmin2),
                                                        (float)rmax2, (float)gamma, 0, ctx->n, (float)g_kappa);
        else
            force_kernel_mixed<0><<<grid, block, shmem>>>(ctx->d_fix, ctx->d_charge,
                                                        ctx->d_frc_x, ctx->d_frc_y, ctx->d_frc_z, ctx->n,
                                                        (float)(box_length * MD_TWO_POW_M64),
                                                        (float)rmin2, (float)(1.0 / rmin2),
                                                        (float)rmax2, (float)gamma, 0, ctx->n, 0.0f);
    } else {
        if (g_kappa > 0.0)
            force_kernel<1><<<grid, block, shmem>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z,
                                                  ctx->d_charge,
                                                  ctx->d_frc_x, ctx->d_frc_y, ctx->d_frc_z,
                                                  ctx->n, box_length, rmin2, rmax2, gamma,
                                                  g_image_shells, 0, ctx->n, g_kappa);
        else
            force_kernel<0><<<grid, block, shmem>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z,
                                                  ctx->d_charge,
                                                  ctx->d_frc_x, ctx->d_frc_y, ctx->d_frc_z,
                                                  ctx->n, box_length, rmin2, rmax2, gamma,
                                                  g_image_shells, 0, ctx->n, 0.0);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "force_kernel launch failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "force_kernel execution failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

/* Per-particle potential, same tiling as force_kernel. Thread i sums
 * V(r_ij) over all j != i within the cutoff and stores HALF of it, so that
 * summing over i counts each pair exactly once. The shift inv_rmax is
 * 1/rmax, giving the continuous potential V - V(rmax) used everywhere else. */
template <int YUK>
__global__ void potential_kernel(const double * __restrict__ pos_x,
                                  const double * __restrict__ pos_y,
                                  const double * __restrict__ pos_z,
                                  const double * __restrict__ charge,
                                  double * __restrict__ pe,
                                  int n, double box_length,
                                  double rmin2, double rmax2, double gamma,
                                  double inv_rmax, int nimg, int i0, int i1, double kappa)
{
    extern __shared__ double shared[];
    double *s_x = shared;
    double *s_y = shared + blockDim.x;
    double *s_z = shared + 2 * blockDim.x;
    double *s_q = shared + 3 * blockDim.x;

    int i = i0 + blockIdx.x * blockDim.x + threadIdx.x;   /* md-sim-55: targets [i0, i1), see force_kernel */

    /* as in force_kernel: out-of-range threads still take part in the tile
     * loads and barriers, they just never store a result */
    double xi = 0.0, yi = 0.0, zi = 0.0, qi = 0.0;
    if (i < i1) {
        xi = pos_x[i];
        yi = pos_y[i];
        zi = pos_z[i];
        qi = charge[i];
    }

    double u = 0.0;

    for (int tile = 0; tile * blockDim.x < n; tile++) {
        int j_load = tile * blockDim.x + threadIdx.x;
        if (j_load < n) {
            s_x[threadIdx.x] = pos_x[j_load];
            s_y[threadIdx.x] = pos_y[j_load];
            s_z[threadIdx.x] = pos_z[j_load];
            s_q[threadIdx.x] = charge[j_load];
        }
        __syncthreads();

        int tile_end = n - tile * (int)blockDim.x;
        if (tile_end > (int)blockDim.x) {
            tile_end = blockDim.x;
        }

        for (int k = 0; k < tile_end; k++) {
            int j = tile * blockDim.x + k;
            if (j == i) {
                continue;
            }
            double dx = md_min_image(xi - s_x[k], box_length);
            double dy = md_min_image(yi - s_y[k], box_length);
            double dz = md_min_image(zi - s_z[k], box_length);
            double coeff = gamma * qi * s_q[k];
            if (nimg > 0) {
                u += md_images_potential(dx, dy, dz, box_length, nimg, rmin2, rmax2,
                                         coeff, coeff * inv_rmax);
                continue;
            }
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > rmax2) {
                continue;
            }
            if (YUK) u += md_yukawa_potential(r2, rmin2, kappa, coeff, coeff * exp(-kappa / inv_rmax) * inv_rmax);
            else     u += md_softcore_potential(r2, rmin2, coeff, coeff * inv_rmax);
        }
        __syncthreads();
    }

    if (i < i1) {
        pe[i] = 0.5 * u;
    }
}

/* md-sim-79: species_energy in one pass. As potential_kernel (minimum image, no explicit images), but
 * thread i keeps one FP64 sum per species of the partner j and stores half of each:
 * pe_sp[t n + i] = 1/2 sum_{j of species t} V(r_ij). The same pair function, so u_st is the masked
 * result up to the order of the additions. */
template <int YUK, int NS>
__global__ void potential_species_kernel(const double * __restrict__ pos_x,
                                         const double * __restrict__ pos_y,
                                         const double * __restrict__ pos_z,
                                         const double * __restrict__ charge,
                                         const int * __restrict__ sp,
                                         double * __restrict__ pe_sp,
                                         int n, double box_length,
                                         double rmin2, double rmax2, double gamma,
                                         double inv_rmax, double kappa)
{
    extern __shared__ double shared[];
    double *s_x = shared;
    double *s_y = shared + blockDim.x;
    double *s_z = shared + 2 * blockDim.x;
    double *s_q = shared + 3 * blockDim.x;
    int *s_t = (int *)(shared + 4 * blockDim.x);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double xi = 0.0, yi = 0.0, zi = 0.0, qi = 0.0;
    if (i < n) { xi = pos_x[i]; yi = pos_y[i]; zi = pos_z[i]; qi = charge[i]; }
    double u[NS];
#pragma unroll
    for (int t = 0; t < NS; t++) u[t] = 0.0;
    for (int tile = 0; tile * blockDim.x < n; tile++) {
        int jl = tile * blockDim.x + threadIdx.x;
        if (jl < n) {
            s_x[threadIdx.x] = pos_x[jl]; s_y[threadIdx.x] = pos_y[jl]; s_z[threadIdx.x] = pos_z[jl];
            s_q[threadIdx.x] = charge[jl]; s_t[threadIdx.x] = sp[jl];
        }
        __syncthreads();
        int tend = n - tile * (int)blockDim.x;
        if (tend > (int)blockDim.x) tend = blockDim.x;
        for (int k = 0; k < tend; k++) {
            int j = tile * blockDim.x + k;
            if (j == i) continue;
            double dx = md_min_image(xi - s_x[k], box_length);
            double dy = md_min_image(yi - s_y[k], box_length);
            double dz = md_min_image(zi - s_z[k], box_length);
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > rmax2) continue;
            double coeff = gamma * qi * s_q[k], v;
            if (YUK) v = md_yukawa_potential(r2, rmin2, kappa, coeff, coeff * exp(-kappa / inv_rmax) * inv_rmax);
            else     v = md_softcore_potential(r2, rmin2, coeff, coeff * inv_rmax);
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

template <int YUK>
static void launch_potential_species(GpuCtx *ctx, int grid, int block, size_t shmem, double box_length,
                                     double rmin2, double rmax2, double gamma, double inv_rmax)
{
    const double k = g_kappa;
    switch (ctx->sp_ns) {
    case 2: potential_species_kernel<YUK, 2><<<grid, block, shmem>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z,
                ctx->d_charge, ctx->d_sp, ctx->d_pe_sp, ctx->n, box_length, rmin2, rmax2, gamma, inv_rmax, k); break;
    case 3: potential_species_kernel<YUK, 3><<<grid, block, shmem>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z,
                ctx->d_charge, ctx->d_sp, ctx->d_pe_sp, ctx->n, box_length, rmin2, rmax2, gamma, inv_rmax, k); break;
    default: potential_species_kernel<YUK, 4><<<grid, block, shmem>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z,
                ctx->d_charge, ctx->d_sp, ctx->d_pe_sp, ctx->n, box_length, rmin2, rmax2, gamma, inv_rmax, k); break;
    }
}

/* md-sim-79: u_st (ust[s ns + t], s <= t, pairs counted once, constant terms included) and their sum
 * pe_out in one pass over the pairs, for one GPU with all-pairs (minimum image) or Ewald.
 * 0 = done; 1 = not available here (FMM, explicit images, gpu_count > 1, no gpu_species_setup):
 * the caller uses the masked calls; -1 = CUDA error. */
extern "C" int gpu_ewald_potential_species(GpuCtx *ctx, double rmin2, double gamma, double *ust, double *pe_out);
extern "C" int gpu_potential_species(GpuCtx *ctx, double box_length, double rmin2, double rmax2,
                                     double gamma, double *ust, double *pe_out)
{
    const int ns = ctx->sp_ns;
    if (ns < 2 || !ctx->d_sp) return 1;
    if (md_rmin2_attract_sync() != 0) return -1;   /* md-sim-82 */
    if (gpu_fmm_active() || gpu_multi_count() > 1) return 1;
    if (gpu_ewald_active()) return gpu_ewald_potential_species(ctx, rmin2, gamma, ust, pe_out);
    if (g_image_shells > 0) return 1;
    int block = ctx->block_size, grid = (ctx->n + block - 1) / block;
    size_t shmem = 4 * (size_t)block * sizeof(double) + (size_t)block * sizeof(int);
    double inv_rmax = 1.0 / sqrt(rmax2);
    if (g_kappa > 0.0) launch_potential_species<1>(ctx, grid, block, shmem, box_length, rmin2, rmax2, gamma, inv_rmax);
    else               launch_potential_species<0>(ctx, grid, block, shmem, box_length, rmin2, rmax2, gamma, inv_rmax);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "potential_species_kernel launch failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    double A[16];
    if (gpu_species_reduce(ctx, A) != 0) return -1;
    double bg = g_kappa > 0.0 ? md_yukawa_background(g_kappa, box_length * box_length * box_length) : 0.0;
    double tot = 0.0;
    for (int s = 0; s < ns; s++)
        for (int t = s; t < ns; t++) {
            double u = (s == t) ? A[s * ns + s] : A[s * ns + t] + A[t * ns + s];
            if (g_kappa > 0.0)   /* md-sim-71 background, split as gamma (sum_s Q_s)^2 bg */
                u += (s == t ? 1.0 : 2.0) * gamma * ctx->sp_q[s] * ctx->sp_q[t] * bg;
            ust[s * ns + t] = u;
            tot += u;
        }
    *pe_out = tot;
    return 0;
}

extern "C" int gpu_compute_potential(GpuCtx *ctx, double box_length,
                                      double rmin2, double rmax2, double gamma,
                                      double *pe_out)
{
    if (gpu_ewald_active()) {
        return gpu_ewald_potential(ctx, rmin2, gamma, pe_out);
    }
    if (gpu_fmm_active()) {
        return gpu_fmm_potential(ctx, rmin2, gamma, pe_out);
    }
    if (md_rmin2_attract_sync() != 0) return -1;   /* md-sim-82 */
    int block = ctx->block_size;
    int grid  = (ctx->n + block - 1) / block;
    size_t shmem = 4 * (size_t)block * sizeof(double);
    double inv_rmax = 1.0 / sqrt(rmax2);
    cudaError_t err;

    if (gpu_multi_count() > 1) {   /* md-sim-55: same split as forces_multi; pe[i] does not depend on the GPU */
        const int G = gpu_multi_count();
        const size_t bytes = (size_t)ctx->n * sizeof(double);
        for (int g = 1; g < G; g++) {
            const GpuPart *q = gpu_multi_part(g);
            if (gpu_multi_push(g, q->pos_x, ctx->d_pos_x, bytes) != 0 ||
                gpu_multi_push(g, q->pos_y, ctx->d_pos_y, bytes) != 0 ||
                gpu_multi_push(g, q->pos_z, ctx->d_pos_z, bytes) != 0) return -1;
        }
        for (int g = G - 1; g >= 0; g--) {
            const GpuPart *q = gpu_multi_part(g);
            if (gpu_multi_select(g) != 0) return -1;
            if (md_rmin2_attract_sync() != 0) return -1;   /* md-sim-82 */
            if (g_kappa > 0.0)
                potential_kernel<1><<<(q->i1 - q->i0 + block - 1) / block, block, shmem>>>(
                    q->pos_x, q->pos_y, q->pos_z, q->charge, q->pe,
                    ctx->n, box_length, rmin2, rmax2, gamma, inv_rmax, g_image_shells, q->i0, q->i1, g_kappa);
            else
                potential_kernel<0><<<(q->i1 - q->i0 + block - 1) / block, block, shmem>>>(
                    q->pos_x, q->pos_y, q->pos_z, q->charge, q->pe,
                    ctx->n, box_length, rmin2, rmax2, gamma, inv_rmax, g_image_shells, q->i0, q->i1, 0.0);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                fprintf(stderr, "potential_kernel launch failed on GPU %d: %s\n", g, cudaGetErrorString(err));
                gpu_multi_select(0);
                return -1;
            }
        }
        for (int g = 1; g < G; g++) {
            const GpuPart *q = gpu_multi_part(g);
            if (gpu_multi_pull(g, ctx->d_pe + q->i0, q->pe + q->i0,
                               (size_t)(q->i1 - q->i0) * sizeof(double)) != 0) return -1;
        }
        if (gpu_multi_sync("potential_kernel") != 0) return -1;
    } else {
        if (g_kappa > 0.0)
            potential_kernel<1><<<grid, block, shmem>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z,
                                                      ctx->d_charge, ctx->d_pe,
                                                      ctx->n, box_length, rmin2, rmax2, gamma,
                                                      inv_rmax, g_image_shells, 0, ctx->n, g_kappa);
        else
            potential_kernel<0><<<grid, block, shmem>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z,
                                                      ctx->d_charge, ctx->d_pe,
                                                      ctx->n, box_length, rmin2, rmax2, gamma,
                                                      inv_rmax, g_image_shells, 0, ctx->n, 0.0);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "potential_kernel launch failed: %s\n", cudaGetErrorString(err));
            return -1;
        }
    }

    /* reuse the persistent staging buffer -- no allocation here */
    err = cudaMemcpy(ctx->h_buf_x, ctx->d_pe, (size_t)ctx->n * sizeof(double),
                     cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "potential download failed: %s\n", cudaGetErrorString(err));
        return -1;
    }

    double total = 0.0;
    for (int i = 0; i < ctx->n; i++) {
        total += ctx->h_buf_x[i];
    }
    if (g_kappa > 0.0) {   /* md-sim-71: neutralizing background, from the charges now on the device (species masks) */
        err = cudaMemcpy(ctx->h_buf_y, ctx->d_charge, (size_t)ctx->n * sizeof(double), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { fprintf(stderr, "charge download failed: %s\n", cudaGetErrorString(err)); return -1; }
        double q = 0.0;
        for (int i = 0; i < ctx->n; i++) q += ctx->h_buf_y[i];
        total += gamma * q * q * md_yukawa_background(g_kappa, box_length * box_length * box_length);
    }
    *pe_out = total;
    return 0;
}
