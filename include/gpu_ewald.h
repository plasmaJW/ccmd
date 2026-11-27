#ifndef GPU_EWALD_H
#define GPU_EWALD_H

#include "gpu_ctx.h"
#include "ewald.h"

#ifdef __cplusplus
extern "C" {
#endif

/* GPU Ewald (force_method=ewald, backend=gpu).
 *
 * Same problem and same parameters as the CPU solver (src/ewald.c): the
 * EwaldCtx built by ewald_init on the host supplies alpha, rc and the k
 * vectors with their prefactors, so the CPU and GPU sums differ only in
 * summation order.
 *
 *   real space : tiled all-pairs kernel (as force_kernel), minimum image,
 *                md_ewald_real_factor for r < rc. With rc = L/2 (the GPU
 *                default, see run_gpu) every pair is visited anyway, so the
 *                cost is that of the all-pairs kernel plus an erfc/exp per pair.
 *   k space    : (1) structure factor S(k) = sum_j Z_j exp(i k.r_j): one block
 *                    per k vector, block reduction (deterministic, no atomics);
 *                (2) force: one thread per particle, loop over k vectors staged
 *                    through shared memory.
 *                With rc = L/2 the number of k vectors does not grow with N
 *                (nmax ~ s^2/pi), about 1.4e3 at tol 1e-6, so k space costs
 *                ~ N * nk and is small next to the N^2 real-space part.
 *   energy     : real-space per-particle sum on the device, k-space energy
 *                from S(k) on the host, plus the constant self and background
 *                terms -- the same total as ewald_compute.
 *
 * Multi-GPU (later): S(k) partial sums per device + an allreduce of 2*nk
 * doubles; the real-space and force kernels split over particles. */

/* Uploads the k-vector table of e and allocates the S(k) buffers.
 * Call once, after gpu_ctx_init. Activates the Ewald path inside
 * gpu_compute_forces / gpu_compute_potential. Returns 0 on success. */
int  gpu_ewald_init(const EwaldCtx *e, const double *charge, int n);
void gpu_ewald_free(void);
int  gpu_ewald_active(void);
void gpu_ewald_set_charge_sums(const double *charge, int n);   /* md-sim-40 */

/* md-sim-47 (stress=on): tables for the virial only; gpu_ewald_active() stays 0 so
 * the forces and the energy keep coming from FMM. gpu_ewald_ready() = tables exist. */
int  gpu_ewald_init_diag(const EwaldCtx *e, const double *charge, int n);
int  gpu_ewald_ready(void);
/* virial tensor W[6] = (xx, yy, zz, xy, xz, yz) of the device positions (FP64; as ewald_virial) */
int  gpu_ewald_virial(GpuCtx *ctx, double rmin2, double gamma, double W[6]);

/* Called by gpu_compute_forces / gpu_compute_potential when active. */
int  gpu_ewald_forces(GpuCtx *ctx, double rmin2, double gamma);
int  gpu_ewald_potential(GpuCtx *ctx, double rmin2, double gamma, double *pe_out);

#ifdef __cplusplus
}
#endif

#endif /* GPU_EWALD_H */
