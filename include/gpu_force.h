#ifndef GPU_FORCE_H
#define GPU_FORCE_H

#include "gpu_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Computes forces for the state currently resident on the device,
 * writing into ctx->d_frc_*. Allocates nothing; all buffers come from
 * the persistent GpuCtx. Returns 0 on success. */
int gpu_compute_forces(GpuCtx *ctx, double box_length,
                        double rmin2, double rmax2, double gamma);

/* Total potential energy of the device-resident state, using the SAME
 * shifted soft-core potential as compute_potential_energy_cpu (V - V(rmax)),
 * so energy-health numbers from the two backends are directly comparable.
 *
 * Each thread sums its particle's potential over every OTHER particle and
 * stores half of it, so the total over all particles counts each pair once.
 * The per-particle values are summed on the host in double precision.
 *
 * This exists so the GPU path can report energy without an O(N^2) pass on
 * the CPU at every output step -- at N = 65536 that would cost more than the
 * whole GPU step. Allocates nothing. Returns 0 on success. */
/* force_method=images: number of image shells to sum (0 = minimum image).
 * Set once before the run; md_image_shells() computes it from rmax and L. */
void gpu_set_image_shells(int nimg);

/* pair_precision: 0 = fp64 (default), 1 = mixed (include/force_mixed.h).
 * Applies to the all-pairs force kernel and the Ewald real-space kernel;
 * the potential (diagnostic) kernels always run in FP64. Ignored with
 * explicit images. Set once before the run. */
void gpu_set_pair_precision(int mode);
/* md-sim-71: Yukawa pair exp(-kappa r)/r for the all-pairs kernels (kappa in code units; 0 = Coulomb) */
void gpu_force_set_yukawa(double kappa);
int  gpu_pair_precision(void);

/* Rebuilds ctx->d_fix from the device positions (used by the mixed kernels). */
int  gpu_make_fixed(GpuCtx *ctx, double box_length);
int  gpu_make_fixed_box(GpuCtx *ctx, double box_length, double box_lz);   /* md-sim-84 */

int gpu_compute_potential(GpuCtx *ctx, double box_length,
                           double rmin2, double rmax2, double gamma,
                           double *pe_out);
/* md-sim-79: species_energy u_st (ust[s ns + t], s <= t) and their sum in one FP64 pass over the pairs
 * (one GPU, all-pairs minimum image or Ewald; after gpu_species_setup). 0 done, 1 not available
 * (FMM, explicit images, gpu_count > 1: use the masked calls), -1 error. */
int gpu_potential_species(GpuCtx *ctx, double box_length, double rmin2, double rmax2,
                          double gamma, double *ust, double *pe_out);

#ifdef __cplusplus
}
#endif

#endif /* GPU_FORCE_H */
