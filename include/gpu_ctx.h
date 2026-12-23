#ifndef GPU_CTX_H
#define GPU_CTX_H

#include "particle.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Persistent device state for one GPU.
 *
 * Device arrays use SoA layout (separate x/y/z arrays) rather than the
 * host's array-of-Vec3. Consecutive threads then read consecutive
 * addresses from each array, which is what lets the hardware coalesce
 * loads; an array of 3-double structs would have each thread stride by
 * 24 bytes and waste most of every memory transaction.
 *
 * ALL allocation happens in gpu_ctx_init and all freeing in
 * gpu_ctx_free. Nothing in the timestep loop allocates -- repeated
 * cudaMalloc/cudaFree inside the loop was a measured bottleneck in the
 * previous codebase, and it is easy to reintroduce by accident, so the
 * rule is enforced structurally: the loop only ever sees an already
 * populated GpuCtx.
 */
typedef struct {
    int n;

    double *d_pos_x, *d_pos_y, *d_pos_z;
    double *d_vel_x, *d_vel_y, *d_vel_z;
    double *d_frc_x, *d_frc_y, *d_frc_z;
    double *d_mass, *d_charge;
    double *d_pe;      /* per-particle potential energy (half of its pair sum),
                        * filled by gpu_compute_potential */
    unsigned long long *d_fix;   /* [3n] 64-bit fixed-point positions (x,y,z
                                  * interleaved), rebuilt before each mixed-
                                  * precision force call; see force_mixed.h */

    /* host-side staging buffers, also allocated once, used to convert
     * between the host's AoS Vec3 arrays and the device's SoA layout */
    double *h_buf_x, *h_buf_y, *h_buf_z;

    int block_size;

    /* md-sim-79: species_energy in one pass over the pairs (gpu_species_setup, gpu_potential_species).
     * NULL / 0 until gpu_species_setup; species ids and charges do not change during a run. */
    int sp_ns;                 /* 2..4 when set up, else 0 */
    int *d_sp, *h_sp;          /* [n] species id */
    double *d_pe_sp, *h_pe_sp; /* [sp_ns n]: pe_sp[t n + i] = half of particle i's pair sum over species t */
    double sp_q[4], sp_q2[4];  /* sum Z and sum Z^2 per species (constant terms) */
    /* md-sim-83: copy of the stepping force while species_power computes masked forces (gpu_power_setup) */
    double *d_fsave_x, *d_fsave_y, *d_fsave_z;
} GpuCtx;

/* Allocates every device and staging buffer for n particles and uploads
 * the time-independent per-particle data (mass, charge). Returns 0 on
 * success, nonzero on failure (the CUDA error is printed). */
int  gpu_ctx_init(GpuCtx *ctx, const ParticleSystem *ps, int block_size);
/* md-sim-64: pick this MPI rank's device when several ranks share a node (before gpu_ctx_init) */
int  gpu_ctx_pick_device(int local_rank, int local_size, int gpu_count);
int  gpu_ctx_sync(GpuCtx *ctx);   /* md-sim-65: cudaDeviceSynchronize (step timer) */
/* md-sim-56: 1 = gpu_ctx_init does not print the "GPU: ..." line (benchmarks that init many times) */
void gpu_ctx_set_quiet(int quiet);

/* Frees everything gpu_ctx_init allocated. Safe on a zeroed ctx. */
void gpu_ctx_free(GpuCtx *ctx);

/* Host <-> device transfers for the state that changes each step.
 * These are for setup, validation and output -- not for every timestep;
 * a production loop keeps positions and velocities resident on the
 * device and only copies out when it actually writes diagnostics. */
int gpu_upload_state(GpuCtx *ctx, const ParticleSystem *ps);
int gpu_download_state(GpuCtx *ctx, ParticleSystem *ps);
int gpu_download_forces(GpuCtx *ctx, Vec3 *force);
int gpu_set_charges(GpuCtx *ctx, const double *charge);   /* md-sim-40, species_energy */
/* md-sim-79: buffers for the one-pass species_energy (2..4 species; once, before the loop) */
int gpu_species_setup(GpuCtx *ctx, const ParticleSystem *ps, int ns);
/* md-sim-79: download pe_sp and reduce in index order: A[s ns + t] = sum over i of species s of pe_sp[t n + i] */
int gpu_species_reduce(GpuCtx *ctx, double *A);
/* md-sim-83: species_power -- allocate the force copy (once, before the loop), save / restore the stepping force */
int gpu_power_setup(GpuCtx *ctx);
int gpu_save_forces(GpuCtx *ctx);
int gpu_restore_forces(GpuCtx *ctx);

#ifdef __cplusplus
}
#endif

#endif /* GPU_CTX_H */
