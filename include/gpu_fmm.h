#ifndef GPU_FMM_H
#define GPU_FMM_H
/* GPU FMM (force_method=fmm, backend=gpu), milestone M3. The per-thread work
 * is in src/fmm_gpu_core.h (shared with the CPU emulation test); this file
 * is the host interface. All device memory is allocated in gpu_fmm_init.
 * Same problem as the CPU reference (fmm.h): periodic = Ewald convention. */
#include "gpu_ctx.h"
#ifdef __cplusplus
extern "C" {
#endif

/* periodic = 1 for md_sim (box L). periodic = 0 (free space, tests only):
 * call gpu_fmm_set_box before each force call. lev >= 0: leaf level.
 * Returns 0 on success; activates the FMM path of gpu_compute_forces /
 * gpu_compute_potential. */
int  gpu_fmm_init(const GpuCtx *ctx, int p, int ws, int periodic, double L, int lev);
int  gpu_fmm_set_box(double L, const double origin[3]);
void gpu_fmm_free(void);
int  gpu_fmm_active(void);
int  gpu_fmm_forces(GpuCtx *ctx, double rmin2, double gamma);
int  gpu_fmm_potential(GpuCtx *ctx, double rmin2, double gamma, double *pe_out);
/* stage times (ms) of the last call when timing is on:
 * sort+setup, P2M+M2M, root+M2L+L2L, L2P, P2P, total */
void gpu_fmm_set_timing(int on);
/* pair_precision = mixed for the FMM: fixed-point FP32 P2P (when the near
 * block fits in half a box) and compensated FP32 M2L; energy calls stay FP64.
 * Persists across gpu_fmm_init/free. */
void gpu_fmm_set_mixed(int on);
/* md-sim-64: 1 (default) = gpu_fmm_init splits the target leaves over all MPI ranks (stage C); 0 = this
 * process alone (the level tune of rank 0). Takes effect at the next gpu_fmm_init. */
void   gpu_fmm_set_mpi(int on);
double gpu_fmm_mpi_ms(void);          /* ms of the last call in the MPI exchange (0 without MPI) */
int    gpu_fmm_mpi_ranks(void);       /* ranks the current FMM state is split over */
/* md-sim-65: average over the calls since gpu_fmm_init of the exchange parts (ms): own GPUs finishing,
 * D2H, waiting for the slowest rank, MPI_Allgatherv, H2D; returns the number of calls */
int    gpu_fmm_mpi_stats(double avg[5]);
int    gpu_fmm_mpi_cuda_aware(void);  /* 1 = MPI_Allgatherv on the device buffer (MD_MPI_CUDA_AWARE=1) */
/* md-sim-67: exchange mode "allgatherv" | "p2p" (MD_MPI_EXCHANGE), chunk in doubles, bytes received last call */
const char *gpu_fmm_mpi_mode(long long *chunk, long long *bytes);
void   gpu_fmm_rank_columns(int *xa, int *xb);   /* x columns of this rank */
void gpu_fmm_get_timing(double t[6]);
int    gpu_fmm_p2p_tsplit(int h);               /* md-sim-61: P2P target split R of GPU h in the last call */
void   gpu_fmm_set_bg_old(int on);                /* md-sim-62 test hook: one-thread background sum */
int    gpu_fmm_gpus(void);                          /* md-sim-60: GPUs the FMM runs on */
double gpu_fmm_get_timing_gpu(int h, double t[6]);  /* md-sim-60: stages of GPU h; returns the whole call on GPU 0 (multi) */
double gpu_fmm_p2m_ms(void);          /* md-sim-57: P2M alone (part of t[1]) of the last timed call */
void gpu_fmm_set_p2m_old(int on);     /* md-sim-57 test hook: 1 = per-coefficient P2M of md-sim-56 */
void gpu_fmm_set_m2l_old(int on);     /* md-sim-69 test hook: 1 = one M2L launch per level (md-sim-68) */
void gpu_fmm_set_m2l_mode(int m);    /* md-sim-70: 0 automatic (default), 1 per level, 2 one launch for all levels */
int  gpu_fmm_m2l_one_used(void);     /* md-sim-70: 1 if the last call used the one-launch M2L */
/* Leaf-level choice by measurement (md-sim-39, fmm_level_select=tune): times the
 * periodic force at levels lev0-1, lev0, lev0+1 (skipping < 4 or > 4096 particles
 * per leaf, or levels that would not fit in device memory) with the current
 * mixed setting, median of 3 calls after one warm-up, and returns the fastest.
 * A neighbour of lev0 is taken only if it is more than 3% faster than lev0, so
 * the choice does not flip on timing noise when two levels are close. Prints one
 * line per level. Leaves the FMM uninitialized. Returns the level or -1. */
int  gpu_fmm_tune_level(GpuCtx *ctx, int p, int ws, double L, int lev0, double rmin2, double gamma,
                        int smallbox_req, int *smallbox_out);
/* md-sim-40: with mixed precision, at levels with fewer than 2 (ws+1) leaves per side
 * (small box) the near field is either the fixed point + image index (md-sim-39, faster
 * on RTX 4090) or FP64 (md-sim-38, faster on GH200). gpu_fmm_set_smallbox_fp64(1) picks
 * FP64 for the following gpu_fmm_init calls. gpu_fmm_tune_level with smallbox_req = -1
 * times both at small-box levels and reports the choice in *smallbox_out (0 image,
 * 1 fp64); smallbox_req = 0 / 1 times only that mode. Image index is the reference:
 * FP64 is taken only if more than 3% faster than the fmm_leaf level with the image index. */
void gpu_fmm_set_smallbox_fp64(int on);
/* md-sim-85 (docs/BOX_ASPECT.txt): periodic box L x L x K L with K cubic roots along z, for the following
 * gpu_fmm_init / gpu_fmm_tune_level calls (one GPU). K = 1 (default) is the cubic code. */
void gpu_fmm_set_aspect(int K);
int  gpu_fmm_aspect(void);

#ifdef __cplusplus
}
#endif
#endif
