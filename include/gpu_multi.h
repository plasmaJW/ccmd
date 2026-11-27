#ifndef GPU_MULTI_H
#define GPU_MULTI_H

#include <stddef.h>
#include "gpu_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

/* md-sim-55: one run over several GPUs of one node, stage A (docs/MULTI_GPU.txt).
 *
 * Replicated data. GPU 0 (the "primary": the device that was current when
 * gpu_ctx_init ran) owns the whole state and does the integration and the
 * diagnostics exactly as in a single-GPU run. Every other GPU ("helper")
 * holds a copy of the positions and charges. A force call
 *   1. copies the positions (fp64) or the fixed-point positions (mixed) from
 *      the primary to every helper,
 *   2. runs the all-pairs kernel on every GPU for its own range of particles
 *      [i0, i1) against ALL n particles,
 *   3. copies each helper's forces back into the primary's force arrays.
 * A potential call (FP64, output steps) is split the same way.
 * The pair sum of particle i does not depend on which GPU computes it (same
 * tiles, same order), so the forces, and with them the whole run, are
 * bit-identical to gpu_count=1.
 *
 * This file is the communication layer (device list, replicas, peer copies);
 * the split force call itself is in src/force_kernel.cu. Later stages (FMM)
 * are meant to reuse this layer. No host threads: kernel launches are
 * asynchronous, so one host thread launches on every device and then waits. */

#define MD_MAX_GPUS 8

typedef struct {
    int dev;                 /* CUDA device id */
    int i0, i1;              /* particles [i0, i1) whose forces this GPU computes */
    /* device arrays on THIS device. For part 0 they alias the GpuCtx arrays. */
    double *pos_x, *pos_y, *pos_z, *charge;
    double *frc_x, *frc_y, *frc_z;         /* length n; only [i0, i1) is written */
    unsigned long long *fix;               /* [3n] fixed-point positions (mixed) */
    double *pe;                            /* length n; per-particle potential, [i0, i1) written */
} GpuPart;

/* Sets up ngpu devices (the primary plus ngpu - 1 others, in device order), the
 * helpers' replicas, and the particle ranges (whole blocks of ctx->block_size).
 * Leaves the primary current. Returns 0, or -1 with a message (e.g. fewer
 * visible devices than ngpu). ngpu = 1 is allowed and does nothing. */
int  gpu_multi_init(GpuCtx *ctx, int ngpu);
void gpu_multi_free(void);

int  gpu_multi_count(void);            /* 1 when off */
int  gpu_multi_direct(void);           /* 1 = direct peer copies, 0 = through host memory (last init) */
void gpu_multi_set_quiet(int quiet);   /* 1 = gpu_multi_init prints nothing (benchmarks) */
const GpuPart *gpu_multi_part(int g);  /* 0 <= g < count */
int  gpu_multi_select(int g);          /* make part g's device current */

/* Peer copies (cudaMemcpyPeer): serialized with the work already queued on both
 * devices and with whatever is queued after them, so a copy placed after a kernel
 * launch sees that kernel's output. They may return before the copy is done:
 * gpu_multi_sync waits. push: primary -> helper g.   pull: helper g -> primary. */
int  gpu_multi_push(int g, void *dst_on_g, const void *src_on_primary, size_t bytes);
int  gpu_multi_pull(int g, void *dst_on_primary, const void *src_on_g, size_t bytes);

/* The helpers' charges follow the primary's (gpu_set_charges: species_energy masks). */
int  gpu_multi_push_charges(const GpuCtx *ctx);

/* Waits for every device and reports the first CUDA error. Leaves the primary current. */
int  gpu_multi_sync(const char *what);

#ifdef __cplusplus
}
#endif

#endif /* GPU_MULTI_H */
