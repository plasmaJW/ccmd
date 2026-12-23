#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "gpu_ctx.h"
#include "gpu_multi.h"

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(err_));            \
            return -1;                                                        \
        }                                                                     \
    } while (0)

static int g_ctx_quiet = 0;
extern "C" void gpu_ctx_set_quiet(int quiet) { g_ctx_quiet = quiet; }

/* md-sim-64: device of an MPI rank that shares the node with others. All devices of the node visible:
 * rank l takes l * gpu_count (its gpu_multi helpers the next ones). Slurm binding each rank to its own
 * GPUs (only gpu_count visible): device 0. */
/* md-sim-65: wait for the current device (step timer) */
extern "C" int gpu_ctx_sync(GpuCtx *ctx)
{
    (void)ctx;
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e)); return -1; }
    return 0;
}

extern "C" int gpu_ctx_pick_device(int local_rank, int local_size, int gpu_count)
{
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        fprintf(stderr, "Error: no CUDA device\n");
        return -1;
    }
    int dev;
    if (ndev >= local_size * gpu_count) dev = local_rank * gpu_count;
    else if (ndev >= gpu_count && ndev < 2 * gpu_count) dev = 0;
    else {
        fprintf(stderr, "Error: MPI rank %d of %d on this node with gpu_count=%d: %d GPU(s) visible (need %d, or %d per rank)\n",
                local_rank, local_size, gpu_count, ndev, local_size * gpu_count, gpu_count);
        return -1;
    }
    if (cudaSetDevice(dev) != cudaSuccess) {
        fprintf(stderr, "Error: cudaSetDevice(%d) failed\n", dev);
        return -1;
    }
    return 0;
}

extern "C" int gpu_ctx_init(GpuCtx *ctx, const ParticleSystem *ps, int block_size)
{
    int n = ps->n;
    size_t bytes = (size_t)n * sizeof(double);

    ctx->n = n;
    ctx->block_size = (block_size > 0) ? block_size : 256;
    ctx->sp_ns = 0;                                     /* md-sim-79: gpu_species_setup */
    ctx->d_sp = NULL; ctx->h_sp = NULL; ctx->d_pe_sp = NULL; ctx->h_pe_sp = NULL;
    ctx->d_fsave_x = NULL; ctx->d_fsave_y = NULL; ctx->d_fsave_z = NULL;   /* md-sim-83 */

    /* which GPU this process got (several runs share a node on batch systems) */
    int dev = 0;
    cudaDeviceProp prop;
    if (!g_ctx_quiet && cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        char bus[32] = "";
        cudaDeviceGetPCIBusId(bus, sizeof(bus), dev);
        const char *vis = getenv("CUDA_VISIBLE_DEVICES");
        printf("GPU: %s (sm_%d%d, %.0f GB), device %d, PCI %s, CUDA_VISIBLE_DEVICES=%s\n",
               prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1073741824.0, dev, bus,
               vis ? vis : "(unset)");
    }

    /* every device allocation for the whole run happens here */
    CUDA_CHECK(cudaMalloc(&ctx->d_pos_x, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_pos_y, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_pos_z, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_vel_x, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_vel_y, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_vel_z, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_frc_x, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_frc_y, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_frc_z, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_mass,  bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_charge, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_pe,    bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_fix,   3 * (size_t)n * sizeof(unsigned long long)));

    ctx->h_buf_x = (double *)malloc(bytes);
    ctx->h_buf_y = (double *)malloc(bytes);
    ctx->h_buf_z = (double *)malloc(bytes);
    if (!ctx->h_buf_x || !ctx->h_buf_y || !ctx->h_buf_z) {
        fprintf(stderr, "gpu_ctx_init: host staging allocation failed\n");
        return -1;
    }

    /* mass and charge never change during a run -- upload once */
    CUDA_CHECK(cudaMemcpy(ctx->d_mass,   ps->mass,   bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_charge, ps->charge, bytes, cudaMemcpyHostToDevice));

    return gpu_upload_state(ctx, ps);
}

extern "C" void gpu_ctx_free(GpuCtx *ctx)
{
    cudaFree(ctx->d_pos_x); cudaFree(ctx->d_pos_y); cudaFree(ctx->d_pos_z);
    cudaFree(ctx->d_vel_x); cudaFree(ctx->d_vel_y); cudaFree(ctx->d_vel_z);
    cudaFree(ctx->d_frc_x); cudaFree(ctx->d_frc_y); cudaFree(ctx->d_frc_z);
    cudaFree(ctx->d_mass);  cudaFree(ctx->d_charge);
    cudaFree(ctx->d_pe);
    cudaFree(ctx->d_fix);
    ctx->d_fix = NULL;
    free(ctx->h_buf_x); free(ctx->h_buf_y); free(ctx->h_buf_z);
    if (ctx->d_sp) cudaFree(ctx->d_sp);                 /* md-sim-79 */
    if (ctx->d_pe_sp) cudaFree(ctx->d_pe_sp);
    if (ctx->d_fsave_x) cudaFree(ctx->d_fsave_x);   /* md-sim-83 */
    if (ctx->d_fsave_y) cudaFree(ctx->d_fsave_y);
    if (ctx->d_fsave_z) cudaFree(ctx->d_fsave_z);
    ctx->d_fsave_x = NULL; ctx->d_fsave_y = NULL; ctx->d_fsave_z = NULL;
    free(ctx->h_sp); free(ctx->h_pe_sp);
    ctx->d_sp = NULL; ctx->h_sp = NULL; ctx->d_pe_sp = NULL; ctx->h_pe_sp = NULL; ctx->sp_ns = 0;

    ctx->d_pos_x = ctx->d_pos_y = ctx->d_pos_z = NULL;
    ctx->d_vel_x = ctx->d_vel_y = ctx->d_vel_z = NULL;
    ctx->d_frc_x = ctx->d_frc_y = ctx->d_frc_z = NULL;
    ctx->d_mass = ctx->d_charge = ctx->d_pe = NULL;
    ctx->h_buf_x = ctx->h_buf_y = ctx->h_buf_z = NULL;
    ctx->n = 0;
}

/* md-sim-79: one-pass species_energy buffers (include/gpu_ctx.h). Returns 1 (nothing set up) when
 * ns is outside 2..4 or a species id is out of range; the caller then uses the masked calls. */
extern "C" int gpu_species_setup(GpuCtx *ctx, const ParticleSystem *ps, int ns)
{
    int n = ctx->n;
    if (ns < 2 || ns > 4) return 1;
    for (int i = 0; i < n; i++) if (ps->species_id[i] < 0 || ps->species_id[i] >= ns) return 1;
    ctx->h_sp = (int *)malloc(sizeof(int) * (size_t)n);
    ctx->h_pe_sp = (double *)malloc(sizeof(double) * (size_t)ns * n);
    if (!ctx->h_sp || !ctx->h_pe_sp) { fprintf(stderr, "gpu_species_setup: host allocation failed\n"); return -1; }
    for (int s = 0; s < 4; s++) { ctx->sp_q[s] = 0.0; ctx->sp_q2[s] = 0.0; }
    for (int i = 0; i < n; i++) {
        int s = ps->species_id[i];
        ctx->h_sp[i] = s;
        ctx->sp_q[s] += ps->charge[i];
        ctx->sp_q2[s] += ps->charge[i] * ps->charge[i];
    }
    CUDA_CHECK(cudaMalloc(&ctx->d_sp, sizeof(int) * (size_t)n));
    CUDA_CHECK(cudaMalloc(&ctx->d_pe_sp, sizeof(double) * (size_t)ns * n));
    CUDA_CHECK(cudaMemcpy(ctx->d_sp, ctx->h_sp, sizeof(int) * (size_t)n, cudaMemcpyHostToDevice));
    ctx->sp_ns = ns;
    return 0;
}

extern "C" int gpu_species_reduce(GpuCtx *ctx, double *A)
{
    int n = ctx->n, ns = ctx->sp_ns;
    CUDA_CHECK(cudaMemcpy(ctx->h_pe_sp, ctx->d_pe_sp, sizeof(double) * (size_t)ns * n, cudaMemcpyDeviceToHost));
    for (int k = 0; k < ns * ns; k++) A[k] = 0.0;
    for (int i = 0; i < n; i++) {
        const int s = ctx->h_sp[i];
        for (int t = 0; t < ns; t++) A[s * ns + t] += ctx->h_pe_sp[(size_t)t * n + i];
    }
    return 0;
}

/* md-sim-83: species_power */
extern "C" int gpu_power_setup(GpuCtx *ctx)
{
    size_t bytes = (size_t)ctx->n * sizeof(double);
    if (!ctx->d_fsave_x) CUDA_CHECK(cudaMalloc(&ctx->d_fsave_x, bytes));
    if (!ctx->d_fsave_y) CUDA_CHECK(cudaMalloc(&ctx->d_fsave_y, bytes));
    if (!ctx->d_fsave_z) CUDA_CHECK(cudaMalloc(&ctx->d_fsave_z, bytes));
    return 0;
}
extern "C" int gpu_save_forces(GpuCtx *ctx)
{
    size_t bytes = (size_t)ctx->n * sizeof(double);
    CUDA_CHECK(cudaMemcpy(ctx->d_fsave_x, ctx->d_frc_x, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_fsave_y, ctx->d_frc_y, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_fsave_z, ctx->d_frc_z, bytes, cudaMemcpyDeviceToDevice));
    return 0;
}
extern "C" int gpu_restore_forces(GpuCtx *ctx)
{
    size_t bytes = (size_t)ctx->n * sizeof(double);
    CUDA_CHECK(cudaMemcpy(ctx->d_frc_x, ctx->d_fsave_x, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_frc_y, ctx->d_fsave_y, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_frc_z, ctx->d_fsave_z, bytes, cudaMemcpyDeviceToDevice));
    return 0;
}

/* md-sim-40: replace the device charges (species_energy masking); Ewald sums follow */
extern "C" void gpu_ewald_set_charge_sums(const double *charge, int n);
extern "C" int gpu_set_charges(GpuCtx *ctx, const double *charge)
{
    CUDA_CHECK(cudaMemcpy(ctx->d_charge, charge, (size_t)ctx->n * sizeof(double), cudaMemcpyHostToDevice));
    gpu_ewald_set_charge_sums(charge, ctx->n);
    return gpu_multi_push_charges(ctx);   /* md-sim-55: no-op with one GPU */
}

extern "C" int gpu_upload_state(GpuCtx *ctx, const ParticleSystem *ps)
{
    int n = ctx->n;
    size_t bytes = (size_t)n * sizeof(double);

    for (int i = 0; i < n; i++) {
        ctx->h_buf_x[i] = ps->pos[i].x;
        ctx->h_buf_y[i] = ps->pos[i].y;
        ctx->h_buf_z[i] = ps->pos[i].z;
    }
    CUDA_CHECK(cudaMemcpy(ctx->d_pos_x, ctx->h_buf_x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_pos_y, ctx->h_buf_y, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_pos_z, ctx->h_buf_z, bytes, cudaMemcpyHostToDevice));

    for (int i = 0; i < n; i++) {
        ctx->h_buf_x[i] = ps->vel[i].x;
        ctx->h_buf_y[i] = ps->vel[i].y;
        ctx->h_buf_z[i] = ps->vel[i].z;
    }
    CUDA_CHECK(cudaMemcpy(ctx->d_vel_x, ctx->h_buf_x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_vel_y, ctx->h_buf_y, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_vel_z, ctx->h_buf_z, bytes, cudaMemcpyHostToDevice));

    return 0;
}

extern "C" int gpu_download_state(GpuCtx *ctx, ParticleSystem *ps)
{
    int n = ctx->n;
    size_t bytes = (size_t)n * sizeof(double);

    CUDA_CHECK(cudaMemcpy(ctx->h_buf_x, ctx->d_pos_x, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ctx->h_buf_y, ctx->d_pos_y, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ctx->h_buf_z, ctx->d_pos_z, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) {
        ps->pos[i].x = ctx->h_buf_x[i];
        ps->pos[i].y = ctx->h_buf_y[i];
        ps->pos[i].z = ctx->h_buf_z[i];
    }

    CUDA_CHECK(cudaMemcpy(ctx->h_buf_x, ctx->d_vel_x, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ctx->h_buf_y, ctx->d_vel_y, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ctx->h_buf_z, ctx->d_vel_z, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) {
        ps->vel[i].x = ctx->h_buf_x[i];
        ps->vel[i].y = ctx->h_buf_y[i];
        ps->vel[i].z = ctx->h_buf_z[i];
    }

    return 0;
}

extern "C" int gpu_download_forces(GpuCtx *ctx, Vec3 *force)
{
    int n = ctx->n;
    size_t bytes = (size_t)n * sizeof(double);

    CUDA_CHECK(cudaMemcpy(ctx->h_buf_x, ctx->d_frc_x, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ctx->h_buf_y, ctx->d_frc_y, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ctx->h_buf_z, ctx->d_frc_z, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) {
        force[i].x = ctx->h_buf_x[i];
        force[i].y = ctx->h_buf_y[i];
        force[i].z = ctx->h_buf_z[i];
    }
    return 0;
}
