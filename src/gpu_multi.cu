/* md-sim-55: communication layer for one run over several GPUs of one node.
 * See include/gpu_multi.h and docs/MULTI_GPU.txt. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "gpu_multi.h"

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return -1; } } while (0)

static struct {
    int count;                 /* 0 = not initialised (single GPU) */
    int direct;                /* 1 = every helper has direct peer access to the primary */
    GpuPart part[MD_MAX_GPUS];
} mg;

static int g_quiet = 0, g_direct = 0;
extern "C" int gpu_multi_count(void) { return mg.count > 1 ? mg.count : 1; }
extern "C" int gpu_multi_direct(void) { return g_direct; }
extern "C" void gpu_multi_set_quiet(int quiet) { g_quiet = quiet; }
extern "C" const GpuPart *gpu_multi_part(int g) { return &mg.part[g]; }

extern "C" int gpu_multi_select(int g)
{
    if (mg.count <= 1) return 0;        /* md-sim-64: off -- the one GPU is the current device */
    CK(cudaSetDevice(mg.part[g].dev));
    return 0;
}

extern "C" int gpu_multi_push(int g, void *dst_on_g, const void *src_on_primary, size_t bytes)
{
    CK(cudaMemcpyPeer(dst_on_g, mg.part[g].dev, src_on_primary, mg.part[0].dev, bytes));
    return 0;
}

extern "C" int gpu_multi_pull(int g, void *dst_on_primary, const void *src_on_g, size_t bytes)
{
    CK(cudaMemcpyPeer(dst_on_primary, mg.part[0].dev, src_on_g, mg.part[g].dev, bytes));
    return 0;
}

extern "C" int gpu_multi_push_charges(const GpuCtx *ctx)
{
    for (int g = 1; g < mg.count; g++)
        if (gpu_multi_push(g, mg.part[g].charge, ctx->d_charge, (size_t)ctx->n * sizeof(double)) != 0) return -1;
    return 0;
}

extern "C" int gpu_multi_sync(const char *what)
{
    int bad = 0;
    for (int g = gpu_multi_count() - 1; g >= 0; g--) {      /* ends on the primary */
        if (mg.count > 1 && cudaSetDevice(mg.part[g].dev) != cudaSuccess) { bad = 1; continue; }
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            fprintf(stderr, "%s failed on GPU %d (device %d): %s\n", what, g,
                    mg.count > 1 ? mg.part[g].dev : -1, cudaGetErrorString(e));
            bad = 1;
        }
    }
    return bad ? -1 : 0;
}

extern "C" void gpu_multi_free(void)
{
    if (mg.count <= 1) { memset(&mg, 0, sizeof(mg)); return; }
    for (int g = 1; g < mg.count; g++) {
        GpuPart *q = &mg.part[g];
        if (cudaSetDevice(q->dev) != cudaSuccess) continue;
        cudaFree(q->pos_x); cudaFree(q->pos_y); cudaFree(q->pos_z); cudaFree(q->charge);
        cudaFree(q->frc_x); cudaFree(q->frc_y); cudaFree(q->frc_z); cudaFree(q->fix); cudaFree(q->pe);
    }
    cudaSetDevice(mg.part[0].dev);
    memset(&mg, 0, sizeof(mg));
}

extern "C" int gpu_multi_init(GpuCtx *ctx, int ngpu)
{
    memset(&mg, 0, sizeof(mg));
    if (ngpu <= 1) return 0;
    if (ngpu > MD_MAX_GPUS) {
        fprintf(stderr, "Error: gpu_count=%d (at most %d)\n", ngpu, MD_MAX_GPUS);
        return -1;
    }
    int ndev = 0, primary = 0;
    CK(cudaGetDeviceCount(&ndev));
    CK(cudaGetDevice(&primary));
    if (ndev < ngpu) {
        const char *vis = getenv("CUDA_VISIBLE_DEVICES");
        fprintf(stderr, "Error: gpu_count=%d but only %d GPU%s visible (CUDA_VISIBLE_DEVICES=%s)\n",
                ngpu, ndev, ndev == 1 ? " is" : "s are", vis ? vis : "(unset)");
        return -1;
    }
    const int n = ctx->n, B = ctx->block_size;
    const int nblk = (n + B - 1) / B;
    if (nblk < ngpu) {
        fprintf(stderr, "Error: gpu_count=%d with %d particles (%d blocks of %d): fewer blocks than GPUs\n",
                ngpu, n, nblk, B);
        return -1;
    }
    const size_t bytes = (size_t)n * sizeof(double);

    /* device list: the primary first, then the following devices (md-sim-64: cyclically, so that a second
     * MPI rank on the node, primary = gpu_count, takes gpu_count .. 2 gpu_count - 1; primary 0 as before) */
    mg.part[0].dev = primary;
    for (int g = 1; g < ngpu; g++) mg.part[g].dev = (primary + g) % ndev;
    /* particle ranges: whole blocks, as equal as possible */
    for (int g = 0; g < ngpu; g++) {
        long b0 = (long)nblk * g / ngpu, b1 = (long)nblk * (g + 1) / ngpu;
        mg.part[g].i0 = (int)(b0 * B);
        mg.part[g].i1 = (int)(b1 * B) < n ? (int)(b1 * B) : n;
    }
    /* part 0 aliases the primary's arrays */
    GpuPart *p0 = &mg.part[0];
    p0->pos_x = ctx->d_pos_x; p0->pos_y = ctx->d_pos_y; p0->pos_z = ctx->d_pos_z; p0->charge = ctx->d_charge;
    p0->frc_x = ctx->d_frc_x; p0->frc_y = ctx->d_frc_y; p0->frc_z = ctx->d_frc_z; p0->fix = ctx->d_fix;
    p0->pe = ctx->d_pe;

    mg.count = ngpu;           /* from here gpu_multi_free cleans up */
    mg.direct = 1;
    for (int g = 1; g < ngpu; g++) {
        GpuPart *q = &mg.part[g];
        CK(cudaSetDevice(q->dev));
        CK(cudaMalloc(&q->pos_x, bytes)); CK(cudaMalloc(&q->pos_y, bytes)); CK(cudaMalloc(&q->pos_z, bytes));
        CK(cudaMalloc(&q->charge, bytes));
        CK(cudaMalloc(&q->frc_x, bytes)); CK(cudaMalloc(&q->frc_y, bytes)); CK(cudaMalloc(&q->frc_z, bytes));
        CK(cudaMalloc(&q->fix, 3 * (size_t)n * sizeof(unsigned long long)));
        CK(cudaMalloc(&q->pe, bytes));
        /* direct peer access in both directions if the hardware allows it; otherwise
         * cudaMemcpyPeer goes through host memory (slower, same result) */
        int a = 0, b = 0;
        cudaDeviceCanAccessPeer(&a, q->dev, primary);
        cudaDeviceCanAccessPeer(&b, primary, q->dev);
        int ok = a && b;
        if (ok) {
            cudaError_t e = cudaDeviceEnablePeerAccess(primary, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) ok = 0;
            CK(cudaSetDevice(primary));
            e = cudaDeviceEnablePeerAccess(q->dev, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) ok = 0;
        }
        cudaGetLastError();    /* a refused peer access is not an error of the run */
        if (!ok) mg.direct = 0;
    }
    CK(cudaSetDevice(primary));
    if (gpu_multi_push_charges(ctx) != 0) return -1;

    g_direct = mg.direct;
    if (g_quiet) return 0;
    printf("Multi-GPU: %d GPUs, replicated data (all-pairs: particle ranges; FMM: x slabs of leaves; "
           "integration on GPU 0); peer copies %s\n",
           ngpu, mg.direct ? "direct" : "through host memory");
    for (int g = 0; g < ngpu; g++) {
        cudaDeviceProp prop;
        char bus[32] = "";
        if (cudaGetDeviceProperties(&prop, mg.part[g].dev) != cudaSuccess) strcpy(prop.name, "?");
        cudaDeviceGetPCIBusId(bus, sizeof(bus), mg.part[g].dev);
        printf("  GPU %d: device %d, %s, PCI %s, particles [%d, %d)\n",
               g, mg.part[g].dev, prop.name, bus, mg.part[g].i0, mg.part[g].i1);
    }
    return 0;
}
