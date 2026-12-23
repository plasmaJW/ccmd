/* GPU FMM (milestone M3), first version: correctness first, one thread per
 * output element, fp64, deterministic. See src/fmm_gpu_core.h for the
 * kernel sequence and include/gpu_fmm.h for the interface. Performance work
 * (shared-memory M2L, half storage, mixed-precision P2P, stream overlap) is
 * M5; every faster version is checked against this one and fmm_cpu.c. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include "gpu_fmm.h"
#include "fmm.h"
#include "fmm_gpu_core.h"
#include "fmm_gpu_tables.h"
#include "gpu_multi.h"   /* md-sim-58: FMM over several GPUs (replicated data, docs/MULTI_GPU.txt B1) */
#include "mpi_layer.h"   /* md-sim-64: and over several MPI ranks (stage C) */

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return -1; } } while (0)

/* md-sim-58: one state per GPU. gs[0] lives on the primary GPU and holds the settings (timing, mixed,
 * smallbox_req, p2m_old) and mg, the number of GPUs the FMM runs on; gs[h], h >= 1, are the replicas on
 * the helper GPUs of gpu_multi. Outside gpu_fmm_init/run/free gi is 0, so "g" is the primary state. */
typedef struct {
    int on, timing, mixed, smallbox_fp64, smallbox_req;   /* smallbox_req: persists like mixed (md-sim-40) */
    FmmDev d;
    FmmTables tb;
    int *d_lev_off;
    fmm_c *d_Rtab, *d_Itab, *d_T;
    fmm_cf *d_Itf;
    double *d_rs, *d_is;
    double *d_fscr;      /* md-sim-53: forces of a potential call (want_pe) land here, not in ctx->d_frc */
    void *d_cub; size_t cub_bytes;
    cudaEvent_t ev[8];    /* ev[7] (md-sim-60, primary): end of a multi-GPU call (after gather + scatter) */
    double t[6], t_p2m;   /* t_p2m (md-sim-57): P2M alone, inside t[1] */
    double t_call;        /* md-sim-60 (primary, multi-GPU): ev[0] -> ev[7], the whole call seen by GPU 0 */
    int p2m_old;          /* md-sim-57 test hook: 1 = the per-coefficient P2M of md-sim-56 */
    int dev;              /* md-sim-58: CUDA device of this state */
    int mg;               /* md-sim-58 (gs[0] only): GPUs the FMM runs on; 0 or 1 = one */
    int xa, xb;           /* md-sim-58: this GPU's target leaves are the x slabs xa <= ix < xb */
    double *d_fsort;      /* md-sim-58: [4n] sorted results of this GPU's targets (multi-GPU only) */
    int nsm;              /* md-sim-61: SMs of this GPU (P2P target split) */
    int p2p_tsplit;       /* md-sim-61: R of the last call (bench output) */
    int bg_old;           /* md-sim-62 test hook: 1 = the one-thread background sum */
} FmmState;
static FmmState gs[MD_MAX_GPUS];
static int gi = 0;

/* md-sim-64: the target slabs over MPI ranks x local GPUs. Rank r's GPUs are the global slots
 * r G + h; rank r owns the x columns [g_rx[r], g_rx[r + 1]) and so the sorted particles
 * [leaf_start[g_rx[r] ns^2], leaf_start[g_rx[r + 1] ns^2]). g_nr = 1: no MPI in the FMM. */
static int g_mpi_use = 1, g_nr = 1, g_r0 = 0;
static int *g_rx = NULL;
static long long *g_off = NULL, *g_cnt = NULL;
static double *g_hbuf = NULL;         /* [4n] host copy for MPI_Allgatherv (pinned if possible) */
static int g_hpinned = 0;
static double g_t_mpi = 0.0;          /* ms of the last call spent in the MPI exchange (D2H, Allgatherv, H2D) */
/* md-sim-65: the exchange in parts, summed over the calls since gpu_fmm_init (host wall clock, ms):
 * [0] own GPUs finishing (sync), [1] D2H own slice, [2] waiting for the slowest rank (MPI_Barrier),
 * [3] MPI_Allgatherv, [4] H2D the other slices; [5] calls. CUDA-aware: [1] and [4] stay 0. */
static double g_mpi_sum[6];
static int g_cuda_aware = 0;          /* md-sim-65: MPI_Allgatherv directly on d_fsort (MD_MPI_CUDA_AWARE=1) */
/* md-sim-67: a force call without potentials exchanges 3 doubles per particle (packed into g_dx on the
 * primary), a potential call 4 (d_fsort itself). g_p2p: MPI_Isend/Irecv to all peers at once (default
 * since md-sim-68; MD_MPI_EXCHANGE=allgatherv for MPI_Allgatherv), in messages of g_chunk doubles
 * (MD_MPI_CHUNK_MB; 0 = whole parts). */
static double *g_dx = NULL;
static int g_p2p = 0;
static long long g_chunk = 0;
static long long g_bytes = 0;         /* bytes this rank received in the last exchange */

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e3 * (double)t.tv_sec + 1e-6 * (double)t.tv_nsec;
}

extern "C" void gpu_fmm_set_mpi(int on) { g_mpi_use = on ? 1 : 0; }
extern "C" double gpu_fmm_mpi_ms(void) { return g_t_mpi; }
extern "C" int gpu_fmm_mpi_ranks(void) { return g_nr; }
extern "C" int gpu_fmm_mpi_cuda_aware(void) { return g_cuda_aware; }
/* md-sim-67: "allgatherv" or "p2p", the chunk in doubles (0 = whole parts), bytes received last call */
extern "C" const char *gpu_fmm_mpi_mode(long long *chunk, long long *bytes)
{
    if (chunk) *chunk = g_chunk;
    if (bytes) *bytes = g_bytes;
    return g_p2p ? "p2p" : "allgatherv";
}
extern "C" int gpu_fmm_mpi_stats(double avg[5])
{
    const int c = (int)g_mpi_sum[5];
    for (int i = 0; i < 5; i++) avg[i] = c > 0 ? g_mpi_sum[i] / c : 0.0;
    return c;
}

static void mpi_free(void)
{
    if (g_hbuf) { if (g_hpinned) cudaFreeHost(g_hbuf); else free(g_hbuf); }
    free(g_rx); free(g_off); free(g_cnt);
    g_hbuf = NULL; g_hpinned = 0; g_rx = NULL; g_off = NULL; g_cnt = NULL;
    if (g_dx) { int dv = 0; cudaGetDevice(&dv); cudaSetDevice(gs[0].dev); cudaFree(g_dx); cudaSetDevice(dv); }
    g_dx = NULL; g_p2p = 0; g_chunk = 0; g_bytes = 0;
    g_nr = 1; g_r0 = 0; g_cuda_aware = 0;
    memset(g_mpi_sum, 0, sizeof(g_mpi_sum));
}
#define g (gs[gi])

__global__ void k_keys(FmmDev d)      { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < d.n) fmmg_keys(&d, i); }
__global__ void k_gather(FmmDev d)    { int k = blockIdx.x * blockDim.x + threadIdx.x; if (k < d.n) fmmg_gather(&d, k); }
__global__ void k_leafstart(FmmDev d) { int c = blockIdx.x * blockDim.x + threadIdx.x; if (c <= d.nleaf) fmmg_leafstart(&d, c); }
/* coefficient kernels: one block per cell, threads over the m >= 0 half */
__global__ void k_p2m(FmmDev d)       { for (int t = threadIdx.x; t < FMM_NH(d.p); t += blockDim.x) fmmg_p2m(&d, blockIdx.x, t); }
/* md-sim-57: P2M with one harmonics recursion per particle.
 * k_p2m above (thread = coefficient (n,m), fmmg_p2m) recomputes R_n^m of every particle from scratch
 * for each of the FMM_NH(p) coefficients: 45x the FP64 work at p = 8, and the 4090 has 1/64 FP64
 * (v20: P2M + M2M = 15-19 % of the force call at N = 2.6e5 .. 4.2e6). Here, for tiles of T particles
 * of the leaf: thread j computes ALL R_n^m (m >= 0) of particle j with the same recursion and the
 * same expressions as fmmg_regular_one (so every value is bit-identical), stores them in shared
 * memory; then thread t (= coefficient) adds q_k R over the tile in particle order, carrying the sum
 * across tiles: the same order as fmmg_p2m. Needs blockDim >= FMM_NH(p) (true for p <= 16). */
__global__ void k_p2m_fast(FmmDev d, int T)
{
    extern __shared__ double sh[];                     /* [T][nh][2] */
    const int c = blockIdx.x, nh = FMM_NH(d.p), p = d.p, t = threadIdx.x;
    int ix[3];
    fmmg_cell_xyz(c, d.nside, d.nside * fmmg_K(&d), ix);
    const double cx = (ix[0] + 0.5) * d.hleaf, cy = (ix[1] + 0.5) * d.hleaf, cz = (ix[2] + 0.5) * d.hleaf;
    const int k0 = d.leaf_start[c], k1 = d.leaf_start[c + 1];
    double sr = 0.0, si = 0.0;
    for (int base = k0; base < k1; base += T) {
        const int cnt = k1 - base < T ? k1 - base : T;
        if (t < cnt) {
            const int k = base + t;
            const double x = d.u[3 * k] - cx, y = d.u[3 * k + 1] - cy, z = d.u[3 * k + 2] - cz;
            const double r2 = x * x + y * y + z * z;
            double *R = sh + (size_t)2 * nh * t;
            fmm_c a = { 1.0, 0.0 };                    /* R_m^m */
            for (int m = 0; m <= p; m++) {
                if (m > 0) {
                    double s = -0.5 / m, re = s * (x * a.re - y * a.im), im = s * (x * a.im + y * a.re);
                    a.re = re; a.im = im;
                }
                fmm_c A = a, B = { 0.0, 0.0 };         /* R_{j-1}^m, R_{j-2}^m */
                R[2 * (m * (m + 1) / 2 + m)] = A.re; R[2 * (m * (m + 1) / 2 + m) + 1] = A.im;
                for (int j = m + 1; j <= p; j++) {
                    double dd = 1.0 / ((double)j * j - (double)m * m);
                    fmm_c C = { ((2 * j - 1) * z * A.re - r2 * B.re) * dd, ((2 * j - 1) * z * A.im - r2 * B.im) * dd };
                    B = A; A = C;
                    R[2 * (j * (j + 1) / 2 + m)] = A.re; R[2 * (j * (j + 1) / 2 + m) + 1] = A.im;
                }
            }
        }
        __syncthreads();
        if (t < nh)
            for (int j = 0; j < cnt; j++) {
                const double q = d.qs[base + j];
                sr += q * sh[2 * (nh * j + t)]; si -= q * sh[2 * (nh * j + t) + 1];
            }
        __syncthreads();
    }
    if (t < nh) {
        int n, m;
        fmmg_half_nm(t, &n, &m);
        fmmg_store(d.M + (size_t)(d.lev_off[d.lev] + c) * d.nc, n, m, sr, si);
    }
}
__global__ void k_m2m(FmmDev d, int l){ for (int t = threadIdx.x; t < FMM_NH(d.p); t += blockDim.x) fmmg_m2m(&d, l, blockIdx.x, t); }
__global__ void k_root(FmmDev d)      { for (int t = threadIdx.x; t < FMM_NH(d.p); t += blockDim.x) fmmg_root(&d, blockIdx.x, t); }   /* md-sim-85: block = root */
/* M2L: one block per target cell, FMM_M2L_GROUPS warps; warp g sums its share
 * of the interaction list for every coefficient (lanes over coefficients),
 * then the partial sums are added in warp order (deterministic) */
__global__ void k_m2l(FmmDev d, int l, int c0)   /* md-sim-58: target cells c0 + blockIdx.x */
{
    extern __shared__ double part[];                   /* [G][nh][2] */
    const int G = FMM_M2L_GROUPS, grp = threadIdx.x / 32, lane = threadIdx.x % 32, nh = FMM_NH(d.p);
    for (int t = lane; t < nh; t += 32) {
        double br, bi;
        fmmg_m2l_part(&d, l, c0 + blockIdx.x, t, grp, G, &br, &bi);
        part[2 * (grp * nh + t)] = br; part[2 * (grp * nh + t) + 1] = bi;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < nh; t += blockDim.x) {
        double br = 0.0, bi = 0.0;
        for (int q = 0; q < G; q++) { br += part[2 * (q * nh + t)]; bi += part[2 * (q * nh + t) + 1]; }
        fmmg_m2l_finish(&d, l, c0 + blockIdx.x, t, br, bi);
    }
}
/* md-sim-69: the M2L of all levels in ONE launch, the L2L after it level by level.
 * Until md-sim-68 every level was one k_m2l launch (interaction sum + parent L2L in fmmg_m2l_finish), so the
 * launches ran one after another and each upper level (8, 64, 512 cells) cost at least the latency of one
 * block (~2 ms on GH200) while most SMs idled: M2L time = ~7-11 ms + 5.5 us x cells per GPU (GH200,
 * 1-4 GPUs). The interaction sums do not depend on other levels; only the L2L needs the parent's
 * final local expansion. k_m2l_all: blocks over the target cells of every level (upper levels first), the same
 * group partial sums in the same order as k_m2l, stored RAW in the coefficient's own slot of Lc (m >= 0;
 * only fmmg_m2l_finish reads it, and only its own slot). k_l2l: per level, reads that slot back (exact) and
 * calls fmmg_m2l_finish -> the same arithmetic as before, bit-identical. */
#define FMM_M2L_MAXLEV 16
typedef struct { int n, l[FMM_M2L_MAXLEV], c0[FMM_M2L_MAXLEV], b0[FMM_M2L_MAXLEV + 1]; } M2LPlan;
__global__ void k_m2l_all(FmmDev d, M2LPlan pl)
{
    extern __shared__ double part[];                   /* [G][nh][2] */
    const int G = FMM_M2L_GROUPS, grp = threadIdx.x / 32, lane = threadIdx.x % 32, nh = FMM_NH(d.p);
    int i = 0;
    while (i + 1 < pl.n && (int)blockIdx.x >= pl.b0[i + 1]) i++;
    const int l = pl.l[i], c = pl.c0[i] + ((int)blockIdx.x - pl.b0[i]);
    for (int t = lane; t < nh; t += 32) {
        double br, bi;
        fmmg_m2l_part(&d, l, c, t, grp, G, &br, &bi);
        part[2 * (grp * nh + t)] = br; part[2 * (grp * nh + t) + 1] = bi;
    }
    __syncthreads();
    fmm_c *Lo = d.Lc + (size_t)(d.lev_off[l] + c) * d.nc;
    for (int t = threadIdx.x; t < nh; t += blockDim.x) {
        double br = 0.0, bi = 0.0;
        for (int q = 0; q < G; q++) { br += part[2 * (q * nh + t)]; bi += part[2 * (q * nh + t) + 1]; }
        int k, ll;
        fmmg_half_nm(t, &k, &ll);
        Lo[FMM_IDX(k, ll)].re = br; Lo[FMM_IDX(k, ll)].im = bi;      /* raw interaction sum */
    }
}
__global__ void k_l2l(FmmDev d, int l, int c0, int ncell)
{
    const int nh = FMM_NH(d.p);
    for (long long w = (long long)blockIdx.x * blockDim.x + threadIdx.x; w < (long long)ncell * nh;
         w += (long long)gridDim.x * blockDim.x) {
        const int c = c0 + (int)(w / nh), t = (int)(w % nh);
        int k, ll;
        fmmg_half_nm(t, &k, &ll);
        const fmm_c v = d.Lc[(size_t)(d.lev_off[l] + c) * d.nc + FMM_IDX(k, ll)];
        fmmg_m2l_finish(&d, l, c, t, v.re, v.im);
    }
}
/* md-sim-70: which M2L. 4090: one launch x1.42 at level 3 (512 leaves), x1.09 at level 4, but
 * x0.98-0.99 at levels 5-6 (32768+ leaves: the upper levels are hidden anyway, the separate L2L pass costs a
 * little). Automatic: one launch if this GPU's leaf-level target cells <= FMM_M2L_ONE_PER_SM x SMs, else one
 * launch per level. Both give bit-identical forces, so the choice (and so the GPU count) does not change them.
 * Test hooks: gpu_fmm_set_m2l_mode(1) per level always, (2) one launch always, (0) automatic;
 * gpu_fmm_set_m2l_old(1) = mode 1 (md-sim-69). */
#define FMM_M2L_ONE_PER_SM 64
static int g_m2l_mode = 0;
extern "C" void gpu_fmm_set_m2l_mode(int m) { g_m2l_mode = (m >= 0 && m <= 2) ? m : 0; }
extern "C" void gpu_fmm_set_m2l_old(int on) { g_m2l_mode = on ? 1 : 0; }
static int g_m2l_last_one = 0;        /* the last launch used the one-launch M2L (bench) */
extern "C" int gpu_fmm_m2l_one_used(void) { return g_m2l_last_one; }
__global__ void k_mf(FmmDev d, int l) { for (int t = threadIdx.x; t < d.nc; t += blockDim.x) fmmg_mf(&d, l, blockIdx.x, t); }
__global__ void k_bgleaf(FmmDev d)    { int c = blockIdx.x * blockDim.x + threadIdx.x; if (c < d.nleaf) fmmg_bgleaf(&d, c); }
__global__ void k_bgtotal(FmmDev d)   { if (blockIdx.x == 0 && threadIdx.x == 0) fmmg_bgtotal(&d); }
/* md-sim-62: the same sums as fmmg_bgtotal, in the same leaf order (bit-identical), but the leaf sums are
 * read into shared memory by the whole block, chunk by chunk, and thread a < 5 adds component a. The
 * one-thread version waits on every global load: ~2.8 ms at level 5 (32768 leaves) on the 4090, in the
 * L2P column of the stage timing and repeated on every GPU. */
#define FMM_BG_CHUNK 1024
__global__ void k_bgtotal_fast(FmmDev d)
{
    __shared__ double sb[5 * FMM_BG_CHUNK];
    double s = 0.0;
    const int a = threadIdx.x;
    for (int c0 = 0; c0 < d.nleaf; c0 += FMM_BG_CHUNK) {
        const int m = d.nleaf - c0 < FMM_BG_CHUNK ? d.nleaf - c0 : FMM_BG_CHUNK;
        __syncthreads();
        for (int i = threadIdx.x; i < 5 * m; i += blockDim.x) sb[i] = d.bg[5 * (size_t)c0 + i];
        __syncthreads();
        if (a < 5) for (int c = 0; c < m; c++) s += sb[5 * c + a];
    }
    if (a < 5) d.bg[5 * (size_t)d.nleaf + a] = s;
}
/* the scratch array of l2p lives in local memory; it is sized for the
 * smallest order bucket >= p, because the runtime reserves local memory for
 * every resident thread (4.6 kB x ~2e5 threads at p = 16) */
template <int PB>
__global__ void k_l2p(FmmDev d, int c0, int c1)   /* md-sim-58: only particles of leaves c0 <= c < c1 */
{
    /* md-sim-61: the sorted particles of those leaves are k0 <= k < k1 (grid-stride); md-sim-58 ran a
     * thread for every particle and filtered by leaf (+1.7 ms per GPU at N 1e6 on the 4090, v24) */
    const int k0 = d.leaf_start[c0], k1 = d.leaf_start[c1];
    fmm_c W[FMM_NC(PB)];
    for (int k = k0 + blockIdx.x * blockDim.x + threadIdx.x; k < k1; k += gridDim.x * blockDim.x)
        fmmg_l2p(&d, k, W);
}
/* P2P: p2p_split blocks of FMM_P2P_TILE threads per target leaf (block
 * c * split + s takes the near-block offsets of part s, fmmg_p2p_range);
 * targets in rounds, source leaves in tiles staged through shared memory.
 * The per-tile work is fmmg_p2p_tile64 / tile32 / tile32s (fmm_gpu_core.h),
 * the same functions the CPU emulation calls in the same order.
 * MIXED: 0 fp64, 1 fixed point (near block within half a box), 2 fixed point
 * with the image index (small box, md-sim-39). */
template <int MIXED>
__global__ void k_p2p(FmmDev d, double rmin2, double gamma, int want_pe, int c0, int R)   /* md-sim-58: leaves c0 + .. */
{
    /* md-sim-61: R blocks per (leaf, source part s) share the TARGET tiles of the leaf (block r takes
     * tiles r, r + R, ...). A target's sum runs over the same sources in the same order whichever block
     * holds it, so the result does not depend on R (unlike p2p_split S, which splits the sources). */
    const int T = FMM_P2P_TILE, tid = threadIdx.x, S = d.p2p_split;
    const int c = c0 + blockIdx.x / (S * R), s = (blockIdx.x % (S * R)) % S, rr = (blockIdx.x % (S * R)) / S;
    __shared__ double sx[FMM_P2P_TILE], sy[FMM_P2P_TILE], sz[FMM_P2P_TILE], sq[FMM_P2P_TILE];
    __shared__ uint64_t sX[MIXED ? FMM_P2P_TILE : 1], sY[MIXED ? FMM_P2P_TILE : 1], sZ[MIXED ? FMM_P2P_TILE : 1];
    const int start = d.leaf_start[c], cnt = d.leaf_start[c + 1] - start, ws = d.ws, W = 2 * ws + 1;
    const float rmin2f = (float)rmin2, inv_rmin2f = (float)(1.0 / rmin2);
    int q0, q1;
    fmmg_p2p_range(ws, S, s, &q0, &q1);
    for (int r0 = rr * T; r0 < cnt; r0 += R * T) {
        const int k = start + r0 + tid, valid = r0 + tid < cnt;
        double xi[3] = { 0, 0, 0 }, f[4] = { 0, 0, 0, 0 };
        uint64_t Xi[3] = { 0, 0, 0 };
        float qg = 0.0f;
        if (valid) {
            for (int a = 0; a < 3; a++) xi[a] = d.u[3 * k + a];
            if (MIXED) { for (int a = 0; a < 3; a++) Xi[a] = d.X[3 * k + a]; qg = (float)(gamma * d.qs[k]); }
        }
        for (int q = q0; q < q1; q++) {
            const int ox = q / (W * W) - ws, oy = (q / W) % W - ws, oz = q % W - ws;
            int sc; double sh[3];
            if (!fmmg_neighbour(&d, c, ox, oy, oz, &sc, sh)) continue;      /* block-uniform */
            const float shL[3] = { (float)sh[0], (float)sh[1], (float)sh[2] };
            const int js = d.leaf_start[sc], jn = d.leaf_start[sc + 1], self = !ox && !oy && !oz;
            for (int j0 = js; j0 < jn; j0 += T) {
                const int m = jn - j0 < T ? jn - j0 : T;
                __syncthreads();
                if (tid < m) {
                    int j = j0 + tid;
                    sq[tid] = d.qs[j];
                    if (MIXED) { sX[tid] = d.X[3 * j]; sY[tid] = d.X[3 * j + 1]; sZ[tid] = d.X[3 * j + 2]; }
                    else { sx[tid] = d.u[3 * j]; sy[tid] = d.u[3 * j + 1]; sz[tid] = d.u[3 * j + 2]; }
                }
                __syncthreads();
                if (valid) {
                    if (MIXED == 1) {
                        float pf[3];
                        fmmg_p2p_tile32(sX, sY, sZ, 1, sq, m, j0, k, self, Xi, qg, d.scale64, d.K > 1 ? d.scale64z : d.scale64,
                                        rmin2f, inv_rmin2f, pf);
                        f[0] += pf[0]; f[1] += pf[1]; f[2] += pf[2];
                    } else if (MIXED == 2) {
                        float pf[3];
                        fmmg_p2p_tile32s(sX, sY, sZ, 1, sq, m, j0, k, self, Xi, qg, &d, shL, rmin2f, inv_rmin2f, pf);
                        f[0] += pf[0]; f[1] += pf[1]; f[2] += pf[2];
                    } else {
                        fmmg_p2p_tile64(sx, sy, sz, 1, sq, m, j0, k, self, xi, sh, d.qs[k], rmin2, gamma, want_pe, f);
                    }
                }
            }
        }
        if (valid) {
            if (S == 1) fmmg_p2p_final(&d, k, f, gamma, want_pe);
            else {
                double *pp = d.p2p_part + ((size_t)s * d.n + k) * 4;
                pp[0] = f[0]; pp[1] = f[1]; pp[2] = f[2]; pp[3] = f[3];
            }
        }
    }
}
__global__ void k_p2p_reduce(FmmDev d, double gamma, int want_pe, int c0, int c1)
{
    const int k0 = d.leaf_start[c0], k1 = d.leaf_start[c1];     /* md-sim-61: own range, as k_l2p */
    for (int k = k0 + blockIdx.x * blockDim.x + threadIdx.x; k < k1; k += gridDim.x * blockDim.x)
        fmmg_p2p_reduce(&d, k, gamma, want_pe);
}
/* md-sim-58: sorted results (all GPUs' slices gathered on the primary) to the original order */
__global__ void k_scatter(FmmDev d, const double *fs, int want_pe)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= d.n) return;
    int i = d.perm_s[k];
    d.fx[i] = fs[4 * (size_t)k]; d.fy[i] = fs[4 * (size_t)k + 1]; d.fz[i] = fs[4 * (size_t)k + 2];
    if (want_pe) d.pe[i] = fs[4 * (size_t)k + 3];
}

/* md-sim-67: forces only, 3 doubles per sorted particle (the MPI exchange of a call without potentials) */
__global__ void k_pack3(const double *fs, double *x, int k0, int k1)
{
    int k = k0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= k1) return;
    x[3 * (size_t)k] = fs[4 * (size_t)k]; x[3 * (size_t)k + 1] = fs[4 * (size_t)k + 1]; x[3 * (size_t)k + 2] = fs[4 * (size_t)k + 2];
}
__global__ void k_scatter3(FmmDev d, const double *x)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= d.n) return;
    int i = d.perm_s[k];
    d.fx[i] = x[3 * (size_t)k]; d.fy[i] = x[3 * (size_t)k + 1]; d.fz[i] = x[3 * (size_t)k + 2];
}

extern "C" int gpu_fmm_active(void) { return g.on; }
extern "C" void gpu_fmm_set_timing(int on) { g.timing = on; }
extern "C" void gpu_fmm_set_mixed(int on) { g.mixed = on; }
extern "C" void gpu_fmm_set_smallbox_fp64(int on) { g.smallbox_req = on; }
extern "C" void gpu_fmm_get_timing(double t[6]) { for (int i = 0; i < 6; i++) t[i] = g.t[i]; }
/* md-sim-60: stages of GPU h in the last timed multi-GPU call (h < gpu_fmm_gpus()); t[6] as gpu_fmm_get_timing.
 * Returns the whole call as seen by GPU 0 (its start -> end of gather + scatter), or -1 if not multi-GPU. */
extern "C" int gpu_fmm_p2p_tsplit(int h) { return (h >= 0 && h < MD_MAX_GPUS) ? gs[h].p2p_tsplit : 0; }
extern "C" void gpu_fmm_set_bg_old(int on) { gs[0].bg_old = on; }
extern "C" int gpu_fmm_gpus(void) { return gs[0].mg > 1 ? gs[0].mg : 1; }
extern "C" double gpu_fmm_get_timing_gpu(int h, double t[6])
{
    for (int i = 0; i < 6; i++) t[i] = (h >= 0 && h < MD_MAX_GPUS) ? gs[h].t[i] : 0.0;
    return gs[0].mg > 1 ? gs[0].t_call : -1.0;
}
extern "C" double gpu_fmm_p2m_ms(void) { return g.t_p2m; }
extern "C" void gpu_fmm_set_p2m_old(int on) { g.p2m_old = on; }
static int g_aspect = 1;   /* md-sim-85: K roots along z (gpu_fmm_set_aspect), for the following gpu_fmm_init calls */
extern "C" void gpu_fmm_set_aspect(int K) { g_aspect = K > 1 ? K : 1; }
extern "C" int gpu_fmm_aspect(void) { return g_aspect; }
static int kbits(int K) { int b = 0; while ((1 << b) < K) b++; return b; }   /* bits for the z root index */

static int init_one(const GpuCtx *ctx, int p, int ws, int periodic, double L, int lev)
{
    if (p < 1 || p > FMM_GPU_PMAX || ws < 1 || ws > 2 || lev < 0 || lev > 7) {
        fprintf(stderr, "Error: GPU FMM needs 1 <= fmm_p <= %d, fmm_ws 1 or 2, 0 <= level <= 7 (got p=%d ws=%d level=%d)\n",
                FMM_GPU_PMAX, p, ws, lev);
        return -1;
    }
    int n = ctx->n;
    const int K = periodic ? g_aspect : 1;
    if (fmmg_build_tables_box(&g.tb, p, ws, periodic, periodic ? L : 1.0, K, lev)) return -1;
    FmmDev *d = &g.d;
    memset(d, 0, sizeof(*d));
    d->n = n; d->p = p; d->ws = ws; d->periodic = periodic; d->lev = lev; d->nside = 1 << lev;
    d->nleaf = d->nside * d->nside * d->nside * K; d->nc = g.tb.nc; d->nc2 = g.tb.nc2; d->ns_off = g.tb.ns_off;
    d->nc_total = g.tb.nc_total; d->L = L; d->hleaf = L / d->nside;
    d->K = K; d->Lz = L * K;   /* md-sim-85 */
    d->scale64z = (float)(d->Lz * MD_TWO_POW_M64);
    d->Lzf = (float)d->Lz; d->invLzf = (float)(1.0 / d->Lz); d->scale40z = (float)(d->Lz / 16777216.0);
    d->x = ctx->d_pos_x; d->y = ctx->d_pos_y; d->z = ctx->d_pos_z; d->q = ctx->d_charge;
    d->fx = ctx->d_frc_x; d->fy = ctx->d_frc_y; d->fz = ctx->d_frc_z; d->pe = ctx->d_pe;
    size_t noff = (size_t)d->ns_off * d->ns_off * d->ns_off, P2 = 2 * p + 1;
    CK(cudaMalloc(&d->key, sizeof(int) * n)); CK(cudaMalloc(&d->perm, sizeof(int) * n));
    CK(cudaMalloc(&d->key_s, sizeof(int) * n)); CK(cudaMalloc(&d->perm_s, sizeof(int) * n));
    CK(cudaMalloc(&d->ub, sizeof(double) * (3 * (size_t)n + 3)));
    CK(cudaMalloc(&d->u, sizeof(double) * 3 * (size_t)n)); CK(cudaMalloc(&d->qs, sizeof(double) * n));
    CK(cudaMalloc(&d->leaf_start, sizeof(int) * (d->nleaf + 1)));
    CK(cudaMalloc(&d->M, sizeof(fmm_c) * d->nc * (size_t)d->nc_total));
    CK(cudaMalloc(&d->Lc, sizeof(fmm_c) * d->nc * (size_t)d->nc_total));
    CK(cudaMalloc(&d->bg, sizeof(double) * 5 * (d->nleaf + 1)));
    CK(cudaMalloc(&d->phi, sizeof(double) * n)); CK(cudaMalloc(&d->grad, sizeof(double) * 3 * (size_t)n));
    CK(cudaMalloc(&d->X, sizeof(uint64_t) * 3 * (size_t)n));
    CK(cudaMalloc(&g.d_fscr, sizeof(double) * 3 * (size_t)n));
    CK(cudaMalloc(&d->Mf, sizeof(fmm_cf) * d->nc * (size_t)d->nc_total));
    CK(cudaMalloc(&g.d_Itf, sizeof(fmm_cf) * noff * d->nc2));
    CK(cudaMemcpy(g.d_Itf, g.tb.Itf, sizeof(fmm_cf) * noff * d->nc2, cudaMemcpyHostToDevice));
    d->Itf = g.d_Itf;
    d->scale64 = (float)(L * MD_TWO_POW_M64);
    d->Lf = (float)L; d->invLf = (float)(1.0 / L); d->scale40 = (float)(L / 16777216.0);
    d->p2p_split = fmmg_p2p_split_count(n, d->nleaf, ws);
    {   /* A/B switches for tests/bench_level only (not for production runs) */
        const char *e = getenv("MD_FMM_P2P_SPLIT");
        if (e && atoi(e) > 0) d->p2p_split = atoi(e) < 125 ? atoi(e) : 125;
        e = getenv("MD_FMM_SMALLBOX_FP64");     /* bench override; otherwise the requested mode */
        g.smallbox_fp64 = e ? atoi(e) > 0 : g.smallbox_req;
    }
    d->p2p_part = NULL;
    if (d->p2p_split > 1) CK(cudaMalloc(&d->p2p_part, sizeof(double) * 4 * (size_t)n * d->p2p_split));
    CK(cudaMalloc(&g.d_lev_off, sizeof(int) * (lev + 2)));
    CK(cudaMalloc(&g.d_Rtab, sizeof(fmm_c) * 8 * d->nc));
    CK(cudaMalloc(&g.d_Itab, sizeof(fmm_c) * noff * d->nc2));
    CK(cudaMalloc(&g.d_T, sizeof(fmm_c) * d->nc2 * (size_t)K));
    CK(cudaMalloc(&g.d_rs, sizeof(double) * (lev + 1) * P2)); CK(cudaMalloc(&g.d_is, sizeof(double) * (lev + 1) * P2));
    CK(cudaMemcpy(g.d_lev_off, g.tb.lev_off, sizeof(int) * (lev + 2), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g.d_Rtab, g.tb.Rtab, sizeof(fmm_c) * 8 * d->nc, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g.d_Itab, g.tb.Itab, sizeof(fmm_c) * noff * d->nc2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g.d_T, g.tb.T, sizeof(fmm_c) * d->nc2 * (size_t)K, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g.d_rs, g.tb.rs, sizeof(double) * (lev + 1) * P2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g.d_is, g.tb.is, sizeof(double) * (lev + 1) * P2, cudaMemcpyHostToDevice));
    d->lev_off = g.d_lev_off; d->Rtab = g.d_Rtab; d->Itab = g.d_Itab; d->T = g.d_T; d->rs = g.d_rs; d->is = g.d_is;
    int end_bit = 3 * lev + kbits(K) > 0 ? 3 * lev + kbits(K) : 1;
    CK(cub::DeviceRadixSort::SortPairs(NULL, g.cub_bytes, d->key, d->key_s, d->perm, d->perm_s, n, 0, end_bit));
    CK(cudaMalloc(&g.d_cub, g.cub_bytes));
    for (int i = 0; i < 8; i++) CK(cudaEventCreate(&g.ev[i]));
    { int dv = 0; cudaGetDevice(&dv); cudaDeviceGetAttribute(&g.nsm, cudaDevAttrMultiProcessorCount, dv); }
    g.on = 1;
    return 0;
}

/* md-sim-58: the primary state on the current device, and with gpu_multi on (gpu_count > 1) one
 * replica per helper GPU built on its copies of positions and charges. The target leaves are split
 * into slabs of whole x columns (leaf index c = (ix ns + iy) ns + iz), ns h / G <= ix < ns (h + 1) / G. */
extern "C" int gpu_fmm_init(const GpuCtx *ctx, int p, int ws, int periodic, double L, int lev)
{
    gpu_fmm_free();
    const int G = gpu_multi_count(), ns = 1 << lev;
    const int NR = g_mpi_use ? md_mpi_size() : 1, R0 = g_mpi_use ? md_mpi_rank() : 0, GG = G * NR;
    gi = 0;
    CK(cudaGetDevice(&gs[0].dev));
    if (GG > 1 && !periodic) {
        fprintf(stderr, "Error: the GPU FMM over several GPUs is periodic only\n");
        return -1;
    }
    if (GG > 1 && g_aspect > 1) {   /* md-sim-85 */
        fprintf(stderr, "Error: the GPU FMM with box_aspect > 1 runs on one GPU in this version\n");
        return -1;
    }
    if (init_one(ctx, p, ws, periodic, L, lev)) return -1;
    gs[0].xa = 0; gs[0].xb = ns;
    if (GG <= 1) return 0;
    /* slabs: Ge = min(GG, ns) of the GG = ranks x G GPUs get ns s / Ge <= ix < ns (s + 1) / Ge (global slot
     * s = rank G + h); with fewer x columns than GPUs (small levels) the last ones get none. A primary
     * without a slab still sorts the particles and builds leaf_start (it scatters the gathered results). */
    const int Ge = GG < ns ? GG : ns;
#define FMM_COL(s_) ((s_) < Ge ? (int)((long long)ns * (s_) / Ge) : ns)
    for (int h = 0; h < G; h++) {
        gs[h].xa = FMM_COL(R0 * G + h);
        gs[h].xb = FMM_COL(R0 * G + h + 1);
    }
    if (NR > 1) {
        g_nr = NR; g_r0 = R0;
        g_rx = (int *)malloc(sizeof(int) * (NR + 1));
        g_off = (long long *)malloc(sizeof(long long) * NR);
        g_cnt = (long long *)malloc(sizeof(long long) * NR);
        for (int r = 0; r <= NR; r++) g_rx[r] = FMM_COL(r * G);
        /* md-sim-65: MD_MPI_CUDA_AWARE=1 hands the device buffer to MPI (Cray MPICH: also
         * MPICH_GPU_SUPPORT_ENABLED=1 and the GTL library linked) */
        const char *ca = getenv("MD_MPI_CUDA_AWARE");
        int want_ca = ca && atoi(ca) > 0;
        if (want_ca) {
            const char *m = getenv("MPICH_GPU_SUPPORT_ENABLED"), *o = getenv("OMPI_MCA_opal_cuda_support");
            if (!((m && atoi(m) > 0) || (o && strcmp(o, "true") == 0))) {
                if (R0 == 0) fprintf(stderr, "Warning: MD_MPI_CUDA_AWARE=1 without MPICH_GPU_SUPPORT_ENABLED=1 (or "
                                             "OMPI_MCA_opal_cuda_support=true): exchange through host memory\n");
                want_ca = 0;
            }
        }
        g_cuda_aware = md_mpi_max_int(want_ca) && !md_mpi_max_int(!want_ca);   /* all ranks or none */
        if (!g_cuda_aware) {
            g_hpinned = cudaMallocHost(&g_hbuf, sizeof(double) * 4 * (size_t)ctx->n) == cudaSuccess;
            if (!g_hpinned) { cudaGetLastError(); g_hbuf = (double *)malloc(sizeof(double) * 4 * (size_t)ctx->n); }
        }
        {   /* md-sim-67: exchange mode, the same on all ranks (rank 0's environment) */
            const char *m = getenv("MD_MPI_EXCHANGE"), *cm = getenv("MD_MPI_CHUNK_MB");
            /* md-sim-68: p2p is the default (GH200 cluster, cray-mpich 9.1.0: MPI_Allgatherv 2-4 GB/s, p2p 39-45 GB/s) */
            int p2p = !(m && strcmp(m, "allgatherv") == 0);
            if (m && *m && strcmp(m, "p2p") != 0 && strcmp(m, "allgatherv") != 0 && R0 == 0)
                fprintf(stderr, "Warning: MD_MPI_EXCHANGE=%s unknown (p2p | allgatherv): p2p\n", m);
            double mb = cm ? atof(cm) : 0.0;
            g_p2p = md_mpi_bcast_int(p2p);
            g_chunk = (long long)md_mpi_bcast_double(mb > 0.0 ? mb * 1048576.0 / 8.0 : 0.0);
            if (g_chunk < 0) g_chunk = 0;
        }
        if (cudaMalloc(&g_dx, sizeof(double) * 3 * (size_t)ctx->n) != cudaSuccess) { cudaGetLastError(); g_dx = NULL; }
        if (!g_rx || !g_off || !g_cnt || (!g_cuda_aware && !g_hbuf) || !g_dx) {
            fprintf(stderr, "Error: GPU FMM over MPI: out of host memory\n");
            gpu_fmm_free(); return -1;
        }
    }
#undef FMM_COL
    for (int h = 1; h < G; h++) {
        const GpuPart *q = gpu_multi_part(h);
        GpuCtx v;
        memset(&v, 0, sizeof(v));
        v.n = ctx->n; v.block_size = ctx->block_size;
        v.d_pos_x = q->pos_x; v.d_pos_y = q->pos_y; v.d_pos_z = q->pos_z; v.d_charge = q->charge;
        v.d_frc_x = q->frc_x; v.d_frc_y = q->frc_y; v.d_frc_z = q->frc_z; v.d_pe = q->pe;
        if (gpu_multi_select(h)) { gi = 0; return -1; }
        gi = h;
        g.mixed = gs[0].mixed; g.smallbox_req = gs[0].smallbox_req; g.p2m_old = gs[0].p2m_old; g.dev = q->dev;
        const int xa = g.xa, xb = g.xb;                 /* init_one keeps them, but be explicit */
        int bad = init_one(&v, p, ws, periodic, L, lev);
        g.xa = xa; g.xb = xb;
        gi = 0;
        if (bad) { gpu_multi_select(0); gpu_fmm_free(); return -1; }
    }
    for (int h = 0; h < G; h++) {
        if (gpu_multi_select(h)) { gpu_fmm_free(); return -1; }
        if (cudaMalloc(&gs[h].d_fsort, sizeof(double) * 4 * (size_t)ctx->n) != cudaSuccess) {
            fprintf(stderr, "Error: GPU FMM over %d GPUs: out of memory on GPU %d\n", G, h);
            gpu_multi_select(0); gpu_fmm_free(); return -1;
        }
    }
    gpu_multi_select(0);
    gs[0].mg = G;
    return 0;
}

/* md-sim-64: the x columns this rank computes (all of them without MPI) */
extern "C" void gpu_fmm_rank_columns(int *xa, int *xb)
{
    const int ns = gs[0].d.nside;
    *xa = g_nr > 1 ? g_rx[g_r0] : 0;
    *xb = g_nr > 1 ? g_rx[g_r0 + 1] : ns;
}

extern "C" int gpu_fmm_set_box(double L, const double origin[3])
{
    if (!g.on || gs[0].mg > 1) return -1;     /* free space: one GPU only */
    g.d.L = L; g.d.hleaf = L / g.d.nside;
    g.d.Lf = (float)L; g.d.invLf = (float)(1.0 / L); g.d.scale40 = (float)(L / 16777216.0);
    fmmg_level_scales(&g.tb, L);
    size_t P2 = 2 * g.d.p + 1;
    CK(cudaMemcpy(g.d_rs, g.tb.rs, sizeof(double) * (g.d.lev + 1) * P2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g.d_is, g.tb.is, sizeof(double) * (g.d.lev + 1) * P2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g.d.ub + 3 * (size_t)g.d.n, origin, 3 * sizeof(double), cudaMemcpyHostToDevice));
    return 0;
}

static void free_one(void)
{
    if (!g.on) return;
    FmmDev *d = &g.d;
    cudaFree(d->key); cudaFree(d->perm); cudaFree(d->key_s); cudaFree(d->perm_s); cudaFree(d->ub); cudaFree(d->u);
    cudaFree(d->qs); cudaFree(d->leaf_start); cudaFree(d->M); cudaFree(d->Lc); cudaFree(d->bg); cudaFree(d->phi);
    cudaFree(d->grad); cudaFree(d->X); cudaFree(d->p2p_part); cudaFree(d->Mf); cudaFree(g.d_Itf); cudaFree(g.d_lev_off); cudaFree(g.d_Rtab); cudaFree(g.d_Itab); cudaFree(g.d_T);
    cudaFree(g.d_rs); cudaFree(g.d_is); cudaFree(g.d_cub); cudaFree(g.d_fscr); cudaFree(g.d_fsort);
    for (int i = 0; i < 8; i++) cudaEventDestroy(g.ev[i]);
    fmmg_free_tables(&g.tb);
}

/* md-sim-58: frees every GPU's state (each on its own device; the device ids are kept in the states,
 * so this works after gpu_multi_free too). Keeps the settings mixed and smallbox_req. */
extern "C" void gpu_fmm_free(void)
{
    int orig = 0, cur, switched = 0;
    cudaGetDevice(&orig);
    cur = orig;
    for (int h = MD_MAX_GPUS - 1; h >= 0; h--) {      /* also after a partly failed multi-GPU init */
        if (!gs[h].on && !gs[h].d_fsort) continue;
        if (gs[h].dev != cur) { cudaSetDevice(gs[h].dev); cur = gs[h].dev; switched = 1; }
        gi = h;
        if (gs[h].on) free_one();
        else cudaFree(gs[h].d_fsort);
    }
    if (switched) cudaSetDevice(gs[0].on ? gs[0].dev : orig);
    gi = 0;
    mpi_free();
    int keep_mixed = gs[0].mixed, keep_sb = gs[0].smallbox_req;
    memset(gs, 0, sizeof(gs));
    gs[0].mixed = keep_mixed;
    gs[0].smallbox_req = keep_sb;
}

/* The kernel sequence on the current device (state g) for the target leaves in the x slabs
 * xa <= ix < xb (one GPU: 0 .. nside). The tree, the upward pass and the background are built
 * whole on every GPU (the same values everywhere); M2L/L2L for the cells over those slabs (the
 * ancestors of the target leaves), L2P and P2P for the target leaves only. */
static int launch(FmmDev d, double rmin2, double gamma, int want_pe, int xa, int xb)
{
    if (md_rmin2_attract_sync() != 0) return -1;   /* md-sim-82 */
    const int B = 128, n = d.n, nb = (n + B - 1) / B, ns = d.nside, K = fmmg_K(&d), nsz = ns * K;
    const int nh = FMM_NH(d.p), tb = nh < 256 ? ((nh + 31) / 32) * 32 : 256;
    const int tbf = d.nc < 256 ? ((d.nc + 31) / 32) * 32 : 256;
    const int tim = gs[0].timing;   /* md-sim-60: every GPU records its own stages (events of its state) */
    d.mixed_m2l = g.mixed && d.periodic && !want_pe;
    d.mixed_p2p = (g.mixed && d.periodic && !want_pe) ? (d.nside >= 2 * (d.ws + 1) ? 1 : (g.smallbox_fp64 ? 0 : 2)) : 0;
    int end_bit = 3 * d.lev + kbits(K) > 0 ? 3 * d.lev + kbits(K) : 1;
    if (tim) cudaEventRecord(g.ev[0]);
    k_keys<<<nb, B>>>(d);
    CK(cub::DeviceRadixSort::SortPairs(g.d_cub, g.cub_bytes, d.key, d.key_s, d.perm, d.perm_s, n, 0, end_bit));
    k_gather<<<nb, B>>>(d);
    k_leafstart<<<(d.nleaf + 1 + B - 1) / B, B>>>(d);
    if (tim) cudaEventRecord(g.ev[1]);
    if (xb <= xa) {      /* md-sim-64: a primary without target leaves (more GPUs than x columns) */
        if (tim) for (int i = 2; i <= 6; i++) cudaEventRecord(g.ev[i]);
        CK(cudaGetLastError());
        return 0;
    }
    if (g.p2m_old || tb < nh) k_p2m<<<d.nleaf, tb>>>(d);
    else {
        const int T = nh <= 64 ? 32 : (nh <= 128 ? 16 : 8);
        k_p2m_fast<<<d.nleaf, tb, sizeof(double) * 2 * (size_t)T * nh>>>(d, T);
    }
    if (tim) cudaEventRecord(g.ev[6]);
    for (int l = d.lev - 1; l >= 0; l--) k_m2m<<<K << (3 * l), tb>>>(d, l);
    if (d.mixed_m2l) for (int l = 1; l <= d.lev; l++) k_mf<<<K << (3 * l), tbf>>>(d, l);
    if (tim) cudaEventRecord(g.ev[2]);
    k_root<<<K, tb>>>(d);
    const size_t m2l_sh = sizeof(double) * 2 * FMM_M2L_GROUPS * nh;
    const long long leaf_cells = (long long)(xb - xa) * (1 << d.lev) * ((1 << d.lev) * K);
    const int one = d.lev >= 1 && d.lev <= FMM_M2L_MAXLEV &&
                    (g_m2l_mode == 2 || (g_m2l_mode == 0 && leaf_cells <= (long long)FMM_M2L_ONE_PER_SM * (g.nsm > 0 ? g.nsm : 1)));
    g_m2l_last_one = one;
    if (!one) {
        for (int l = 1; l <= d.lev; l++) {
            const int sh = d.lev - l, nl = 1 << l, nlz = nl * K;
            const int la = xa >> sh, lb = ((xb - 1) >> sh) + 1;          /* x columns of the ancestors */
            k_m2l<<<(lb - la) * nl * nlz, 32 * FMM_M2L_GROUPS, m2l_sh>>>(d, l, la * nl * nlz);
        }
    } else if (d.lev >= 1) {   /* md-sim-69: one M2L launch for all levels, then the L2L level by level */
        M2LPlan pl;
        memset(&pl, 0, sizeof(pl));
        int nbk = 0;
        for (int l = 1; l <= d.lev; l++) {
            const int sh = d.lev - l, nl = 1 << l, nlz = nl * K;
            const int la = xa >> sh, lb = ((xb - 1) >> sh) + 1;
            pl.l[pl.n] = l; pl.c0[pl.n] = la * nl * nlz; pl.b0[pl.n] = nbk;
            nbk += (lb - la) * nl * nlz;
            pl.n++;
        }
        pl.b0[pl.n] = nbk;
        k_m2l_all<<<nbk, 32 * FMM_M2L_GROUPS, m2l_sh>>>(d, pl);
        for (int i = 0; i < pl.n; i++) {
            const int ncell = pl.b0[i + 1] - pl.b0[i];
            const long long work = (long long)ncell * nh;
            const int nbl = (int)((work + 255) / 256 < 4096 ? (work + 255) / 256 : 4096);
            k_l2l<<<nbl, 256>>>(d, pl.l[i], pl.c0[i], ncell);
        }
    }
    if (tim) cudaEventRecord(g.ev[3]);
    const int c0 = xa * ns * nsz, c1 = xb * ns * nsz;
    if (d.periodic) {
        k_bgleaf<<<(d.nleaf + B - 1) / B, B>>>(d);
        if (gs[0].bg_old) k_bgtotal<<<1, 1>>>(d);             /* md-sim-61 and earlier (bench A/B) */
        else k_bgtotal_fast<<<1, 256>>>(d);
    }
    /* md-sim-61: own sorted range only; the grid covers that share of n with a margin (grid-stride) */
    const int nbs = (c0 == 0 && c1 == d.nleaf) ? nb
                  : (int)(((long long)n * (xb - xa) / ns + (long long)n / 8 + B - 1) / B) + 1;
    if (d.p <= 8) k_l2p<8><<<nbs, B>>>(d, c0, c1);
    else if (d.p <= 12) k_l2p<12><<<nbs, B>>>(d, c0, c1);
    else k_l2p<FMM_GPU_PMAX><<<nbs, B>>>(d, c0, c1);
    if (tim) cudaEventRecord(g.ev[4]);
    /* md-sim-61: target split R when this GPU has few P2P blocks (fewer than 8 per SM) and the leaves
     * hold more than one tile of targets; MD_FMM_P2P_TSPLIT forces R (bench). Results do not depend on R. */
    int R = 1;
    {
        const long long blocks = (long long)(c1 - c0) * d.p2p_split, want = 8LL * (g.nsm > 0 ? g.nsm : 1);
        const int tiles = (int)(((long long)n / d.nleaf + FMM_P2P_TILE - 1) / FMM_P2P_TILE);   /* per average leaf */
        if (blocks < want && tiles > 1) { R = (int)((want + blocks - 1) / blocks); if (R > tiles) R = tiles; }
        const char *e = getenv("MD_FMM_P2P_TSPLIT");
        if (e && atoi(e) > 0) R = atoi(e) < 64 ? atoi(e) : 64;
    }
    g.p2p_tsplit = R;
    const int np2p = (c1 - c0) * d.p2p_split * R;
    if (d.mixed_p2p == 1) k_p2p<1><<<np2p, FMM_P2P_TILE>>>(d, rmin2, gamma, want_pe, c0, R);
    else if (d.mixed_p2p == 2) k_p2p<2><<<np2p, FMM_P2P_TILE>>>(d, rmin2, gamma, want_pe, c0, R);
    else k_p2p<0><<<np2p, FMM_P2P_TILE>>>(d, rmin2, gamma, want_pe, c0, R);
    if (d.p2p_split > 1) k_p2p_reduce<<<nbs, B>>>(d, gamma, want_pe, c0, c1);
    if (tim) cudaEventRecord(g.ev[5]);
    CK(cudaGetLastError());
    return 0;
}

static void read_timing(void)
{
    if (!gs[0].timing) return;
    const int G = gs[0].mg > 1 ? gs[0].mg : 1;
    float ms;
    for (int h = 0; h < G; h++) {           /* each GPU's events on its own device */
        FmmState *q = &gs[h];
        if (h > 0 && q->xb <= q->xa) { for (int i = 0; i < 6; i++) q->t[i] = 0.0; continue; }
        if (G > 1) cudaSetDevice(q->dev);
        for (int i = 0; i < 5; i++) { cudaEventElapsedTime(&ms, q->ev[i], q->ev[i + 1]); q->t[i] = ms; }
        cudaEventElapsedTime(&ms, q->ev[0], q->ev[5]); q->t[5] = ms;
        cudaEventElapsedTime(&ms, q->ev[1], q->ev[6]); q->t_p2m = ms;
    }
    if (G > 1) { cudaSetDevice(gs[0].dev); cudaEventElapsedTime(&ms, gs[0].ev[0], gs[0].ev[7]); gs[0].t_call = ms; }
}

/* md-sim-58: the force (or potential) call over the GPUs of gpu_multi (docs/MULTI_GPU.txt B1).
 *   1. positions of the primary -> every helper (charges are pushed at set-up and by gpu_set_charges)
 *   2. every GPU: launch() for its x slabs, results in sorted order into its d_fsort
 *   3. the helpers' slices [leaf_start[c0], leaf_start[c1]) of d_fsort -> the primary's d_fsort
 *      (all GPUs sort the same keys the same way, so the sorted order is the same everywhere)
 *   4. the primary scatters d_fsort to the original order (forces, or the scratch of a potential call)
 * Every value is computed by the same function in the same order as on one GPU: bit-identical. */
static int run_multi(GpuCtx *ctx, double rmin2, double gamma, int want_pe)
{
    const int G = gs[0].mg, n = ctx->n, B = 128, nb = (n + B - 1) / B;
    const size_t bytes = (size_t)n * sizeof(double);
    for (int h = 1; h < G; h++) {
        const GpuPart *q = gpu_multi_part(h);
        if (gpu_multi_push(h, q->pos_x, ctx->d_pos_x, bytes) || gpu_multi_push(h, q->pos_y, ctx->d_pos_y, bytes) ||
            gpu_multi_push(h, q->pos_z, ctx->d_pos_z, bytes)) return -1;
    }
    for (int h = G - 1; h >= 0; h--) {                 /* helpers first: the primary ends up current */
        if (gpu_multi_select(h)) { gi = 0; return -1; }
        gi = h;
        FmmDev d = g.d;
        if (h == 0) { d.x = ctx->d_pos_x; d.y = ctx->d_pos_y; d.z = ctx->d_pos_z; d.q = ctx->d_charge; }
        else {
            const GpuPart *q = gpu_multi_part(h);
            d.x = q->pos_x; d.y = q->pos_y; d.z = q->pos_z; d.q = q->charge;
        }
        d.fsort = g.d_fsort;
        int bad = (h == 0 || g.xb > g.xa) ? launch(d, rmin2, gamma, want_pe, g.xa, g.xb) : 0;   /* md-sim-64: primary always */
        gi = 0;
        if (bad) { gpu_multi_select(0); return -1; }
    }
    const int ns = gs[0].d.nside;
    for (int h = 1; h < G; h++) {
        if (gs[h].xb <= gs[h].xa) continue;
        int k[2];
        CK(cudaMemcpy(&k[0], gs[0].d.leaf_start + gs[h].xa * ns * ns, sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&k[1], gs[0].d.leaf_start + gs[h].xb * ns * ns, sizeof(int), cudaMemcpyDeviceToHost));
        if (k[1] > k[0] &&
            gpu_multi_pull(h, gs[0].d_fsort + 4 * (size_t)k[0], gs[h].d_fsort + 4 * (size_t)k[0],
                           sizeof(double) * 4 * (size_t)(k[1] - k[0]))) return -1;
    }
    /* md-sim-64: the ranks exchange their sorted slices through host memory (no CUDA-aware MPI needed):
     * own slice D2H, MPI_Allgatherv in place, the other slices H2D. The sorted order is the same on every
     * rank (same keys, same sort), so after this every primary holds the same d_fsort as one GPU would. */
    g_t_mpi = 0.0;
    const int w = (g_nr > 1 && !want_pe) ? 3 : 4;       /* md-sim-67: doubles per particle exchanged */
    double *dxb = (w == 3) ? g_dx : gs[0].d_fsort;     /* device buffer of the exchange, stride w */
    if (g_nr > 1) {
        /* md-sim-65: host clock in parts (see g_mpi_sum); the barrier only separates the wait for the
         * slowest rank from the transfer (MPI_Allgatherv would wait there anyway) */
        double t[6];
        t[0] = now_ms();
        CK(cudaDeviceSynchronize());
        t[1] = now_ms();
        for (int r = 0; r < g_nr; r++) {
            int k[2];
            CK(cudaMemcpy(&k[0], gs[0].d.leaf_start + (size_t)g_rx[r] * ns * ns, sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&k[1], gs[0].d.leaf_start + (size_t)g_rx[r + 1] * ns * ns, sizeof(int), cudaMemcpyDeviceToHost));
            g_off[r] = (long long)w * k[0];
            g_cnt[r] = (long long)w * (k[1] - k[0]);
        }
        const long long o = g_off[g_r0], c = g_cnt[g_r0], all = (long long)w * n;
        if (w == 3 && c > 0) {
            k_pack3<<<(int)((c / 3 + B - 1) / B), B>>>(gs[0].d_fsort, g_dx, (int)(o / 3), (int)((o + c) / 3));
            CK(cudaGetLastError());
        }
        double *xb = g_cuda_aware ? dxb : g_hbuf;
        if (!g_cuda_aware && c > 0)
            CK(cudaMemcpy(g_hbuf + o, dxb + o, sizeof(double) * (size_t)c, cudaMemcpyDeviceToHost));
        else if (g_cuda_aware)
            CK(cudaDeviceSynchronize());
        t[2] = now_ms();
        md_mpi_barrier();
        t[3] = now_ms();
        if ((g_p2p ? md_mpi_exchange_p2p_d(xb, g_off, g_cnt, g_chunk) : md_mpi_allgatherv_d(xb, g_off, g_cnt)) != 0) {
            fprintf(stderr, "Error: GPU FMM: MPI exchange (%s) of the results failed\n", g_p2p ? "p2p" : "MPI_Allgatherv");
            return -1;
        }
        t[4] = now_ms();
        g_bytes = (long long)sizeof(double) * (all - c);
        if (!g_cuda_aware) {
            if (o > 0) CK(cudaMemcpy(dxb, g_hbuf, sizeof(double) * (size_t)o, cudaMemcpyHostToDevice));
            if (o + c < all)
                CK(cudaMemcpy(dxb + o + c, g_hbuf + o + c, sizeof(double) * (size_t)(all - o - c), cudaMemcpyHostToDevice));
        }
        t[5] = now_ms();
        for (int i = 0; i < 5; i++) g_mpi_sum[i] += t[i + 1] - t[i];
        g_mpi_sum[5] += 1.0;
        g_t_mpi = t[5] - t[1];
    }
    FmmDev d = gs[0].d;
    d.fx = ctx->d_frc_x; d.fy = ctx->d_frc_y; d.fz = ctx->d_frc_z; d.pe = ctx->d_pe;
    if (want_pe) { d.fx = gs[0].d_fscr; d.fy = gs[0].d_fscr + (size_t)n; d.fz = gs[0].d_fscr + 2 * (size_t)n; }  /* md-sim-53 */
    if (w == 3) k_scatter3<<<nb, B>>>(d, g_dx);
    else k_scatter<<<nb, B>>>(d, gs[0].d_fsort, want_pe);
    if (gs[0].timing) cudaEventRecord(gs[0].ev[7]);
    CK(cudaGetLastError());
    if (gpu_multi_sync("GPU FMM")) return -1;
    read_timing();
    return 0;
}

static int run(GpuCtx *ctx, double rmin2, double gamma, int want_pe)
{
    if (gs[0].mg > 1 || g_nr > 1) return run_multi(ctx, rmin2, gamma, want_pe);
    FmmDev d = g.d;
    d.x = ctx->d_pos_x; d.y = ctx->d_pos_y; d.z = ctx->d_pos_z; d.q = ctx->d_charge;
    d.fx = ctx->d_frc_x; d.fy = ctx->d_frc_y; d.fz = ctx->d_frc_z; d.pe = ctx->d_pe;
    /* md-sim-53: a potential call (want_pe) runs in FP64 and also produces forces. Before, it wrote them
     * into ctx->d_frc, so with pair_precision=mixed the next kick used FP64 forces after every output
     * step (and after the potential at start-up) but mixed forces after the other steps: the trajectory
     * depended on output_interval, and a continuation from a stop off the output grid differed from the
     * straight run (4090, 11/13: gpu-fmm-chain-test, stop every 53 steps). With species_energy=on and
     * three or more species the charge-masked potentials even left the forces of a sub-system there.
     * Now those forces go to a scratch buffer: the trajectory only ever sees gpu_fmm_forces. */
    if (want_pe) { d.fx = g.d_fscr; d.fy = g.d_fscr + (size_t)ctx->n; d.fz = g.d_fscr + 2 * (size_t)ctx->n; }
    if (launch(d, rmin2, gamma, want_pe, 0, d.nside)) return -1;
    CK(cudaDeviceSynchronize());
    read_timing();
    return 0;
}

extern "C" int gpu_fmm_forces(GpuCtx *ctx, double rmin2, double gamma)
{
    return run(ctx, rmin2, gamma, 0);
}

extern "C" int gpu_fmm_potential(GpuCtx *ctx, double rmin2, double gamma, double *pe_out)
{
    if (run(ctx, rmin2, gamma, 1)) return -1;
    CK(cudaMemcpy(ctx->h_buf_x, ctx->d_pe, sizeof(double) * ctx->n, cudaMemcpyDeviceToHost));
    double s = 0.0;
    for (int i = 0; i < ctx->n; i++) s += ctx->h_buf_x[i];
    *pe_out = s;
    return 0;
}

/* ---- leaf-level choice by measurement (md-sim-39) ---- */
static double fmm_device_bytes(int n, int p, int lev, int split)
{
    double nc = (double)(p + 1) * (p + 1), cells = 0.0;
    for (int l = 0; l <= lev; l++) cells += (double)g_aspect * (double)(1 << (3 * l));   /* md-sim-85 */
    return cells * nc * (16.0 + 16.0 + 8.0)          /* M, Lc, Mf */
         + (double)n * (8 * 3 + 8 * 3 + 8 + 8 + 8 * 3 + 8 * 3 + 16 + 8 * 3)
         + (split > 1 ? 32.0 * n * split : 0.0);
}

extern "C" int gpu_fmm_tune_level(GpuCtx *ctx, int p, int ws, double L, int lev0, double rmin2, double gamma,
                                  int smallbox_req, int *smallbox_out)
{
    int n = ctx->n, best = -1, best_sb = smallbox_req == 1 ? 1 : 0;
    double t0 = -1.0, tbest = 1e300;
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const int keep_req = g.smallbox_req;
    printf("FMM leaf level by timing (fmm_level_select=tune, %s):\n", g.mixed ? "mixed" : "fp64");
    for (int pass = 0; pass < 3; pass++) {               /* lev0 first: it is the reference */
        int lev = pass == 0 ? lev0 : (pass == 1 ? lev0 - 1 : lev0 + 1);
        if (lev < 0 || lev > 7) continue;
        double per_leaf = (double)n / ((double)g_aspect * (double)(1 << (3 * lev)));   /* md-sim-85: K roots */
        int split = fmmg_p2p_split_count(n, g_aspect * (1 << (3 * lev)), ws);
        if (pass > 0 && (per_leaf < 4.0 || per_leaf > 4096.0)) continue;
        if (pass > 0 && fmm_device_bytes(n, p, lev, split) > 0.5 * (double)fr) {
            printf("  level %d: skipped (device memory)\n", lev);
            continue;
        }
        /* md-sim-40: at small-box levels of a mixed run also time the FP64 near field;
         * the image-index near field (md-sim-39) is the reference mode */
        int small = g.mixed && (1 << lev) < 2 * (ws + 1);
        int m0 = smallbox_req == 1 ? 1 : 0, m1 = (small && smallbox_req < 0) ? 1 : m0;
        for (int sb = m0; sb <= m1; sb++) {
            g.smallbox_req = sb;
            if (gpu_fmm_init(ctx, p, ws, 1, L, lev)) { g.smallbox_req = keep_req; cudaEventDestroy(a); cudaEventDestroy(b); return -1; }
            float ms[3];
            int bad = gpu_fmm_forces(ctx, rmin2, gamma);                 /* warm-up */
            for (int r = 0; r < 3 && !bad; r++) {
                cudaEventRecord(a);
                bad = gpu_fmm_forces(ctx, rmin2, gamma);
                cudaEventRecord(b);
                cudaEventSynchronize(b);
                cudaEventElapsedTime(&ms[r], a, b);
            }
            gpu_fmm_free();
            if (bad) { g.smallbox_req = keep_req; cudaEventDestroy(a); cudaEventDestroy(b); return -1; }
            float t = ms[0] + ms[1] + ms[2] - fminf(ms[0], fminf(ms[1], ms[2])) - fmaxf(ms[0], fmaxf(ms[1], ms[2]));
            printf("  level %d (%d leaves, %.1f particles/leaf)%s: %.3f ms per force\n", lev, g_aspect * (1 << (3 * lev)), per_leaf,
                   small ? (sb ? ", near field fp64" : ", near field image index") : "", t);
            if (pass == 0 && sb == m0) { t0 = t; tbest = t; best = lev; best_sb = sb; }
            else if (t < 0.97 * t0 && t < tbest) { tbest = t; best = lev; best_sb = sb; }
        }
    }
    g.smallbox_req = keep_req;
    cudaEventDestroy(a); cudaEventDestroy(b);
    if (smallbox_out) *smallbox_out = best_sb;
    return best;
}
