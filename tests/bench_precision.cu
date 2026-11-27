/* Speed and accuracy of the pair-force arithmetic variants on one GPU.
 *
 *   ./tests/bench_precision [state.in | N] [reps=5] [ewald=1] [block=256]
 *
 * First argument: a native state dump (e.g. a dump of a production run) or
 * a particle count N for uniform random positions (unit charges, L = N^1/3).
 * gamma = 0.05 (Gamma = 0.1), rmin = 0.01, no rmax cutoff, as in the flow runs.
 *
 * Variants (minimum image all-pairs; the reference is the production FP64
 * kernel, gpu_compute_forces with pair_precision=fp64):
 *   fp64            production kernel (3 FP64 divisions in the minimum image)
 *   fp64-nodiv      bench only: minimum image with x*(1/L) and rint, FP64 else
 *   mixed           production pair_precision=mixed (64-bit fixed point)
 *   mixed32         bench only: 32-bit fixed point (resolution L/2^32)
 * and, with ewald=1, the GPU Ewald (rc = L/2, tol 1e-6, as md_sim_gpu uses)
 * with pair_precision fp64 and mixed (reference: Ewald fp64).
 *
 * Reported: ms per force evaluation (median of reps, cudaEvent timing),
 * pairs per second, speed-up over fp64, relative RMS force error
 * sqrt(sum|dF|^2/sum|F|^2), largest per-particle relative error, |sum F|/N.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

extern "C" {
#include "params.h"
#include "particle.h"
#include "init.h"
#include "ewald.h"
#include "gpu_ctx.h"
#include "gpu_force.h"
#include "gpu_ewald.h"
}
#include "force_core.h"
#include "force_mixed.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

/* ---- bench-only kernels ---------------------------------------------- */
__global__ void k_fp64_nodiv(const double *px, const double *py, const double *pz, const double *q,
                             double *fx_, double *fy_, double *fz_, int n, double L, double invL,
                             double rmin2, double gamma)
{
    extern __shared__ double sh[];
    double *sx = sh, *sy = sh + blockDim.x, *sz = sh + 2 * blockDim.x, *sq = sh + 3 * blockDim.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double xi = 0, yi = 0, zi = 0, qi = 0;
    if (i < n) { xi = px[i]; yi = py[i]; zi = pz[i]; qi = gamma * q[i]; }
    double fx = 0, fy = 0, fz = 0;
    for (int t = 0; t * blockDim.x < n; t++) {
        int jl = t * blockDim.x + threadIdx.x;
        if (jl < n) { sx[threadIdx.x] = px[jl]; sy[threadIdx.x] = py[jl]; sz[threadIdx.x] = pz[jl]; sq[threadIdx.x] = q[jl]; }
        __syncthreads();
        int tend = min((int)blockDim.x, n - t * (int)blockDim.x);
        for (int k = 0; k < tend; k++) {
            if (t * (int)blockDim.x + k == i) continue;
            double dx = xi - sx[k], dy = yi - sy[k], dz = zi - sz[k];
            dx -= L * rint(dx * invL); dy -= L * rint(dy * invL); dz -= L * rint(dz * invL);
            double r2 = dx * dx + dy * dy + dz * dz;
            double f = md_softcore_factor(r2, rmin2, qi * sq[k]);
            fx += f * dx; fy += f * dy; fz += f * dz;
        }
        __syncthreads();
    }
    if (i < n) { fx_[i] = fx; fy_[i] = fy; fz_[i] = fz; }
}

__global__ void k_hi32(const unsigned long long *fix, unsigned int *fix32, int m)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) fix32[i] = (unsigned int)(fix[i] >> 32);
}

__global__ void k_mixed32(const unsigned int *fix, const double *q, double *fx_, double *fy_, double *fz_,
                          int n, float scale32, float rmin2, float inv_rmin2, float gamma)
{
    extern __shared__ unsigned int shu[];
    unsigned int *sx = shu, *sy = shu + blockDim.x, *sz = shu + 2 * blockDim.x;
    float *sq = (float *)(shu + 3 * blockDim.x);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int xi = 0, yi = 0, zi = 0; float qi = 0;
    if (i < n) { xi = fix[3 * i]; yi = fix[3 * i + 1]; zi = fix[3 * i + 2]; qi = gamma * (float)q[i]; }
    double fx = 0, fy = 0, fz = 0;
    for (int t = 0; t * blockDim.x < n; t++) {
        int jl = t * blockDim.x + threadIdx.x;
        if (jl < n) { sx[threadIdx.x] = fix[3 * jl]; sy[threadIdx.x] = fix[3 * jl + 1]; sz[threadIdx.x] = fix[3 * jl + 2]; sq[threadIdx.x] = (float)q[jl]; }
        __syncthreads();
        int tend = min((int)blockDim.x, n - t * (int)blockDim.x);
        float ax = 0, ay = 0, az = 0;
        for (int k = 0; k < tend; k++) {
            if (t * (int)blockDim.x + k == i) continue;
            float dx = md_fixdiff32_f(xi, sx[k], scale32), dy = md_fixdiff32_f(yi, sy[k], scale32), dz = md_fixdiff32_f(zi, sz[k], scale32);
            float r2 = dx * dx + dy * dy + dz * dz;
            float f = md_softcore_factor_f(r2, rmin2, inv_rmin2, qi * sq[k]);
            ax += f * dx; ay += f * dy; az += f * dz;
        }
        fx += ax; fy += ay; fz += az;
        __syncthreads();
    }
    if (i < n) { fx_[i] = fx; fy_[i] = fy; fz_[i] = fz; }
}

/* ---- helpers --------------------------------------------------------- */
static void get_forces(GpuCtx *c, double *f)   /* [3n] */
{
    int n = c->n;
    CK(cudaMemcpy(f, c->d_frc_x, n * sizeof(double), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(f + n, c->d_frc_y, n * sizeof(double), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(f + 2 * n, c->d_frc_z, n * sizeof(double), cudaMemcpyDeviceToHost));
}

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

typedef void (*RunFn)(GpuCtx *, void *);
static double time_it(RunFn fn, GpuCtx *c, void *arg, int reps)
{
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    fn(c, arg); CK(cudaDeviceSynchronize());           /* warm-up */
    double *ms = (double *)malloc(reps * sizeof(double));
    for (int r = 0; r < reps; r++) {
        CK(cudaEventRecord(a)); fn(c, arg); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float t; CK(cudaEventElapsedTime(&t, a, b)); ms[r] = t;
    }
    qsort(ms, reps, sizeof(double), cmpd);
    double med = ms[reps / 2]; free(ms);
    return med;
}

typedef struct { double L, rmin2, gamma; unsigned int *fix32; } Arg;

static void run_fp64(GpuCtx *c, void *v) { Arg *a = (Arg *)v; gpu_set_pair_precision(0); gpu_compute_forces(c, a->L, a->rmin2, 1e18, a->gamma); }
static void run_mixed(GpuCtx *c, void *v) { Arg *a = (Arg *)v; gpu_set_pair_precision(1); gpu_compute_forces(c, a->L, a->rmin2, 1e18, a->gamma); }
static void run_nodiv(GpuCtx *c, void *v)
{
    Arg *a = (Arg *)v; int b = c->block_size, g = (c->n + b - 1) / b;
    k_fp64_nodiv<<<g, b, 4 * b * sizeof(double)>>>(c->d_pos_x, c->d_pos_y, c->d_pos_z, c->d_charge,
        c->d_frc_x, c->d_frc_y, c->d_frc_z, c->n, a->L, 1.0 / a->L, a->rmin2, a->gamma);
}
static void run_mixed32(GpuCtx *c, void *v)
{
    Arg *a = (Arg *)v; int b = c->block_size, g = (c->n + b - 1) / b;
    gpu_make_fixed(c, a->L);
    k_hi32<<<(3 * c->n + 255) / 256, 256>>>(c->d_fix, a->fix32, 3 * c->n);
    k_mixed32<<<g, b, 4 * b * sizeof(double)>>>(a->fix32, c->d_charge, c->d_frc_x, c->d_frc_y, c->d_frc_z, c->n,
        (float)(a->L * 4294967296.0 * MD_TWO_POW_M64), (float)a->rmin2, (float)(1.0 / a->rmin2), (float)a->gamma);
}

static void report(const char *name, double ms, double ms_ref, long long pairs, const double *f, const double *ref, int n)
{
    double e2 = 0, f2 = 0, emax = 0, sx = 0, sy = 0, sz = 0;
    for (int i = 0; i < n; i++) {
        double d2 = 0, m2 = 0;
        for (int a = 0; a < 3; a++) { double d = f[a * n + i] - ref[a * n + i]; d2 += d * d; m2 += ref[a * n + i] * ref[a * n + i]; }
        e2 += d2; f2 += m2; if (m2 > 0 && sqrt(d2 / m2) > emax) emax = sqrt(d2 / m2);
        sx += f[i]; sy += f[n + i]; sz += f[2 * n + i];
    }
    printf("  %-16s %10.2f ms  %9.3e pairs/s  x%6.2f   %10.3e  %10.3e  %10.3e\n", name, ms, pairs / (ms * 1e-3),
           ms_ref / ms, sqrt(e2 / f2), emax, sqrt(sx * sx + sy * sy + sz * sz) / n);
}

int main(int argc, char **argv)
{
    const char *src = argc > 1 ? argv[1] : "40960";
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    int do_ewald = argc > 3 ? atoi(argv[3]) : 1;
    int block = argc > 4 ? atoi(argv[4]) : 256;
    ParticleSystem ps; memset(&ps, 0, sizeof(ps));
    char *end; long nn = strtol(src, &end, 10);
    if (*end == '\0' && nn > 1) {
        particle_system_alloc(&ps, (int)nn);
        double L = cbrt((double)nn);
        srand(12345);
        for (int i = 0; i < nn; i++) {
            ps.pos[i].x = L * rand() / (RAND_MAX + 1.0); ps.pos[i].y = L * rand() / (RAND_MAX + 1.0); ps.pos[i].z = L * rand() / (RAND_MAX + 1.0);
            ps.vel[i].x = ps.vel[i].y = ps.vel[i].z = 0; ps.mass[i] = 1; ps.charge[i] = 1; ps.species_id[i] = i & 1;
        }
    } else if (init_particles_from_file(&ps, src) != 0) {
        fprintf(stderr, "cannot read %s\n", src); return 1;
    }
    int n = ps.n;
    Arg a; a.L = cbrt((double)n); a.rmin2 = 1e-4; a.gamma = 0.05;
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d, %d SMs)   N=%d  L=%.4f  block=%d  reps=%d  source=%s\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, n, a.L, block, reps, src);

    GpuCtx c; memset(&c, 0, sizeof(c));
    if (gpu_ctx_init(&c, &ps, block) != 0) return 1;
    CK(cudaMalloc(&a.fix32, 3 * (size_t)n * sizeof(unsigned int)));
    double *ref = (double *)malloc(3 * (size_t)n * sizeof(double)), *f = (double *)malloc(3 * (size_t)n * sizeof(double));
    long long pairs = (long long)n * (n - 1);

    printf("\nall-pairs, minimum image (reference: fp64)\n");
    printf("  %-16s %13s  %15s  %7s   %10s  %10s  %10s\n", "variant", "time", "throughput", "speedup", "rel RMS err", "max rel", "|sum F|/N");
    double t_ref = time_it(run_fp64, &c, &a, reps); get_forces(&c, ref);
    report("fp64", t_ref, t_ref, pairs, ref, ref, n);
    double t = time_it(run_nodiv, &c, &a, reps); get_forces(&c, f); report("fp64-nodiv", t, t_ref, pairs, f, ref, n);
    t = time_it(run_mixed, &c, &a, reps); get_forces(&c, f); report("mixed", t, t_ref, pairs, f, ref, n);
    t = time_it(run_mixed32, &c, &a, reps); get_forces(&c, f); report("mixed32", t, t_ref, pairs, f, ref, n);
    gpu_set_pair_precision(0);

    if (do_ewald) {
        EwaldCtx e; memset(&e, 0, sizeof(e));
        if (ewald_init(&e, n, a.L, 1e-6, 0.0, 0.5 * a.L, 0, ps.charge) != 0 || gpu_ewald_init(&e, ps.charge, n) != 0) {
            fprintf(stderr, "ewald init failed\n"); return 1;
        }
        printf("\nEwald (rc = L/2, tol 1e-6, alpha=%.4f, nk=%d; reference: Ewald fp64)\n", e.alpha, e.nk);
        printf("  %-16s %13s  %15s  %7s   %10s  %10s  %10s\n", "variant", "time", "throughput", "speedup", "rel RMS err", "max rel", "|sum F|/N");
        double te = time_it(run_fp64, &c, &a, reps); get_forces(&c, ref);
        report("ewald fp64", te, te, pairs, ref, ref, n);
        t = time_it(run_mixed, &c, &a, reps); get_forces(&c, f); report("ewald mixed", t, te, pairs, f, ref, n);
        printf("  (all-pairs fp64 vs Ewald fp64 force difference, for scale: ");
        gpu_set_pair_precision(0); gpu_ewald_free();
        run_fp64(&c, &a); CK(cudaDeviceSynchronize()); get_forces(&c, f);
        double e2 = 0, f2 = 0;
        for (int i = 0; i < 3 * n; i++) { e2 += (f[i] - ref[i]) * (f[i] - ref[i]); f2 += ref[i] * ref[i]; }
        printf("rel RMS %.3e)\n", sqrt(e2 / f2));
        ewald_free(&e);
    }
    cudaFree(a.fix32); gpu_ctx_free(&c); particle_system_free(&ps); free(ref); free(f);
    return 0;
}
