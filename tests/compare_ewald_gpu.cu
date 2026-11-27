/* GPU Ewald vs CPU Ewald on the same configuration and the same parameters.
 *
 *   ./tests/compare_ewald_gpu [N=4096] [seed=1] [Gamma=1] [tol=1e-6]
 *
 * 1. Same EwaldCtx (alpha, rc = L/2, k vectors) on both sides: the sums are
 *    the same up to summation order, so forces must agree to ~1e-12 relative
 *    and the energy to ~1e-12.            -> FAIL if > 1e-9
 * 2. Accuracy of that tolerance against a tol = 1e-12 CPU reference
 *    (RMS force error / RMS force).        -> FAIL if > 100 * tol
 * 3. Momentum: |sum F| / max |F|.          -> FAIL if > 1e-10
 * 4. Timing of one force evaluation: GPU Ewald vs the GPU all-pairs kernel.
 * The configuration has two charge species (Z = 1, 2) and one pair inside
 * the soft core, so the charge factors and the soft-core term are exercised.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
extern "C" {               /* C sources compiled by the host C compiler */
#include "particle.h"
#include "ewald.h"
}
#include "gpu_ctx.h"
#include "gpu_force.h"
#include "gpu_ewald.h"

static int fail = 0;
static void check(const char *what, double v, double lim)
{
    int ok = v <= lim;
    printf("  %-60s %.3e (limit %.0e) %s\n", what, v, lim, ok ? "ok" : "FAIL");
    if (!ok) fail = 1;
}

static float time_forces(GpuCtx *ctx, double L, double rmin2, double gamma, int reps)
{
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    gpu_compute_forces(ctx, L, rmin2, 1e18, gamma);   /* warm-up */
    cudaEventRecord(a);
    for (int r = 0; r < reps; r++) gpu_compute_forces(ctx, L, rmin2, 1e18, gamma);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / reps;
}

int main(int argc, char **argv)
{
    int n = argc > 1 ? atoi(argv[1]) : 4096;
    unsigned seed = argc > 2 ? (unsigned)atoi(argv[2]) : 1u;
    double Gamma = argc > 3 ? atof(argv[3]) : 1.0;
    double tol = argc > 4 ? atof(argv[4]) : 1e-6;
    double L = cbrt((double)n), gamma = Gamma / 2.0, rmin2 = 1e-4;

    ParticleSystem ps;
    particle_system_alloc(&ps, n);
    srand(seed);
    for (int i = 0; i < n; i++) {
        ps.pos[i].x = L * (rand() / (RAND_MAX + 1.0) - 0.5);
        ps.pos[i].y = L * (rand() / (RAND_MAX + 1.0) - 0.5);
        ps.pos[i].z = L * (rand() / (RAND_MAX + 1.0) - 0.5);
        ps.vel[i].x = ps.vel[i].y = ps.vel[i].z = 0.0;
        ps.mass[i] = 1.0; ps.charge[i] = (i % 4 == 0) ? 2.0 : 1.0; ps.species_id[i] = 0;
    }
    ps.pos[1] = ps.pos[0]; ps.pos[1].x += 0.006;      /* soft-core pair */

    printf("GPU Ewald check: N=%d L=%.4f Gamma=%g tol=%g\n", n, L, Gamma, tol);
    EwaldCtx e, eref;
    if (ewald_init(&e, n, L, tol, 0, 0.5 * L, 0, ps.charge) != 0) return 1;
    ewald_report(&e, stdout, gamma);
    if (ewald_init(&eref, n, L, 1e-12, 0, 0.5 * L, 0, ps.charge) != 0) return 1;

    Vec3 *fc = (Vec3 *)malloc(sizeof(Vec3) * n), *fg = (Vec3 *)malloc(sizeof(Vec3) * n), *fr = (Vec3 *)malloc(sizeof(Vec3) * n);
    double uc, ug, ur;
    ewald_compute(&e, &ps, fc, rmin2, gamma, &uc);
    ewald_compute(&eref, &ps, fr, rmin2, gamma, &ur);

    GpuCtx ctx;
    if (gpu_ctx_init(&ctx, &ps, 256) != 0) return 1;
    if (gpu_ewald_init(&e, ps.charge, n) != 0) return 1;
    if (gpu_compute_forces(&ctx, L, rmin2, 1e18, gamma) != 0) return 1;
    if (gpu_download_forces(&ctx, fg) != 0) return 1;
    if (gpu_compute_potential(&ctx, L, rmin2, 1e18, gamma, &ug) != 0) return 1;

    double dmax = 0, fmaxv = 0, rms = 0, rmsf = 0, sx = 0, sy = 0, sz = 0;
    for (int i = 0; i < n; i++) {
        double dx = fg[i].x - fc[i].x, dy = fg[i].y - fc[i].y, dz = fg[i].z - fc[i].z;
        dmax = fmax(dmax, sqrt(dx * dx + dy * dy + dz * dz));
        fmaxv = fmax(fmaxv, sqrt(fc[i].x * fc[i].x + fc[i].y * fc[i].y + fc[i].z * fc[i].z));
        sx += fg[i].x; sy += fg[i].y; sz += fg[i].z;
        if (i >= 2) {   /* accuracy: exclude the soft-core pair (|F| ~ 1e4) */
            double ex = fg[i].x - fr[i].x, ey = fg[i].y - fr[i].y, ez = fg[i].z - fr[i].z;
            rms += ex * ex + ey * ey + ez * ez;
            rmsf += fr[i].x * fr[i].x + fr[i].y * fr[i].y + fr[i].z * fr[i].z;
        }
    }
    printf("1. GPU vs CPU, same parameters\n");
    check("max |F_gpu - F_cpu| / max |F|", dmax / fmaxv, 1e-9);
    printf("     U_cpu = %.15e  U_gpu = %.15e\n", uc, ug);
    check("|U_gpu - U_cpu| / |U|", fabs(ug - uc) / fabs(uc), 1e-9);
    printf("2. accuracy at tol %g (reference: CPU, tol 1e-12)\n", tol);
    check("RMS |F_gpu - F_ref| / RMS |F|", sqrt(rms / rmsf), 100 * tol);
    check("|U_gpu - U_ref| / |U|", fabs(ug - ur) / fabs(ur), 100 * tol);
    printf("3. momentum\n");
    check("|sum F_gpu| / max |F|", sqrt(sx * sx + sy * sy + sz * sz) / fmaxv, 1e-10);

    printf("3b. virial tensor (md-sim-47): GPU vs CPU, same parameters\n");
    {
        double Wc[6], Wg[6], dw = 0.0, ws = 0.0;
        ewald_virial(&e, &ps, rmin2, gamma, Wc, NULL);
        if (gpu_ewald_virial(&ctx, rmin2, gamma, Wg) != 0) return 1;
        for (int c = 0; c < 6; c++) { dw = fmax(dw, fabs(Wg[c] - Wc[c])); ws = fmax(ws, fabs(Wc[c])); }
        printf("     W_cpu = (%.10g %.10g %.10g | %.6g %.6g %.6g)\n", Wc[0], Wc[1], Wc[2], Wc[3], Wc[4], Wc[5]);
        check("max |W_gpu - W_cpu| / max |W|", dw / ws, 1e-9);
        cudaEvent_t t0, t1; float ms = 0.0f;
        cudaEventCreate(&t0); cudaEventCreate(&t1);
        cudaEventRecord(t0);
        for (int r = 0; r < 3; r++) gpu_ewald_virial(&ctx, rmin2, gamma, Wg);
        cudaEventRecord(t1); cudaEventSynchronize(t1); cudaEventElapsedTime(&ms, t0, t1);
        printf("     one GPU virial evaluation (FP64 real space + S(k)): %.3f ms\n", ms / 3);
    }

    printf("4. timing of one force evaluation (block 256)\n");
    float t_ew = time_forces(&ctx, L, rmin2, gamma, 5);
    gpu_ewald_free();
    float t_ap = time_forces(&ctx, L, rmin2, gamma, 5);
    printf("     GPU Ewald %.3f ms   GPU all-pairs %.3f ms   ratio %.2f   (k vectors %d)\n", t_ew, t_ap, t_ew / t_ap, e.nk);

    gpu_ctx_free(&ctx);
    ewald_free(&e); ewald_free(&eref);
    free(fc); free(fg); free(fr); particle_system_free(&ps);
    if (fail) { printf("FAIL: GPU Ewald\n"); return 1; }
    printf("PASS: GPU Ewald matches CPU Ewald (forces, energy, accuracy, momentum, virial)\n");
    return 0;
}
