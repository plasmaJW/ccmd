/* CPU emulation of the mixed-precision pair force (include/force_mixed.h).
 *
 * Runs WITHOUT a GPU: evaluates, on a native state dump, the all-pairs
 * minimum-image soft-core force with
 *   fp64     : the reference (force_core.h, exactly what the FP64 kernels do)
 *   mixed64  : 64-bit fixed-point displacement -> FP32 math (pair_precision=mixed)
 *   mixed32  : 32-bit fixed-point displacement -> FP32 math (benchmark variant)
 *   fp32raw  : plain FP32 coordinates (what NOT to do; shown for contrast)
 * The FP32 variants accumulate in FP32 within tiles of `tile` partners and
 * add each tile sum to an FP64 accumulator, as the GPU kernel does.
 *
 * usage: tests/emulate_mixed <state.in> [gamma=0.05] [rmin=0.01] [tile=256] [nsample=0]
 *   nsample > 0 evaluates only that many target particles (evenly spaced),
 *   still against all N partners -- the error statistics need no more.
 *
 * Prints relative RMS force error sqrt(sum|dF|^2 / sum|F|^2), the largest
 * per-particle relative error, the same restricted to particles whose
 * nearest neighbour is closer than 0.05 (close collisions), and |sum F|/N.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "force_core.h"
#include "force_mixed.h"

typedef struct { int n; double *x, *y, *z, *q; } Sys;

static int load(const char *fn, Sys *s)
{
    FILE *f = fopen(fn, "r");
    if (!f) { perror(fn); return -1; }
    if (fscanf(f, "%d", &s->n) != 1) return -1;
    s->x = malloc(s->n * sizeof(double)); s->y = malloc(s->n * sizeof(double));
    s->z = malloc(s->n * sizeof(double)); s->q = malloc(s->n * sizeof(double));
    for (int i = 0; i < s->n; i++) {
        double vx, vy, vz, m; int sp;
        if (fscanf(f, "%lf %lf %lf %lf %lf %lf %lf %lf %d", &s->x[i], &s->y[i], &s->z[i],
                   &vx, &vy, &vz, &m, &s->q[i], &sp) != 9) { fprintf(stderr, "bad line %d\n", i); return -1; }
    }
    fclose(f);
    return 0;
}

enum { V_FP64, V_MIX64, V_MIX32, V_FP32RAW, NV };
static const char *vname[NV] = { "fp64 (reference)", "mixed64 (default)", "mixed32", "fp32 raw coords" };

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s state.in [gamma] [rmin] [tile] [nsample]\n", argv[0]); return 2; }
    double gamma = argc > 2 ? atof(argv[2]) : 0.05;
    double rmin = argc > 3 ? atof(argv[3]) : 0.01;
    int tile = argc > 4 ? atoi(argv[4]) : 256;
    int nsample = argc > 5 ? atoi(argv[5]) : 0;
    Sys s;
    if (load(argv[1], &s)) return 1;
    int n = s.n;
    double L = cbrt((double)n), invL = 1.0 / L, rmin2 = rmin * rmin;
    float rmin2f = (float)rmin2, inv_rmin2f = (float)(1.0 / rmin2);
    float scale64 = (float)(L * MD_TWO_POW_M64), scale32 = (float)(L * 4294967296.0 * MD_TWO_POW_M64);

    uint64_t *X = malloc(3 * n * sizeof(uint64_t));
    uint32_t *X32 = malloc(3 * n * sizeof(uint32_t));
    float *xf = malloc(3 * n * sizeof(float));
    for (int i = 0; i < n; i++) {
        double p[3] = { s.x[i], s.y[i], s.z[i] };
        for (int a = 0; a < 3; a++) {
            X[3 * i + a] = md_fix64(p[a], invL);
            X32[3 * i + a] = (uint32_t)(X[3 * i + a] >> 32);
            xf[3 * i + a] = (float)p[a];      /* raw FP32 coordinates (unwrapped, as stored) */
        }
    }
    int ns = (nsample > 0 && nsample < n) ? nsample : n;
    int stride = n / ns;
    double *F = calloc((size_t)NV * 3 * ns, sizeof(double));
    double *dnn = malloc(ns * sizeof(double));

    #pragma omp parallel for schedule(dynamic, 16)
    for (int t = 0; t < ns; t++) {
        int i = t * stride;
        double acc[NV][3] = {{0}};
        float part[NV][3] = {{0}};
        double r2min = 1e300;
        for (int j = 0; j < n; j++) {
            if (j && j % tile == 0)   /* flush FP32 tile sums */
                for (int v = 1; v < NV; v++) for (int a = 0; a < 3; a++) { acc[v][a] += part[v][a]; part[v][a] = 0.0f; }
            if (j == i) continue;
            double coeff = gamma * s.q[i] * s.q[j];
            /* fp64 reference, as force_kernel */
            double dx = md_min_image(s.x[i] - s.x[j], L), dy = md_min_image(s.y[i] - s.y[j], L), dz = md_min_image(s.z[i] - s.z[j], L);
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < r2min) r2min = r2;
            double f = md_softcore_factor(r2, rmin2, coeff);
            acc[V_FP64][0] += f * dx; acc[V_FP64][1] += f * dy; acc[V_FP64][2] += f * dz;
            float cf = (float)coeff;
            /* mixed64 */
            {
                float ex = md_fixdiff_f(X[3 * i], X[3 * j], scale64), ey = md_fixdiff_f(X[3 * i + 1], X[3 * j + 1], scale64), ez = md_fixdiff_f(X[3 * i + 2], X[3 * j + 2], scale64);
                float rr = ex * ex + ey * ey + ez * ez, ff = md_softcore_factor_f(rr, rmin2f, inv_rmin2f, cf);
                part[V_MIX64][0] += ff * ex; part[V_MIX64][1] += ff * ey; part[V_MIX64][2] += ff * ez;
            }
            /* mixed32 */
            {
                float ex = md_fixdiff32_f(X32[3 * i], X32[3 * j], scale32), ey = md_fixdiff32_f(X32[3 * i + 1], X32[3 * j + 1], scale32), ez = md_fixdiff32_f(X32[3 * i + 2], X32[3 * j + 2], scale32);
                float rr = ex * ex + ey * ey + ez * ez, ff = md_softcore_factor_f(rr, rmin2f, inv_rmin2f, cf);
                part[V_MIX32][0] += ff * ex; part[V_MIX32][1] += ff * ey; part[V_MIX32][2] += ff * ez;
            }
            /* raw fp32 coordinates with an fp32 minimum image */
            {
                float Lf = (float)L, iLf = 1.0f / Lf;
                float ex = xf[3 * i] - xf[3 * j], ey = xf[3 * i + 1] - xf[3 * j + 1], ez = xf[3 * i + 2] - xf[3 * j + 2];
                ex -= Lf * rintf(ex * iLf); ey -= Lf * rintf(ey * iLf); ez -= Lf * rintf(ez * iLf);
                float rr = ex * ex + ey * ey + ez * ez, ff = md_softcore_factor_f(rr, rmin2f, inv_rmin2f, cf);
                part[V_FP32RAW][0] += ff * ex; part[V_FP32RAW][1] += ff * ey; part[V_FP32RAW][2] += ff * ez;
            }
        }
        for (int v = 1; v < NV; v++) for (int a = 0; a < 3; a++) acc[v][a] += part[v][a];
        for (int v = 0; v < NV; v++) for (int a = 0; a < 3; a++) F[((size_t)v * ns + t) * 3 + a] = acc[v][a];
        dnn[t] = sqrt(r2min);
    }

    printf("file %s  N=%d  L=%.4f  gamma=%g  rmin=%g  tile=%d  targets=%d\n", argv[1], n, L, gamma, rmin, tile, ns);
    double sF2 = 0, sF2c = 0; int ncl = 0;
    for (int t = 0; t < ns; t++) {
        double *r = &F[(size_t)t * 3]; double m2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        sF2 += m2; if (dnn[t] < 0.05) { sF2c += m2; ncl++; }
    }
    printf("RMS |F| = %.4f ; %d targets with nearest neighbour < 0.05\n", sqrt(sF2 / ns), ncl);
    printf("%-20s %14s %14s %16s %14s\n", "variant", "rel RMS err", "max rel err", "rel RMS (close)", "|sum F|/N");
    for (int v = 0; v < NV; v++) {
        double e2 = 0, e2c = 0, emax = 0, sx = 0, sy = 0, sz = 0;
        for (int t = 0; t < ns; t++) {
            double *r = &F[(size_t)t * 3], *w = &F[((size_t)v * ns + t) * 3];
            double d2 = 0, m2 = 0;
            for (int a = 0; a < 3; a++) { d2 += (w[a] - r[a]) * (w[a] - r[a]); m2 += r[a] * r[a]; }
            e2 += d2; if (dnn[t] < 0.05) e2c += d2;
            double rel = sqrt(d2 / m2); if (rel > emax) emax = rel;
            sx += w[0]; sy += w[1]; sz += w[2];
        }
        printf("%-20s %14.3e %14.3e %16.3e %14.3e\n", vname[v], sqrt(e2 / sF2), emax,
               ncl ? sqrt(e2c / sF2c) : 0.0, sqrt(sx * sx + sy * sy + sz * sz) / ns);
    }
    return 0;
}
