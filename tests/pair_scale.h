/* Pair-force scale for judging rounding errors in a force (md-sim-45).
 *
 * The mixed-precision force (fixed-point displacement + FP32 pair math, FP32
 * M2L) makes a rounding error of relative size ~1e-7 in every pair force.
 * These errors add like a random walk, so the error on particle i is about
 * eps * sqrt(S_i) with
 *
 *     S_i = sum_j |F_ij|^2      (all pairs, minimum image, soft core)
 *
 * and not eps * |F_i|. In a random (weakly coupled) state the pair forces
 * are uncorrelated and sum_i |F_i|^2 ~ sum_i S_i, so dividing by the RMS
 * net force and dividing by sqrt(mean S) give the same number. In a strongly
 * coupled state the neighbours push from all sides, the net force is much
 * smaller than the pair forces, and |dF| / |F| grows with Gamma although the
 * arithmetic is just as good (Hangang pr_check, N 1e5: 2.3e-7 at Gamma 0.1,
 * 1.56e-6 at Gamma 10). pair_rel_error() divides by sqrt(sum_i S_i) instead,
 * which does not depend on the coupling.
 *
 * S_i is summed with a cell list up to rc; the tail r > rc is added for a
 * uniform background, gamma^2 q_i^2 (sum_j q_j^2 / V) 4 pi / rc (g(r) = 1
 * there). With rc = 4 r0 the tail is a few percent of S at any coupling.
 * Cost ~ N * 27 rc^3 n: 2e8 pair terms at N = 1e5. Plain C, for host code of
 * .c and .cu tests.
 */
#ifndef PAIR_SCALE_H
#define PAIR_SCALE_H
#include <math.h>
#include <stdlib.h>
#include "particle.h"

static double pair_wrap_(double x, double L) { double y = x - L * floor(x / L); return y >= L ? 0.0 : y; }

/* sum_i S_i (see above) */
static double pair_force_scale2(const ParticleSystem *ps, double L, double rmin2, double gamma, double rc)
{
    const int n = ps->n;
    int nc = (int)floor(L / rc);
    double q2 = 0.0;
    for (int i = 0; i < n; i++) q2 += ps->charge[i] * ps->charge[i];
    const double rc2 = rc * rc;
    double tot = 0.0;
    if (nc < 3) {          /* small box: every pair, minimum image */
        #pragma omp parallel for reduction(+:tot) schedule(dynamic, 64)
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                if (j == i) continue;
                double dx = ps->pos[i].x - ps->pos[j].x, dy = ps->pos[i].y - ps->pos[j].y, dz = ps->pos[i].z - ps->pos[j].z;
                dx -= L * round(dx / L); dy -= L * round(dy / L); dz -= L * round(dz / L);
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= rc2) continue;
                double r2e = r2 > rmin2 ? r2 : rmin2, c = gamma * ps->charge[i] * ps->charge[j];
                tot += c * c * r2 / (r2e * r2e * r2e);       /* |F|^2 = c^2 r^2 / r_eff^6 */
            }
    } else {
        const int nc3 = nc * nc * nc;
        int *head = (int *)malloc(sizeof(int) * (nc3 + 1)), *idx = (int *)malloc(sizeof(int) * n), *cell = (int *)malloc(sizeof(int) * n);
        for (int c = 0; c <= nc3; c++) head[c] = 0;
        for (int i = 0; i < n; i++) {
            int a = (int)(pair_wrap_(ps->pos[i].x, L) / L * nc), b = (int)(pair_wrap_(ps->pos[i].y, L) / L * nc),
                c = (int)(pair_wrap_(ps->pos[i].z, L) / L * nc);
            if (a >= nc) a = nc - 1;
            if (b >= nc) b = nc - 1;
            if (c >= nc) c = nc - 1;
            cell[i] = (a * nc + b) * nc + c;
            head[cell[i] + 1]++;
        }
        for (int c = 0; c < nc3; c++) head[c + 1] += head[c];
        { int *fill = (int *)malloc(sizeof(int) * nc3);
          for (int c = 0; c < nc3; c++) fill[c] = head[c];
          for (int i = 0; i < n; i++) idx[fill[cell[i]]++] = i;
          free(fill); }
        #pragma omp parallel for reduction(+:tot) schedule(dynamic, 64)
        for (int i = 0; i < n; i++) {
            int ci = cell[i], a = ci / (nc * nc), b = (ci / nc) % nc, c = ci % nc;
            for (int da = -1; da <= 1; da++) for (int db = -1; db <= 1; db++) for (int dc = -1; dc <= 1; dc++) {
                int cj = (((a + da + nc) % nc) * nc + (b + db + nc) % nc) * nc + (c + dc + nc) % nc;
                for (int k = head[cj]; k < head[cj + 1]; k++) {
                    int j = idx[k];
                    if (j == i) continue;
                    double dx = ps->pos[i].x - ps->pos[j].x, dy = ps->pos[i].y - ps->pos[j].y, dz = ps->pos[i].z - ps->pos[j].z;
                    dx -= L * round(dx / L); dy -= L * round(dy / L); dz -= L * round(dz / L);
                    double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= rc2) continue;
                    double r2e = r2 > rmin2 ? r2 : rmin2, cc = gamma * ps->charge[i] * ps->charge[j];
                    tot += cc * cc * r2 / (r2e * r2e * r2e);
                }
            }
        }
        free(head); free(idx); free(cell);
    }
    /* tail r > rc, uniform: sum_i gamma^2 q_i^2 (q2 / V) 4 pi / rc */
    tot += gamma * gamma * q2 * (q2 / (L * L * L)) * 4.0 * M_PI / rc;
    return tot;
}

/* sqrt(sum_i |F_i - R_i|^2 / sum_i S_i) */
static double pair_rel_error(const ParticleSystem *ps, const Vec3 *F, const Vec3 *R, double scale2)
{
    double e2 = 0.0;
    for (int i = 0; i < ps->n; i++) {
        double dx = F[i].x - R[i].x, dy = F[i].y - R[i].y, dz = F[i].z - R[i].z;
        e2 += dx * dx + dy * dy + dz * dz;
    }
    return sqrt(e2 / scale2);
}
#endif
