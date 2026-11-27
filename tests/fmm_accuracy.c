/* FMM accuracy against exact references (milestone M2: V1, V2).
 *
 * usage: tests/fmm_accuracy free  <N> [ws] [pmin] [pmax] [pstep] [seed]
 *        tests/fmm_accuracy pbc   <N|state file> [ws] [pmin] [pmax] [pstep] [ewald_tol]
 *   free: N like charges (+1) uniform in a cube of side N^(1/3), reference
 *         = direct O(N^2) soft-core sum.
 *   pbc : periodic box L = N^(1/3) (or a native state file, positions wrapped),
 *         reference = Ewald (ewald.c) at ewald_tol (default 1e-14).
 * Prints, per p: relative RMS force error sqrt(sum|dF|^2/sum|F|^2), max
 * relative error per particle, |sum F|/N, the largest net force error of one
 * species per particle |sum_s dF|/N_s, energy difference per particle,
 * and the FMM time per stage. gamma = 1, rmin = 0.01.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "fmm.h"
#include "ewald.h"
#include "force_core.h"

static unsigned long long rs = 0x9E3779B97F4A7C15ULL;
static double urand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (rs >> 11) * (1.0 / 9007199254740992.0); }

static int load_state(const char *fn, ParticleSystem *ps)
{
    FILE *f = fopen(fn, "r");
    int n;
    if (!f || fscanf(f, "%d", &n) != 1) return -1;
    particle_system_alloc(ps, n);
    for (int i = 0; i < n; i++) {
        double v[3]; int sp;
        if (fscanf(f, "%lf %lf %lf %lf %lf %lf %lf %lf %d", &ps->pos[i].x, &ps->pos[i].y, &ps->pos[i].z,
                   &v[0], &v[1], &v[2], &ps->mass[i], &ps->charge[i], &sp) != 9) return -1;
        ps->species_id[i] = sp;
    }
    fclose(f);
    return 0;
}

static double wall(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s free|pbc N|state [ws] [pmin] [pmax] [pstep] [seed|ewald_tol]\n", argv[0]); return 2; }
    int periodic = !strcmp(argv[1], "pbc");
    int ws = argc > 3 ? atoi(argv[3]) : 1, pmin = argc > 4 ? atoi(argv[4]) : 4, pmax = argc > 5 ? atoi(argv[5]) : 16,
        pstep = argc > 6 ? atoi(argv[6]) : 2;
    double gamma = 1.0, rmin2 = 1e-4;
    ParticleSystem ps;
    int n = atoi(argv[2]);
    if (n <= 0) { if (load_state(argv[2], &ps)) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; } n = ps.n; }
    else {
        if (!periodic && argc > 7) rs = strtoull(argv[7], NULL, 10) * 0x9E3779B97F4A7C15ULL + 1;
        particle_system_alloc(&ps, n);
        double L = cbrt((double)n);
        for (int i = 0; i < n; i++) {
            ps.pos[i].x = urand() * L; ps.pos[i].y = urand() * L; ps.pos[i].z = urand() * L;
            ps.vel[i].x = ps.vel[i].y = ps.vel[i].z = 0; ps.mass[i] = 1; ps.charge[i] = 1; ps.species_id[i] = 0;
        }
    }
    double L = cbrt((double)n);
    Vec3 *Fr = malloc(sizeof(Vec3) * n), *F = malloc(sizeof(Vec3) * n);
    double er = 0, t0 = wall();
    if (periodic) {
        double tol = argc > 7 ? atof(argv[7]) : 1e-14;
        EwaldCtx e;
        if (ewald_init(&e, n, L, tol, 0, 0, 0, ps.charge)) return 1;
        ewald_compute(&e, &ps, Fr, rmin2, gamma, &er);
        printf("# reference: Ewald tol %.0e (alpha %.4f rc %.3f nmax %d), %.1f s; KP force error estimate %.1e\n",
               tol, e.alpha, e.rc, e.nmax, wall() - t0, sqrt(e.err_real * e.err_real + e.err_k * e.err_k));
        ewald_free(&e);
    } else {
        #pragma omp parallel for schedule(dynamic, 16) reduction(+:er)
        for (int i = 0; i < n; i++) {
            double fx = 0, fy = 0, fz = 0, ep = 0;
            for (int j = 0; j < n; j++) {
                if (j == i) continue;
                double dx = ps.pos[i].x - ps.pos[j].x, dy = ps.pos[i].y - ps.pos[j].y, dz = ps.pos[i].z - ps.pos[j].z;
                double r2 = dx * dx + dy * dy + dz * dz, c = gamma * ps.charge[i] * ps.charge[j], ff = md_softcore_factor(r2, rmin2, c);
                fx += ff * dx; fy += ff * dy; fz += ff * dz; ep += 0.5 * md_softcore_potential(r2, rmin2, c, 0.0);
            }
            Fr[i].x = fx; Fr[i].y = fy; Fr[i].z = fz; er += ep;
        }
        printf("# reference: direct sum, %.1f s\n", wall() - t0);
    }
    double sF2 = 0;
    for (int i = 0; i < n; i++) sF2 += Fr[i].x * Fr[i].x + Fr[i].y * Fr[i].y + Fr[i].z * Fr[i].z;
    printf("# %s N=%d L=%.4f ws=%d, RMS|F|=%.4f, U/N(ref)=%.10f\n", periodic ? "periodic" : "free", n, L, ws, sqrt(sF2 / n), er / n);
    printf("#  p lev  relRMS     maxrel     |sumF|/N   |sum_s dF|/N_s  dU/N       t_up    t_m2l   t_l2p   t_p2p   total[s]\n");
    for (int p = pmin; p <= pmax; p += pstep) {
        FmmCtx f;
        if (fmm_init(&f, n, p, ws, periodic, L, -1, 64)) { printf("init failed\n"); return 1; }
        double u;
        fmm_compute(&f, &ps, F, rmin2, gamma, &u);
        double e2 = 0, em = 0, sx = 0, sy = 0, sz = 0, ds[8][4] = {{0}};
        for (int i = 0; i < n; i++) {
            double d[3] = { F[i].x - Fr[i].x, F[i].y - Fr[i].y, F[i].z - Fr[i].z }, d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            double m2 = Fr[i].x * Fr[i].x + Fr[i].y * Fr[i].y + Fr[i].z * Fr[i].z;
            e2 += d2; em = fmax(em, sqrt(d2 / m2)); sx += F[i].x; sy += F[i].y; sz += F[i].z;
            int sp = ps.species_id[i] & 7;
            ds[sp][0] += d[0]; ds[sp][1] += d[1]; ds[sp][2] += d[2]; ds[sp][3] += 1;
        }
        double dsp = 0;
        for (int sp = 0; sp < 8; sp++) if (ds[sp][3] > 0)
            dsp = fmax(dsp, sqrt(ds[sp][0] * ds[sp][0] + ds[sp][1] * ds[sp][1] + ds[sp][2] * ds[sp][2]) / ds[sp][3]);
        printf("%4d %3d  %.3e  %.3e  %.3e  %.3e       %+.3e  %6.2f  %6.2f  %6.2f  %6.2f  %6.2f\n", p, f.lev, sqrt(e2 / sF2), em,
               sqrt(sx * sx + sy * sy + sz * sz) / n, dsp, (u - er) / n, f.t_up, f.t_m2l, f.t_down, f.t_p2p, f.t_total);
        fflush(stdout);
        fmm_free(&f);
    }
    return 0;
}
