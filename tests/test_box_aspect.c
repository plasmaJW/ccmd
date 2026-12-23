/* md-sim-84: forces in a box L x L x K L (docs/BOX_ASPECT.txt).
 *
 *   1. replica test: a cubic configuration (N0 particles, side L) repeated K times along z is the
 *      same periodic system. Every particle of the K box must feel the force of the cubic system,
 *      and U_K = K U_1:
 *        Ewald (tol 1e-14)            agreement to ~1e-12
 *        FMM (p, ws = 2)              agreement to the expansion accuracy (same size as cubic FMM vs Ewald)
 *        allpairs with rmax < L/2     identical sums (same pairs)
 *   2. a random configuration in the K box (no symmetry): FMM against Ewald (tol 1e-14), relative RMS
 *      force error and energy per particle, for each K; the error must stay at the cubic level.
 *
 * For K > 32 the Ewald parts are skipped (too slow on one CPU): the replica FMM and allpairs checks
 * against the cubic system still run.
 * usage: tests/test_box_aspect [p] [K list...]     exit 0 = all PASS
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "fmm.h"
#include "ewald.h"
#include "force.h"
#include "energy.h"
#include "force_core.h"

static unsigned long long rs = 0x9E3779B97F4A7C15ULL;
static double urand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (rs >> 11) * (1.0 / 9007199254740992.0); }

static int fails = 0;
static void check(int ok, const char *fmt, double v, double tol, int K)
{
    printf("%s K=%-3d ", ok ? "PASS" : "FAIL", K);
    printf(fmt, v, tol);
    printf("\n");
    if (!ok) fails++;
}

static void ewald_forces(ParticleSystem *ps, double L, double Lz, Vec3 *F, double *U)
{
    EwaldCtx e;
    if (ewald_init_box(&e, ps->n, L, Lz, 1e-14, 0.0, 0.0, 0, ps->charge) != 0) { printf("ewald init failed\n"); exit(1); }
    ewald_compute(&e, ps, F, 1e-4, 1.0, U);
    ewald_free(&e);
}

static void fmm_forces(ParticleSystem *ps, double L, int K, int p, Vec3 *F, double *U)
{
    FmmCtx f;
    if (fmm_init_box(&f, ps->n, p, 2, 1, L, K, -1, 64) != 0) { printf("fmm init failed\n"); exit(1); }
    fmm_compute(&f, ps, F, 1e-4, 1.0, U);
    fmm_free(&f);
}

static double rel_rms(const Vec3 *a, const Vec3 *b, int n)
{
    double d = 0, s = 0;
    for (int i = 0; i < n; i++) {
        double dx = a[i].x - b[i].x, dy = a[i].y - b[i].y, dz = a[i].z - b[i].z;
        d += dx * dx + dy * dy + dz * dz;
        s += b[i].x * b[i].x + b[i].y * b[i].y + b[i].z * b[i].z;
    }
    return sqrt(d / s);
}

static void fill(ParticleSystem *ps, int n, double L, double Lz)
{
    particle_system_alloc(ps, n);
    for (int i = 0; i < n; i++) {
        ps->pos[i].x = urand() * L; ps->pos[i].y = urand() * L; ps->pos[i].z = urand() * Lz;
        ps->vel[i].x = ps->vel[i].y = ps->vel[i].z = 0;
        ps->mass[i] = 1; ps->charge[i] = (i % 3 == 0) ? 2.0 : 1.0; ps->species_id[i] = i % 3 == 0;
    }
}

int main(int argc, char **argv)
{
    int p = argc > 1 ? atoi(argv[1]) : 10;
    int Ks[16] = { 2, 3, 8 }, nK = 3;
    if (argc > 2) { nK = 0; for (int a = 2; a < argc && nK < 16; a++) Ks[nK++] = atoi(argv[a]); }
    const int N0 = 300;
    const double L = cbrt((double)N0);

    /* ---- 1. replica test ---- */
    ParticleSystem c;
    fill(&c, N0, L, L);
    Vec3 *F1 = malloc(sizeof(Vec3) * N0), *G1 = malloc(sizeof(Vec3) * N0);
    double U1, V1;
    md_box_aspect_host = 1.0;
    ewald_forces(&c, L, L, F1, &U1);
    fmm_forces(&c, L, 1, p, G1, &V1);
    double fmm_cubic = rel_rms(G1, F1, N0);
    printf("cubic N=%d: FMM p=%d vs Ewald relative RMS force error %.2e, dU/N %.2e\n", N0, p, fmm_cubic, fabs(V1 - U1) / N0);
    /* allpairs, rmax = 0.45 L */
    const double rmax2 = (0.45 * L) * (0.45 * L);
    Vec3 *A1 = malloc(sizeof(Vec3) * N0);
    compute_forces_cpu(&c, A1, L, 1e-4, rmax2, 1.0);
    double UA1 = compute_potential_energy_cpu(&c, L, 1e-4, rmax2, 1.0);

    for (int k = 0; k < nK; k++) {
        const int K = Ks[k], n = K * N0;
        const double Lz = K * L;
        ParticleSystem r;
        particle_system_alloc(&r, n);
        for (int rep = 0; rep < K; rep++)
            for (int i = 0; i < N0; i++) {
                int j = rep * N0 + i;
                r.pos[j] = c.pos[i]; r.pos[j].z += rep * L;
                r.vel[j] = c.vel[i]; r.mass[j] = c.mass[i]; r.charge[j] = c.charge[i]; r.species_id[j] = c.species_id[i];
            }
        Vec3 *F = malloc(sizeof(Vec3) * n), *G = malloc(sizeof(Vec3) * n), *A = malloc(sizeof(Vec3) * n);
        Vec3 *F1r = malloc(sizeof(Vec3) * n), *A1r = malloc(sizeof(Vec3) * n);
        for (int j = 0; j < n; j++) { F1r[j] = F1[j % N0]; A1r[j] = A1[j % N0]; }
        double U, V;
        md_box_aspect_host = K;
        const int with_ewald = K <= 32;
        if (with_ewald) {
            ewald_forces(&r, L, Lz, F, &U);
            check(rel_rms(F, F1r, n) < 1e-11, "replica Ewald: forces vs cubic Ewald, relative RMS %.2e (< %.0e)", rel_rms(F, F1r, n), 1e-11, K);
            check(fabs(U - K * U1) / fabs(K * U1) < 1e-11, "replica Ewald: U_K / (K U_1) - 1 = %.2e (< %.0e)", fabs(U - K * U1) / fabs(K * U1), 1e-11, K);
        }
        fmm_forces(&r, L, K, p, G, &V);
        double e = rel_rms(G, F1r, n);
        check(e < 3.0 * fmm_cubic + 1e-12, "replica FMM: forces vs cubic Ewald, relative RMS %.2e (cubic FMM x 3 = %.2e)", e, 3.0 * fmm_cubic + 1e-12, K);
        check(fabs(V - K * U1) / n < 10.0 * fabs(V1 - U1) / N0 + 1e-10, "replica FMM: |U_K - K U_1| / N = %.2e (< %.2e)", fabs(V - K * U1) / n, 10.0 * fabs(V1 - U1) / N0 + 1e-10, K);
        compute_forces_cpu(&r, A, L, 1e-4, rmax2, 1.0);
        double UA = compute_potential_energy_cpu(&r, L, 1e-4, rmax2, 1.0);
        check(rel_rms(A, A1r, n) < 1e-12, "replica allpairs rmax 0.45 L: forces vs cubic, relative RMS %.2e (< %.0e)", rel_rms(A, A1r, n), 1e-12, K);
        check(fabs(UA - K * UA1) / fabs(K * UA1) < 1e-12, "replica allpairs: U_K / (K U_1) - 1 = %.2e (< %.0e)", fabs(UA - K * UA1) / fabs(K * UA1), 1e-12, K);
        free(F); free(G); free(A); free(F1r); free(A1r);
        particle_system_free(&r);

        if (!with_ewald) continue;
        /* ---- 2. random configuration in the K box ---- */
        ParticleSystem q;
        fill(&q, n, L, Lz);
        Vec3 *FE = malloc(sizeof(Vec3) * n), *FF = malloc(sizeof(Vec3) * n);
        double UE, UF;
        ewald_forces(&q, L, Lz, FE, &UE);
        fmm_forces(&q, L, K, p, FF, &UF);
        double er = rel_rms(FF, FE, n);
        check(er < 3.0 * fmm_cubic + 1e-12, "random K box: FMM vs Ewald relative RMS %.2e (cubic level x 3 = %.2e)", er, 3.0 * fmm_cubic + 1e-12, K);
        check(fabs(UF - UE) / n < 10.0 * fabs(V1 - U1) / N0 + 1e-10, "random K box: FMM vs Ewald |dU| / N = %.2e (< %.2e)", fabs(UF - UE) / n, 10.0 * fabs(V1 - U1) / N0 + 1e-10, K);
        /* net force per species must vanish (Newton's third law across all images) */
        double sx = 0, sy = 0, sz = 0, fn = 0;
        for (int i = 0; i < n; i++) { sx += FE[i].x; sy += FE[i].y; sz += FE[i].z; fn += sqrt(FE[i].x * FE[i].x + FE[i].y * FE[i].y + FE[i].z * FE[i].z); }
        check(sqrt(sx * sx + sy * sy + sz * sz) / fn < 1e-12, "random K box: Ewald |sum F| / sum |F| = %.2e (< %.0e)", sqrt(sx * sx + sy * sy + sz * sz) / fn, 1e-12, K);
        free(FE); free(FF);
        particle_system_free(&q);
    }
    printf("%s (%d failed)\n", fails ? "FAIL" : "ALL PASS", fails);
    return fails ? 1 : 0;
}
