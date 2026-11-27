/* Checks of the Ewald solver (src/ewald.c):
 *
 *  1. Madelung energies of sc / bcc / fcc lattices with a neutralizing
 *     background (literature: -0.8800594, -0.8959293, -0.8958736 e^2/a_ws).
 *  2. alpha independence: two very different splittings at tol=1e-12 give
 *     the same forces and energy (the split is exact, only truncation errs).
 *  3. Accuracy at a production tolerance (1e-6) against the 1e-12 result.
 *  4. Force = -dU/dx by central finite differences (energy and force are the
 *     same function, including the soft core).
 *  5. Total force = 0 (momentum conservation).
 *  6. Soft core: a pair closer than rmin; the Ewald force difference to a
 *     run with rmin -> 0 equals the analytic soft-core correction.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ewald.h"

static int fail = 0;
static void check(const char *what, double val, double lim)
{
    int ok = val <= lim;
    printf("  %-58s %.3e  (limit %.0e) %s\n", what, val, lim, ok ? "ok" : "FAIL");
    if (!ok) fail = 1;
}

static void lattice(ParticleSystem *ps, const double (*b)[3], int nb, int rep)
{
    particle_system_alloc(ps, nb * rep * rep * rep);
    int k = 0;
    for (int x = 0; x < rep; x++) for (int y = 0; y < rep; y++) for (int z = 0; z < rep; z++)
        for (int j = 0; j < nb; j++) {
            ps->pos[k].x = x + b[j][0]; ps->pos[k].y = y + b[j][1]; ps->pos[k].z = z + b[j][2];
            ps->vel[k].x = ps->vel[k].y = ps->vel[k].z = 0.0;
            ps->mass[k] = 1.0; ps->charge[k] = 1.0; ps->species_id[k] = 0; k++;
        }
}

static double maxdiff(const Vec3 *a, const Vec3 *b, int n)
{
    double m = 0.0;
    for (int i = 0; i < n; i++) {
        m = fmax(m, fabs(a[i].x - b[i].x)); m = fmax(m, fabs(a[i].y - b[i].y)); m = fmax(m, fabs(a[i].z - b[i].z));
    }
    return m;
}

int main(void)
{
    /* ---- 1. Madelung ---- */
    printf("1. Madelung energies (charges +1, gamma = 1, background included)\n");
    const double sc[1][3] = {{0, 0, 0}};
    const double bcc[2][3] = {{0, 0, 0}, {.5, .5, .5}};
    const double fcc[4][3] = {{0, 0, 0}, {.5, .5, 0}, {.5, 0, .5}, {0, .5, .5}};
    const struct { const char *name; const double (*b)[3]; int nb; double ref; } lat[3] = {
        {"sc", sc, 1, -0.8800594}, {"bcc", bcc, 2, -0.8959293}, {"fcc", fcc, 4, -0.8958736}};
    for (int t = 0; t < 3; t++) {
        ParticleSystem ps;
        int rep = 3;
        lattice(&ps, lat[t].b, lat[t].nb, rep);
        double L = rep, nden = ps.n / (L * L * L), aws = cbrt(3.0 / (4.0 * M_PI * nden));
        EwaldCtx e;
        ewald_init(&e, ps.n, L, 1e-12, 0, 0, 0, ps.charge);
        Vec3 *f = malloc(sizeof(Vec3) * ps.n);
        double pe;
        ewald_compute(&e, &ps, f, 1e-12, 1.0, &pe);
        char buf[96];
        snprintf(buf, sizeof(buf), "%s: |U/N a_ws - (%.7f)|  (U/N a_ws = %.7f)", lat[t].name, lat[t].ref, pe / ps.n * aws);
        check(buf, fabs(pe / ps.n * aws - lat[t].ref), 2e-7);
        double fm = 0; for (int i = 0; i < ps.n; i++) fm = fmax(fm, fabs(f[i].x) + fabs(f[i].y) + fabs(f[i].z));
        snprintf(buf, sizeof(buf), "%s: max |F| on a perfect lattice", lat[t].name);
        check(buf, fm, 1e-9);
        free(f); ewald_free(&e); particle_system_free(&ps);
    }

    /* random configuration, two species with different charges */
    int n = 200;
    double L = cbrt((double)n), gamma = 0.5, rmin2 = 1e-4;
    ParticleSystem ps;
    particle_system_alloc(&ps, n);
    srand(42);
    for (int i = 0; i < n; i++) {
        ps.pos[i].x = L * rand() / RAND_MAX - 0.5 * L;
        ps.pos[i].y = L * rand() / RAND_MAX - 0.5 * L;
        ps.pos[i].z = L * rand() / RAND_MAX - 0.5 * L;
        ps.mass[i] = 1.0; ps.charge[i] = (i % 3 == 0) ? 2.0 : 1.0; ps.species_id[i] = 0;
        ps.vel[i].x = ps.vel[i].y = ps.vel[i].z = 0.0;
    }
    /* put one pair inside the soft core */
    ps.pos[1] = ps.pos[0]; ps.pos[1].x += 0.006;

    Vec3 *f1 = malloc(sizeof(Vec3) * n), *f2 = malloc(sizeof(Vec3) * n), *f3 = malloc(sizeof(Vec3) * n);
    double u1, u2, u3;
    EwaldCtx e1, e2, e3;

    printf("2. alpha independence (tol 1e-12, rc = L/2 vs rc = 0.3 L)\n");
    ewald_init(&e1, n, L, 1e-12, 0, 0.5 * L, 0, ps.charge);
    ewald_init(&e2, n, L, 1e-12, 0, 0.3 * L, 0, ps.charge);
    ewald_compute(&e1, &ps, f1, rmin2, gamma, &u1);
    ewald_compute(&e2, &ps, f2, rmin2, gamma, &u2);
    double fscale = 0; for (int i = 0; i < n; i++) fscale = fmax(fscale, sqrt(f1[i].x * f1[i].x + f1[i].y * f1[i].y + f1[i].z * f1[i].z));
    printf("     (alpha %.3f vs %.3f, nmax %d vs %d, max |F| = %.3g)\n", e1.alpha, e2.alpha, e1.nmax, e2.nmax, fscale);
    check("max |F(alpha1) - F(alpha2)| / max|F|", maxdiff(f1, f2, n) / fscale, 1e-11);
    check("|U(alpha1) - U(alpha2)| / |U|", fabs(u1 - u2) / fabs(u1), 1e-11);

    printf("3. production tolerance 1e-6 (auto parameters) vs 1e-12\n");
    ewald_init(&e3, n, L, 1e-6, 0, 0, 0, ps.charge);
    ewald_report(&e3, stdout, gamma);
    ewald_compute(&e3, &ps, f3, rmin2, gamma, &u3);
    double rms = 0, rmsf = 0;
    for (int i = 2; i < n; i++) {   /* skip the soft-core pair: |F| ~ 1e4 would hide everything */
        double dx = f3[i].x - f1[i].x, dy = f3[i].y - f1[i].y, dz = f3[i].z - f1[i].z;
        rms += dx * dx + dy * dy + dz * dz;
        rmsf += f1[i].x * f1[i].x + f1[i].y * f1[i].y + f1[i].z * f1[i].z;
    }
    printf("     RMS force error %.2e (Kolafa-Perram estimate %.2e)\n", sqrt(rms / (n - 2)), gamma * sqrt(e3.err_real * e3.err_real + e3.err_k * e3.err_k));
    check("RMS |F(tol 1e-6) - F(exact)| / RMS |F| (soft-core pair excluded)", sqrt(rms / rmsf), 1e-5);
    check("|U(tol 1e-6) - U(exact)| / |U|", fabs(u3 - u1) / fabs(u1), 1e-5);

    printf("4. F = -dU/dx (central differences, h = 1e-5, tol 1e-12)\n");
    double worst = 0;
    for (int t = 0; t < 4; t++) {
        int i = (t == 0) ? 0 : 7 * t;     /* particle 0 is in the soft-core pair */
        for (int d = 0; d < 3; d++) {
            double *x = (d == 0) ? &ps.pos[i].x : (d == 1) ? &ps.pos[i].y : &ps.pos[i].z;
            double h = 1e-5, up, um, x0 = *x;
            *x = x0 + h; ewald_compute(&e1, &ps, f2, rmin2, gamma, &up);
            *x = x0 - h; ewald_compute(&e1, &ps, f2, rmin2, gamma, &um);
            *x = x0;
            double fd = -(up - um) / (2 * h);
            double an = (d == 0) ? f1[i].x : (d == 1) ? f1[i].y : f1[i].z;
            worst = fmax(worst, fabs(fd - an) / fmax(1.0, fabs(an)));
        }
    }
    check("max |F_analytic + dU/dx| / max(1,|F|)", worst, 1e-6);

    printf("5. momentum\n");
    double sx = 0, sy = 0, sz = 0;
    for (int i = 0; i < n; i++) { sx += f1[i].x; sy += f1[i].y; sz += f1[i].z; }
    check("|sum F| / max|F|", sqrt(sx * sx + sy * sy + sz * sz) / fscale, 1e-12);

    printf("6. soft core (pair 0-1 at r = 0.006 < rmin = 0.01)\n");
    ewald_compute(&e1, &ps, f2, 1e-30, gamma, NULL);       /* bare Coulomb */
    double r = 0.006, c = gamma * ps.charge[0] * ps.charge[1];
    double expect = c * (1.0 / (rmin2 * r) - 1.0 / (r * r * r)) * r;   /* along +x, on particle 1 */
    /* on particle 1 the displacement r1 - r0 = +0.006 x */
    double got = f1[1].x - f2[1].x;
    check("|dF_x(soft - bare) - analytic| / |analytic|", fabs(got - expect) / fabs(expect), 1e-9);

    /* ---- 7. virial tensor (md-sim-47, ewald_virial) ---- */
    printf("7. virial tensor W_ab = -dU/d strain_ab\n");
    {
        double W1[6], W2[6], Wb[6], ub, uv;
        ewald_virial(&e1, &ps, rmin2, gamma, W1, &uv);
        ewald_virial(&e2, &ps, rmin2, gamma, W2, NULL);
        double dmax = 0.0;
        for (int c = 0; c < 6; c++) dmax = fmax(dmax, fabs(W1[c] - W2[c]));
        check("alpha independence: max |W(rc L/2) - W(rc 0.3L)| / |U|", dmax / fabs(u1), 1e-10);
        check("ewald_virial pe == ewald_compute pe (relative)", fabs(uv - u1) / fabs(u1), 1e-13);
        /* bare Coulomb is homogeneous of degree -1: trace W = U */
        ewald_virial(&e1, &ps, 1e-30, gamma, Wb, &ub);
        check("bare Coulomb: |trace W - U| / |U|", fabs(Wb[0] + Wb[1] + Wb[2] - ub) / fabs(ub), 1e-11);
        /* soft core: the pair 0-1 inside rmin adds c (2 r/rmin^2 - 2/rmin) to trace W - U */
        double r = 0.006, c = gamma * ps.charge[0] * ps.charge[1], rm = sqrt(rmin2);
        double expect = c * (2.0 * r / rmin2 - 2.0 / rm);
        double got = (W1[0] + W1[1] + W1[2] - uv);
        check("soft core: |(trace W - U) - c(2r/rmin^2 - 2/rmin)| / |that|", fabs(got - expect) / fabs(expect), 1e-9);
        /* 90-degree rotation about z: (x, y) -> (-y, x) maps W to R W R^T */
        ParticleSystem pr;
        particle_system_alloc(&pr, n);
        for (int i = 0; i < n; i++) {
            pr.pos[i].x = -ps.pos[i].y; pr.pos[i].y = ps.pos[i].x; pr.pos[i].z = ps.pos[i].z;
            pr.vel[i] = ps.vel[i]; pr.mass[i] = ps.mass[i]; pr.charge[i] = ps.charge[i]; pr.species_id[i] = 0;
        }
        double Wr[6];
        ewald_virial(&e1, &pr, rmin2, gamma, Wr, NULL);
        const double expect_r[6] = {W1[1], W1[0], W1[2], -W1[3], -W1[5], W1[4]};
        double rmax_d = 0.0, wscale = 0.0;
        for (int k = 0; k < 6; k++) { rmax_d = fmax(rmax_d, fabs(Wr[k] - expect_r[k])); wscale = fmax(wscale, fabs(W1[k])); }
        check("rotation by 90 deg about z: max |W' - R W R^T| / max |W|", rmax_d / wscale, 1e-10);
        printf("     W = (%.6g %.6g %.6g | %.4g %.4g %.4g), U = %.6g\n", W1[0], W1[1], W1[2], W1[3], W1[4], W1[5], uv);
        particle_system_free(&pr);
        /* perfect bcc lattice: W = U/3 delta (isotropic Madelung pressure), no shear */
        ParticleSystem pl;
        lattice(&pl, bcc, 2, 3);
        EwaldCtx el;
        ewald_init(&el, pl.n, 3.0, 1e-12, 0, 0, 0, pl.charge);
        double Wl[6], ul;
        ewald_virial(&el, &pl, 1e-12, 1.0, Wl, &ul);
        double iso = fmax(fabs(Wl[0] - ul / 3), fmax(fabs(Wl[1] - ul / 3), fabs(Wl[2] - ul / 3)));
        double shr = fmax(fabs(Wl[3]), fmax(fabs(Wl[4]), fabs(Wl[5])));
        check("bcc lattice: max |W_aa - U/3| / |U|", iso / fabs(ul), 1e-11);
        check("bcc lattice: max |W_ab (a != b)| / |U|", shr / fabs(ul), 1e-11);
        ewald_free(&el); particle_system_free(&pl);
    }

    free(f1); free(f2); free(f3);
    ewald_free(&e1); ewald_free(&e2); ewald_free(&e3);
    particle_system_free(&ps);
    if (fail) { printf("FAIL: Ewald\n"); return 1; }
    printf("PASS: Ewald (Madelung, alpha independence, accuracy, F=-dU/dx, momentum, soft core, virial)\n");
    return 0;
}
