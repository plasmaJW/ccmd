/* md-sim-71: the Yukawa pair (docs/YUKAWA.txt) on the CPU.
 *  1. Ewald (Salin-Caillol split) == direct sum over periodic images of exp(-kappa r)/r (+ background):
 *     energy and forces, kappa = 0.5 .. 3 (code units), two species of different charge, net charge != 0
 *  2. the Ewald result does not depend on alpha (two alphas)
 *  3. kappa -> 0: Yukawa Ewald -> Coulomb Ewald (the k = 0 term and the background tend to the Coulomb
 *     background -pi Q^2/(2 alpha^2 V))
 *  4. all-pairs (minimum image) == Ewald when exp(-kappa L/2) is negligible
 *  5. soft core: force continuous at rmin and -dU/dr == F inside and outside (the pair functions)
 * Build: make tests/test_yukawa (part of make test). */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "particle.h"
#include "ewald.h"
#include "force.h"
#include "energy.h"
#include "force_core.h"

static int fail = 0;
static void check(const char *what, double v, double lim)
{
    int ok = v <= lim;
    printf("  %-74s %.3e (limit %.0e) %s\n", what, v, lim, ok ? "ok" : "FAIL");
    if (!ok) fail = 1;
}
static unsigned long long rs = 0x2545F4914F6CDD1DULL;
static double urand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (rs >> 11) * (1.0 / 9007199254740992.0); }

/* direct periodic sum: U = 1/2 sum_i sum_j sum_n' q_i q_j e^{-k r}/r + background; F_i likewise */
static double g_upair;   /* the pair part of the last direct sum (scale for relative energy errors) */
static double direct(const ParticleSystem *ps, double L, double kappa, double gamma, Vec3 *F)
{
    const int n = ps->n;
    const double R = 40.0 / kappa;                 /* e^{-40} */
    const int ns = (int)ceil(R / L) + 1;
    double u = 0.0, q = 0.0;
    for (int i = 0; i < n; i++) { F[i].x = F[i].y = F[i].z = 0.0; q += ps->charge[i]; }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double c = gamma * ps->charge[i] * ps->charge[j];
            for (int a = -ns; a <= ns; a++) for (int b = -ns; b <= ns; b++) for (int d = -ns; d <= ns; d++) {
                if (i == j && !a && !b && !d) continue;
                double dx = ps->pos[i].x - ps->pos[j].x + a * L, dy = ps->pos[i].y - ps->pos[j].y + b * L,
                       dz = ps->pos[i].z - ps->pos[j].z + d * L, r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > R * R) continue;
                double r = sqrt(r2), e = exp(-kappa * r);
                u += 0.5 * c * e / r;
                double f = c * e * (1.0 + kappa * r) / (r2 * r);
                F[i].x += f * dx; F[i].y += f * dy; F[i].z += f * dz;
            }
        }
    g_upair = u;
    return u + gamma * q * q * md_yukawa_background(kappa, L * L * L);
}

static double frel(const Vec3 *a, const Vec3 *b, int n)
{
    double e = 0.0, s = 0.0;
    for (int i = 0; i < n; i++) {
        double dx = a[i].x - b[i].x, dy = a[i].y - b[i].y, dz = a[i].z - b[i].z;
        e += dx * dx + dy * dy + dz * dz; s += b[i].x * b[i].x + b[i].y * b[i].y + b[i].z * b[i].z;
    }
    return sqrt(e / s);
}

static double run_ewald(const ParticleSystem *ps, double L, double kappa, double alpha, double tol, double gamma, Vec3 *F)
{
    EwaldCtx e;
    if (ewald_init(&e, ps->n, L, tol, alpha, 0.0, 0, ps->charge) != 0) { fail = 1; return 0.0; }
    if (kappa > 0.0) ewald_set_kappa(&e, kappa);
    double u = 0.0;
    ewald_compute(&e, ps, F, 1e-12, gamma, &u);
    ewald_free(&e);
    return u;
}

int main(void)
{
    printf("Yukawa pair exp(-kappa r)/r (md-sim-71): Ewald, all-pairs, soft core\n");
    const int n = 96;
    const double L = 4.0, gamma = 0.6;
    ParticleSystem ps;
    particle_system_alloc(&ps, n);
    for (int i = 0; i < n; i++) {
        ps.pos[i].x = urand() * L; ps.pos[i].y = urand() * L; ps.pos[i].z = urand() * L;
        ps.charge[i] = (i % 3 == 0) ? 2.0 : 1.0; ps.mass[i] = 1.0; ps.species_id[i] = i % 3 == 0;
    }
    ps.pos[5].x = ps.pos[4].x + 0.05; ps.pos[5].y = ps.pos[4].y; ps.pos[5].z = ps.pos[4].z;   /* a close pair */
    Vec3 *Fd = malloc(sizeof(Vec3) * n), *Fe = malloc(sizeof(Vec3) * n), *Fe2 = malloc(sizeof(Vec3) * n);
    const double kap[3] = { 0.5, 1.3, 3.0 };
    for (int t = 0; t < 3; t++) {
        char b[160];
        double ud = direct(&ps, L, kap[t], gamma, Fd);
        double ue = run_ewald(&ps, L, kap[t], 0.0, 1e-12, gamma, Fe);
        double ue2 = run_ewald(&ps, L, kap[t], 3.2, 1e-12, gamma, Fe2);
        snprintf(b, sizeof b, "kappa %.1f: Ewald energy vs direct image sum (/ pair part)", kap[t]);
        check(b, fabs(ue - ud) / fabs(g_upair), 1e-9);   /* the direct sum adds ~1e8 terms */
        snprintf(b, sizeof b, "kappa %.1f: Ewald forces vs direct image sum (rel RMS)", kap[t]);
        check(b, frel(Fe, Fd, n), 1e-10);
        snprintf(b, sizeof b, "kappa %.1f: Ewald with alpha 3.2 vs automatic alpha (energy / pair part, forces)", kap[t]);
        check(b, fmax(fabs(ue2 - ue) / fabs(g_upair), frel(Fe2, Fe, n)), 1e-10);
    }
    {   /* kappa -> 0 */
        Vec3 *Fc = malloc(sizeof(Vec3) * n);
        double uc = run_ewald(&ps, L, 0.0, 0.0, 1e-12, gamma, Fc);
        /* U(kappa) = U_Coulomb + O(kappa) (e.g. -kappa gamma (Q^2 - sum q^2) / 2): extrapolate linearly to 0 */
        double uy2 = run_ewald(&ps, L, 2e-5, 0.0, 1e-12, gamma, Fe);
        double uy = run_ewald(&ps, L, 1e-5, 0.0, 1e-12, gamma, Fe);
        check("kappa 1e-5, 2e-5 -> 0: Yukawa Ewald energy vs Coulomb Ewald (rel)", fabs(2.0 * uy - uy2 - uc) / fabs(uc), 1e-8);
        check("kappa 1e-5: Yukawa Ewald forces vs Coulomb Ewald (rel RMS)", frel(Fe, Fc, n), 1e-8);
        free(Fc);
    }
    {   /* all-pairs, minimum image, large kappa L/2 (= 20): the pairs beyond L/2 are e^{-20} */
        const double k = 10.0;
        md_force_set_yukawa(k);
        compute_forces_cpu(&ps, Fd, L, 1e-12, 1e18, gamma);
        double ua = compute_potential_energy_cpu(&ps, L, 1e-12, 1e18, gamma);
        md_force_set_yukawa(0.0);
        double ue = run_ewald(&ps, L, k, 0.0, 1e-12, gamma, Fe);
        direct(&ps, L, k, gamma, Fe2);   /* only for g_upair, the scale */
        check("kappa 10 (kappa L/2 = 20): all-pairs energy vs Ewald (/ pair part)", fabs(ua - ue) / fabs(g_upair), 1e-8);
        check("kappa 10: all-pairs forces vs Ewald (rel RMS)", frel(Fd, Fe, n), 1e-8);
    }
    {   /* soft core */
        const double k = 1.3, rmin2 = 0.01, rmin = 0.1, c = 1.0;
        double fo = md_yukawa_factor(rmin2 * (1 + 1e-12), rmin2, k, c) * rmin, fi = md_yukawa_factor(rmin2 * (1 - 1e-12), rmin2, k, c) * rmin;
        check("soft core: |F| continuous at rmin (rel jump)", fabs(fo - fi) / fo, 1e-10);
        double uo = md_yukawa_potential(rmin2 * (1 + 1e-12), rmin2, k, c, 0), ui = md_yukawa_potential(rmin2 * (1 - 1e-12), rmin2, k, c, 0);
        check("soft core: U continuous at rmin (rel jump)", fabs(uo - ui) / uo, 1e-10);
        double m = 0.0;
        for (double r = 0.01; r < 3.0; r *= 1.05) {
            double h = 1e-6 * r, fnum = -(md_yukawa_potential((r + h) * (r + h), rmin2, k, c, 0) - md_yukawa_potential((r - h) * (r - h), rmin2, k, c, 0)) / (2 * h);
            double f = md_yukawa_factor(r * r, rmin2, k, c) * r;
            m = fmax(m, fabs(fnum - f) / fabs(f));
            fnum = -(md_yukawa_ewald_real_potential((r + h) * (r + h), rmin2, 0.9, k, c) - md_yukawa_ewald_real_potential((r - h) * (r - h), rmin2, 0.9, k, c)) / (2 * h);
            f = md_yukawa_ewald_real_factor(r * r, rmin2, 0.9, k, c) * r;
            m = fmax(m, fabs(fnum - f) / fabs(f));
        }
        check("pair functions: -dU/dr == F (all-pairs and Ewald real space, 0.01 < r < 3)", m, 1e-7);
    }
    free(Fd); free(Fe); free(Fe2);
    particle_system_free(&ps);
    if (fail) { printf("FAIL: Yukawa\n"); return 1; }
    printf("PASS: Yukawa Ewald == direct image sum (kappa 0.5-3), alpha independent, -> Coulomb as kappa -> 0; all-pairs == Ewald at large kappa; soft core consistent\n");
    return 0;
}
