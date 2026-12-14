/* md-sim-80: tests of the entropy diagnostics (src/entropy.c, docs/ENTROPY.txt).
 *   1. Maxwellian sample: the kinetic correction ds is zero after the noise correction (|ds_corr| < 5 sigma),
 *      and the raw value equals -1/2 sum (2l+1)/N on average.
 *   2. Isotropic non-Maxwellian f = f_M (1 + eps L_2^(1/2)(s^2)): second-order ds = -1/2 eps^2 lambda_2,
 *      and against the exact -<(1+eps phi) ln(1+eps phi)>_M (quadrature).
 *   3. Bi-Maxwellian T_par = T(1+2d), T_perp = T(1-d): exact ds = 1/2 ln(1+2d) + ln(1-d), second order -3/2 d^2.
 *   4. Maxwell part: s_M of a Maxwellian sample against -ln n + 3/2 ln(pi vT^2) + 3/2 (exact formula).
 *   5. Ideal gas (uniform random positions): s2 is zero after the counting-noise correction.
 *   6. A displaced simple-cubic lattice (strongly correlated): s2 is large and negative. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "entropy.h"
#include "hermite.h"
#include "particle.h"
#include "params.h"

static unsigned long long rng = 88172645463325252ULL;
static double urand(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return ((rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static double gauss(void)
{
    double u = urand(), v = urand();
    return sqrt(-2.0 * log(u)) * cos(2.0 * M_PI * v);
}

static int fails = 0;
static void check(int ok, const char *what)
{
    printf("  %-74s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) fails++;
}

static void alloc_ps(ParticleSystem *ps, int n)
{
    memset(ps, 0, sizeof(*ps));
    ps->n = n;
    ps->pos = calloc(n, sizeof(Vec3));
    ps->vel = calloc(n, sizeof(Vec3));
    ps->mass = calloc(n, sizeof(double));
    ps->species_id = calloc(n, sizeof(int));
    for (int i = 0; i < n; i++) ps->mass[i] = 1.0;
}
static void free_ps(ParticleSystem *ps)
{
    free(ps->pos); free(ps->vel); free(ps->mass); free(ps->species_id);
}

int main(void)
{
    const int lk_all[][2] = {{0,2},{0,3},{0,4},{1,1},{1,2},{1,3},{2,0},{2,1},{2,2},{3,0},{3,1},{3,2}};
    const int nlk = 12;
    double sum2l1 = 0.0;
    for (int i = 0; i < nlk; i++) sum2l1 += 2.0 * lk_all[i][0] + 1.0;

    /* ---- 1 and 4: Maxwellian sample, several seeds */
    {
        int n = 200000, reps = 8;
        double L = cbrt((double)n), mc = 0.0, m2 = 0.0, mr = 0.0, sMerr = 0.0, gc = 0.0, g2 = 0.0;
        ParticleSystem ps; alloc_ps(&ps, n);
        for (int r = 0; r < reps; r++) {
            for (int i = 0; i < n; i++) { ps.vel[i].x = 0.7 * gauss(); ps.vel[i].y = 0.7 * gauss(); ps.vel[i].z = 0.7 * gauss(); }
            EnKinetic k;
            en_kinetic(&ps, L, 0, nlk, lk_all, &k, NULL);
            mc += k.ds2; m2 += k.ds2 * k.ds2; mr += k.ds2 + k.bias; gc += k.dsg; g2 += k.dsg * k.dsg;
            double exact = -log(n / (L * L * L)) + 1.5 * log(M_PI * k.vT * k.vT) + 1.5;
            sMerr = fmax(sMerr, fabs(k.sM - exact));
        }
        mc /= reps; mr /= reps; gc /= reps;
        double sd = sqrt(fmax(m2 / reps - mc * mc, 0.0)), se = sd / sqrt((double)reps);
        double gse = sqrt(fmax(g2 / reps - gc * gc, 0.0) / reps);
        printf("1. Maxwellian, N %d x %d samples: <ds2_raw> %.3e (expected %.3e), <ds2> %.2e +- %.2e, <dsg> %.2e +- %.2e\n",
               n, reps, mr, -0.5 * sum2l1 / n, mc, se, gc, gse);
        check(fabs(gc) < 5 * gse + 1e-6, "Grad form: corrected value = 0 within 5 standard errors");
        check(fabs(mr + 0.5 * sum2l1 / n) < 5 * se + 0.1 * 0.5 * sum2l1 / n, "raw kinetic correction = -1/2 sum(2l+1)/N on average");
        check(fabs(mc) < 5 * se + 1e-6, "corrected kinetic correction = 0 within 5 standard errors");
        check(sMerr < 1e-12, "4. s_M = -ln n + 3/2 ln(pi vT^2) + 3/2");
        free_ps(&ps);
    }

    /* ---- 2: f = f_M (1 + eps L_2(s^2)) by rejection, vT = 1 */
    {
        int n = 2000000;
        double L = cbrt((double)n);
        ParticleSystem ps; alloc_ps(&ps, n);
        const int lk0[][2] = {{0,2},{0,3},{0,4}};
        for (int e = 0; e < 2; e++) {
            double eps = e == 0 ? 0.05 : 0.1;
            /* rejection from the Maxwellian with weight w = 1 + eps L_2^(1/2)(x), x = s^2 < 30 */
            double wmax = 1.0 + eps * (0.5 * 900.0 + 15.0 / 8.0);
            for (int i = 0; i < n; ) {
                double s[3] = {gauss() / sqrt(2.0), gauss() / sqrt(2.0), gauss() / sqrt(2.0)};
                double x = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
                if (x >= 30.0) continue;
                double w = 1.0 + eps * (0.5 * x * x - 2.5 * x + 15.0 / 8.0);
                if (urand() * wmax < w) { ps.vel[i].x = s[0]; ps.vel[i].y = s[1]; ps.vel[i].z = s[2]; i++; }
            }
            EnKinetic k; double terms[3];
            en_kinetic(&ps, L, 0, 3, lk0, &k, terms);
            /* exact: -<(1+eps phi) ln(1+eps phi)>_M, phi = L_2^(1/2)(x), x = s^2, Maxwell weight 2/sqrt(pi) sqrt(x) e^-x dx */
            double ex = 0.0, dx = 1e-4;
            for (double x = 0.5 * dx; x < 40.0; x += dx) {
                double w = 1.0 + eps * (0.5 * x * x - 2.5 * x + 15.0 / 8.0);
                ex += -(w > 0 ? w * log(w) : 0.0) * 2.0 / sqrt(M_PI) * sqrt(x) * exp(-x) * dx;
            }
            double second = -0.5 * eps * eps * 15.0 / 8.0;
            /* the sample's T is not exactly 1 and M02 carries noise ~ sqrt(15/8 / n): ds error ~ eps * 15/8 * that */
            double tol = 5.0 * eps * 15.0 / 8.0 * sqrt(15.0 / 8.0 / n) + fabs(ex - second);
            double tolg = 5.0 * eps * 15.0 / 8.0 * sqrt(15.0 / 8.0 / n) + 2e-5;
            printf("2. eps %.2f: ds2 %.5f (second order %.5f), Grad form %.5f (exact %.5f), clipped %d (N %d)\n",
                   eps, k.ds2, second, k.dsg, ex, k.nclip, n);
            check(fabs(k.ds2 - second) < tol, "isotropic Grad distribution: ds2 = -1/2 eps^2 lambda_2");
            check(fabs(k.dsg - ex) < tolg, "isotropic Grad distribution: Grad form = exact entropy");
        }
        free_ps(&ps);
    }

    /* ---- 3: bi-Maxwellian */
    {
        int n = 2000000;
        double L = cbrt((double)n);
        ParticleSystem ps; alloc_ps(&ps, n);
        double d = 0.05, Tpar = 1 + 2 * d, Tper = 1 - d;
        for (int i = 0; i < n; i++) {
            ps.vel[i].x = sqrt(Tper) * gauss(); ps.vel[i].y = sqrt(Tper) * gauss(); ps.vel[i].z = sqrt(Tpar) * gauss();
        }
        EnKinetic k; double terms[12];
        en_kinetic(&ps, L, 0, nlk, lk_all, &k, terms);
        double ex = 0.5 * log(1 + 2 * d) + log(1 - d), second = -1.5 * d * d;
        printf("3. bi-Maxwellian d %.2f: M20 term %.6f, ds2 %.6f (second order %.6f), Grad form %.6f (exact %.6f)\n",
               d, terms[6], k.ds2, second, k.dsg, ex);
        check(fabs(k.ds2 - second) < 0.05 * fabs(second), "bi-Maxwellian: ds2 = -3/2 d^2 (l = 2 normalization)");
        check(fabs(k.dsg - ex) < 0.03 * fabs(ex), "bi-Maxwellian: Grad form = exact entropy within 3 %");
        check(fabs(ex - second) < 0.05 * fabs(second), "exact bi-Maxwellian entropy agrees with the second-order value");
        free_ps(&ps);
    }

    /* ---- 5 and 6: pair part */
    {
        SimParams p; memset(&p, 0, sizeof(p));
        p.num_species = 2; p.gr_rmax = 5.0; p.gr_bins = 250;
        int n = 40000;
        p.box_length = cbrt((double)n);
        ParticleSystem ps; alloc_ps(&ps, n);
        double m = 0.0, m2 = 0.0, mraw = 0.0;
        int reps = 6;
        for (int r = 0; r < reps; r++) {
            for (int i = 0; i < n; i++) {
                ps.pos[i].x = urand() * p.box_length; ps.pos[i].y = urand() * p.box_length; ps.pos[i].z = urand() * p.box_length;
                ps.species_id[i] = i % 2;
            }
            double s2r, s2c, s2p[3];
            en_pair(&p, &ps, &s2r, &s2c, s2p);
            m += s2c; m2 += s2c * s2c; mraw += s2r;
        }
        m /= reps; mraw /= reps;
        double se = sqrt(fmax(m2 / reps - m * m, 0.0) / reps);
        printf("5. ideal gas N %d x %d: <s2_raw> %.3e (3 pairs x 250 bins / 2N = %.3e), <s2> %.2e +- %.2e\n",
               n, reps, mraw, -3 * 250 / (2.0 * n), m, se);
        check(fabs(m) < 5 * se + 2e-5, "ideal gas: s2 = 0 after the counting-noise correction");

        /* 6: simple cubic lattice + small Gaussian displacement, one species: g has peaks, s2 << 0 */
        p.num_species = 1;
        int side = 34; n = side * side * side;
        free_ps(&ps); alloc_ps(&ps, n);
        p.box_length = side;
        for (int i = 0; i < n; i++) {
            int a = i % side, b = (i / side) % side, c = i / (side * side);
            ps.pos[i].x = a + 0.15 * gauss(); ps.pos[i].y = b + 0.15 * gauss(); ps.pos[i].z = c + 0.15 * gauss();
        }
        double s2r, s2c, s2p[1];
        en_pair(&p, &ps, &s2r, &s2c, s2p);
        printf("6. displaced lattice N %d: s2 = %.4f (raw %.4f)\n", n, s2c, s2r);
        check(s2c < -0.5, "correlated configuration: s2 is large and negative");
        free_ps(&ps);
    }

    printf(fails ? "FAIL: entropy (%d)\n" : "PASS: entropy diagnostics (Maxwell sample, Grad and bi-Maxwellian against exact, "
           "Maxwell part, ideal-gas and lattice s2)\n", fails);
    return fails != 0;
}
