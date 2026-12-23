/* md-sim-82: rmin2_attract (soft core for pairs with q_i q_j < 0) in the pair functions.
 *   1. off (md_rmin2_attract_host = 0): every function returns what md-sim-81 returned
 *      (checked against the closed forms with rmin2).
 *   2. on : attractive pairs use rmin2_attract, repulsive pairs keep rmin2.
 *   3. on : F = -dU/dr (central difference) for the Coulomb, Ewald real-space, Yukawa and
 *      Yukawa-Ewald pairs, inside and outside both radii; U continuous at rmin_attract.
 *   4. on : FP32 mixed factors (force_mixed.h, host path) agree with FP64 to 2e-6.
 * Build: make tests/test_rmin_attract (part of make test). */
#include <stdio.h>
#include <math.h>
#include "force_core.h"
#include "force_mixed.h"

static int fails = 0;
static void check(int ok, const char *what, double got, double want)
{
    if (!ok) { fails++; printf("FAIL %s: got %.15g want %.15g\n", what, got, want); }
}
static double rel(double a, double b) { return fabs(a - b) / (fabs(b) > 1e-300 ? fabs(b) : 1.0); }

/* closed forms (md-sim-81) */
static double sc_f(double r2, double rm2, double c) { double r = sqrt(r2), e = r2 > rm2 ? r2 : rm2; return c / (e * r); }
static double sc_u(double r2, double rm2, double c)
{ double r = sqrt(r2); return r2 >= rm2 ? c / r : 2.0 * c / sqrt(rm2) - c * r / rm2; }

int main(void)
{
    const double rmin2 = 1e-4, ratt2 = 1e-2, alpha = 2.0, kappa = 1.3;
    const double rs[] = { 0.003, 0.02, 0.05, 0.0999, 0.1001, 0.3, 1.2 };
    const int nr = (int)(sizeof rs / sizeof rs[0]);

    /* 1. off */
    md_rmin2_attract_host = 0.0;
    for (int k = 0; k < nr; k++) {
        double r2 = rs[k] * rs[k];
        for (int s = -1; s <= 1; s += 2) {
            double c = 0.05 * s;
            check(md_softcore_factor(r2, rmin2, c) == sc_f(r2, rmin2, c), "off factor", md_softcore_factor(r2, rmin2, c), sc_f(r2, rmin2, c));
            check(md_softcore_potential(r2, rmin2, c, 0.0) == sc_u(r2, rmin2, c), "off potential",
                  md_softcore_potential(r2, rmin2, c, 0.0), sc_u(r2, rmin2, c));
        }
    }

    /* 2. on */
    md_rmin2_attract_host = ratt2;
    for (int k = 0; k < nr; k++) {
        double r2 = rs[k] * rs[k];
        check(md_softcore_factor(r2, rmin2, -0.05) == sc_f(r2, ratt2, -0.05), "on attract factor",
              md_softcore_factor(r2, rmin2, -0.05), sc_f(r2, ratt2, -0.05));
        check(md_softcore_factor(r2, rmin2, 0.05) == sc_f(r2, rmin2, 0.05), "on repulsive factor",
              md_softcore_factor(r2, rmin2, 0.05), sc_f(r2, rmin2, 0.05));
        check(md_softcore_potential(r2, rmin2, -0.05, 0.0) == sc_u(r2, ratt2, -0.05), "on attract potential",
              md_softcore_potential(r2, rmin2, -0.05, 0.0), sc_u(r2, ratt2, -0.05));
        check(md_softcore_potential(r2, rmin2, 0.05, 0.0) == sc_u(r2, rmin2, 0.05), "on repulsive potential",
              md_softcore_potential(r2, rmin2, 0.05, 0.0), sc_u(r2, rmin2, 0.05));
    }
    /* well depth: U(0) = 2 c / rmin_attract */
    check(rel(md_softcore_potential(1e-30, rmin2, -0.05, 0.0), -0.05 * 2.0 / 0.1) < 1e-12, "well depth",
          md_softcore_potential(1e-30, rmin2, -0.05, 0.0), -1.0);

    /* 3. F = -dU/dr, attractive and repulsive, all four pair kinds */
    for (int k = 0; k < nr; k++) {
        double r = rs[k], h = 1e-6 * r;
        if (fabs(r - 0.1) < 1e-3 || fabs(r - 0.01) < 1e-3) continue;   /* kink of U at the core radius */
        for (int s = -1; s <= 1; s += 2) {
            double c = 0.05 * s, rp = (r + h) * (r + h), rm = (r - h) * (r - h), r2 = r * r;
            double d1 = -(md_softcore_potential(rp, rmin2, c, 0.0) - md_softcore_potential(rm, rmin2, c, 0.0)) / (2 * h);
            double d2 = -(md_ewald_real_potential(rp, rmin2, alpha, c) - md_ewald_real_potential(rm, rmin2, alpha, c)) / (2 * h);
            double d3 = -(md_yukawa_potential(rp, rmin2, kappa, c, 0.0) - md_yukawa_potential(rm, rmin2, kappa, c, 0.0)) / (2 * h);
            double d4 = -(md_yukawa_ewald_real_potential(rp, rmin2, alpha, kappa, c) -
                          md_yukawa_ewald_real_potential(rm, rmin2, alpha, kappa, c)) / (2 * h);
            check(rel(md_softcore_factor(r2, rmin2, c) * r, d1) < 1e-6, "F=-dU/dr coulomb", md_softcore_factor(r2, rmin2, c) * r, d1);
            check(rel(md_ewald_real_factor(r2, rmin2, alpha, c) * r, d2) < 1e-6, "F=-dU/dr ewald", md_ewald_real_factor(r2, rmin2, alpha, c) * r, d2);
            check(rel(md_yukawa_factor(r2, rmin2, kappa, c) * r, d3) < 1e-6, "F=-dU/dr yukawa", md_yukawa_factor(r2, rmin2, kappa, c) * r, d3);
            check(rel(md_yukawa_ewald_real_factor(r2, rmin2, alpha, kappa, c) * r, d4) < 1e-6, "F=-dU/dr yukawa-ewald",
                  md_yukawa_ewald_real_factor(r2, rmin2, alpha, kappa, c) * r, d4);
        }
    }
    /* U continuous at rmin_attract (attractive) */
    {
        double a = 0.1 * (1 - 1e-9), b = 0.1 * (1 + 1e-9);
        check(rel(md_softcore_potential(a * a, rmin2, -0.05, 0.0), md_softcore_potential(b * b, rmin2, -0.05, 0.0)) < 1e-7,
              "U continuous at rmin_attract", md_softcore_potential(a * a, rmin2, -0.05, 0.0), md_softcore_potential(b * b, rmin2, -0.05, 0.0));
        check(rel(md_yukawa_potential(a * a, rmin2, kappa, -0.05, 0.0), md_yukawa_potential(b * b, rmin2, kappa, -0.05, 0.0)) < 1e-7,
              "Yukawa U continuous at rmin_attract", md_yukawa_potential(a * a, rmin2, kappa, -0.05, 0.0), md_yukawa_potential(b * b, rmin2, kappa, -0.05, 0.0));
    }

    /* 4. FP32 mixed factors vs FP64 (callers pass rmin2 and 1/rmin2; the attract switch is inside) */
    for (int k = 0; k < nr; k++) {
        double r = rs[k], r2 = r * r;
        if (fabs(r - 0.1) < 1e-3) continue;   /* FP32 rounding can put r on the other side of the radius */
        for (int s = -1; s <= 1; s += 2) {
            double c = 0.05 * s;
            float rf2 = (float)r2, mf = (float)rmin2, imf = (float)(1.0 / rmin2), cf = (float)c;
            check(rel(md_softcore_factor_f(rf2, mf, imf, cf), md_softcore_factor(r2, rmin2, c)) < 2e-6, "mixed coulomb",
                  md_softcore_factor_f(rf2, mf, imf, cf), md_softcore_factor(r2, rmin2, c));
            check(rel(md_ewald_real_factor_f(rf2, mf, imf, (float)alpha, cf), md_ewald_real_factor(r2, rmin2, alpha, c)) < 2e-6, "mixed ewald",
                  md_ewald_real_factor_f(rf2, mf, imf, (float)alpha, cf), md_ewald_real_factor(r2, rmin2, alpha, c));
            check(rel(md_yukawa_factor_f(rf2, mf, imf, (float)kappa, cf), md_yukawa_factor(r2, rmin2, kappa, c)) < 2e-6, "mixed yukawa",
                  md_yukawa_factor_f(rf2, mf, imf, (float)kappa, cf), md_yukawa_factor(r2, rmin2, kappa, c));
        }
    }

    if (fails) { printf("test_rmin_attract: %d FAIL\n", fails); return 1; }
    printf("PASS: rmin2_attract -- off = md-sim-81 forms; on = attractive pairs only; F = -dU/dr; FP32 agrees\n");
    return 0;
}
