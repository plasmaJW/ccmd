/* Two-species temperature relaxation -- the end-to-end multi-species check.
 *
 * Setup: two like-charged species (so the system is repulsive and stable)
 * that differ in BOTH mass and initial temperature:
 *
 *   species 0:  m = 1,  Z = +1,  T = 2.0   (light, hot)
 *   species 1:  m = 4,  Z = +1,  T = 0.5   (heavy, cold)
 *
 * Temperatures below are quoted in the gamma-mode convention (the value a
 * user would type in); the stored/sampled value is half that, and the
 * reported value is scaled back by 2 -- see mode.c and params.h.
 *
 * What this validates that a single-species run cannot:
 *
 *  1. MOMENTUM CONSERVATION with unequal masses. Newton's third law is
 *     applied as equal-and-opposite FORCE, so equal-and-opposite momentum
 *     only follows if each particle's own mass is used in the integrator.
 *     A bug that used one global mass would break this immediately.
 *
 *  2. ENERGY CONSERVATION for a mixed system.
 *
 *  3. RELAXATION: the species start 4x apart in temperature and must
 *     converge toward a common temperature through collisions. This
 *     exercises the cross-species force path (species 0 <-> species 1),
 *     which a one-species run never touches.
 *
 *  4. EQUIPARTITION, the quantitative prediction: at equilibrium the two
 *     species share a TEMPERATURE, not a speed. Since T = m*<dv^2>, the
 *     heavy species must end up with a smaller thermal speed by exactly
 *     sqrt(m_0/m_1) = 1/2. This is checked independently of any
 *     prediction about what the common temperature's value is.
 *
 * Note on what is NOT predicted here: the final common temperature is
 * deliberately not compared against the naive count-weighted mean of the
 * two initial temperatures. Random uniform initialization is not an
 * equilibrium configuration, so a nontrivial amount of potential energy
 * converts to kinetic energy early in the run and the mixture settles
 * hotter than that mean. That is physics, not a bug -- see the
 * "Known limitations" note about un-thermostatted initial conditions.
 *
 * Note on r_max: this scenario runs with NO interaction cutoff. A hard
 * cutoff makes the pair potential jump discontinuously as pairs cross
 * r_max, which shows up as energy non-conservation that does NOT shrink
 * when dt is reduced. Measured here: with a cutoff at L/2 the energy
 * drift sits at ~4e-3 regardless of dt, while with no cutoff it falls to
 * ~1e-6. Since this scenario uses energy conservation as one of its
 * pass criteria, the cutoff has to be off for the criterion to mean
 * anything.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "params.h"
#include "particle.h"
#include "init.h"
#include "force.h"
#include "integrate.h"
#include "moments.h"
#include "energy.h"

/* Total (not mass-weighted-averaged) momentum of the whole system. */
static Vec3 total_momentum(const ParticleSystem *ps)
{
    Vec3 p = { 0.0, 0.0, 0.0 };
    for (int i = 0; i < ps->n; i++) {
        p.x += ps->mass[i] * ps->vel[i].x;
        p.y += ps->mass[i] * ps->vel[i].y;
        p.z += ps->mass[i] * ps->vel[i].z;
    }
    return p;
}

static double vec_norm(Vec3 v)
{
    return sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

int main(void)
{
    /* input temperatures in the gamma-mode (typed-in) convention */
    const double T0_in = 2.0;
    const double T1_in = 0.5;
    const double REPORT_SCALE = 2.0; /* stored value is halved; report x2 */

    SpeciesParams sp[2];
    sp[0].count = 200; sp[0].mass = 1.0; sp[0].charge = 1.0; sp[0].temperature = T0_in / 2.0;
    sp[1].count = 200; sp[1].mass = 4.0; sp[1].charge = 1.0; sp[1].temperature = T1_in / 2.0;

    int n_total = sp[0].count + sp[1].count;
    double coupling_gamma = 1.0;
    double gamma = coupling_gamma / 2.0;
    double L     = cbrt((double)n_total);   /* inter-particle spacing = 1 */
    double rmin2 = 0.01;
    double rmax2 = 1.0e18;                   /* no cutoff -- see header note */
    double dt      = 0.002;
    long   n_steps = 10000;                  /* t_end = 20, well past convergence */

    ParticleSystem ps;
    if (init_particles_random_maxwellian(&ps, sp, 2, L, 999u) != 0) {
        fprintf(stderr, "Error: initialization failed\n");
        return 1;
    }

    Vec3 *force     = malloc((size_t)ps.n * sizeof(Vec3));
    Vec3 *force_new = malloc((size_t)ps.n * sizeof(Vec3));
    if (!force || !force_new) {
        fprintf(stderr, "Error: allocation failed\n");
        particle_system_free(&ps);
        return 1;
    }
    compute_forces_cpu(&ps, force, L, rmin2, rmax2, gamma);

    double energy0 = compute_total_energy_cpu(&ps, L, rmin2, rmax2, gamma);
    Vec3   p0      = total_momentum(&ps);
    double T0_start = REPORT_SCALE * compute_species_temperature(&ps, 0);
    double T1_start = REPORT_SCALE * compute_species_temperature(&ps, 1);
    double gap_start = fabs(T0_start - T1_start);

    FILE *out = fopen("output/two_species_relaxation.csv", "w");
    if (!out) {
        fprintf(stderr, "Error: cannot open output/two_species_relaxation.csv\n");
        particle_system_free(&ps);
        free(force); free(force_new);
        return 1;
    }
    fprintf(out, "step,time,T_species0,T_species1,T_global,energy,momentum_mag\n");

    printf("Two-species temperature relaxation\n");
    printf("  species 0: m=%.1f Z=%+.1f  T_in=%.2f   (light, hot)\n", sp[0].mass, sp[0].charge, T0_in);
    printf("  species 1: m=%.1f Z=%+.1f  T_in=%.2f   (heavy, cold)\n", sp[1].mass, sp[1].charge, T1_in);
    printf("  Gamma=%.2f  N=%d  L=%.4f  dt=%.4f  t_end=%.1f  (no r_max cutoff)\n\n",
           coupling_gamma, n_total, L, dt, n_steps * dt);
    printf("%-10s %-12s %-12s %-12s %-10s\n", "time", "T_species0", "T_species1", "|T0-T1|", "|dE/E|");

    /* time-average the final temperatures over the last quarter of the run,
     * since with 200 particles per species the instantaneous values bounce
     * around by a few percent */
    long avg_start = (long)(n_steps * 0.75);
    double T0_acc = 0.0, T1_acc = 0.0;
    double sigma0_acc = 0.0, sigma1_acc = 0.0;
    int    acc_count = 0;
    double max_energy_drift = 0.0;
    double max_momentum_drift = 0.0;

    for (long step = 0; step <= n_steps; step++) {
        double T0 = REPORT_SCALE * compute_species_temperature(&ps, 0);
        double T1 = REPORT_SCALE * compute_species_temperature(&ps, 1);

        if (step % 250 == 0) {
            double E = compute_total_energy_cpu(&ps, L, rmin2, rmax2, gamma);
            Vec3   p = total_momentum(&ps);
            Vec3   dp = { p.x - p0.x, p.y - p0.y, p.z - p0.z };
            double drift = fabs((E - energy0) / energy0);
            if (drift > max_energy_drift)        max_energy_drift = drift;
            if (vec_norm(dp) > max_momentum_drift) max_momentum_drift = vec_norm(dp);

            fprintf(out, "%ld,%.4f,%.6f,%.6f,%.6f,%.8e,%.6e\n",
                    step, step * dt, T0, T1,
                    REPORT_SCALE * compute_temperature(&ps), E, vec_norm(p));

            if (step % 2000 == 0) {
                printf("%-10.2f %-12.4f %-12.4f %-12.4f %-10.2e\n",
                       step * dt, T0, T1, fabs(T0 - T1), drift);
            }
        }

        if (step >= avg_start) {
            T0_acc += T0;
            T1_acc += T1;
            /* thermal speed per component: sigma = sqrt(T_stored/m) = sqrt((T/2)/m) */
            sigma0_acc += sqrt((T0 / REPORT_SCALE) / sp[0].mass);
            sigma1_acc += sqrt((T1 / REPORT_SCALE) / sp[1].mass);
            acc_count++;
        }

        verlet_step(&ps, force, force_new, dt, compute_forces_cpu, L, rmin2, rmax2, gamma);
        Vec3 *tmp = force; force = force_new; force_new = tmp;
    }

    fclose(out);

    double T0_final = T0_acc / acc_count;
    double T1_final = T1_acc / acc_count;
    double gap_final = fabs(T0_final - T1_final);
    double sigma_ratio = (sigma1_acc / acc_count) / (sigma0_acc / acc_count);
    double sigma_ratio_pred = sqrt(sp[0].mass / sp[1].mass);

    printf("\nStart:  T0=%.4f  T1=%.4f  gap=%.4f\n", T0_start, T1_start, gap_start);
    printf("Final (time-averaged over last 25%%):\n");
    printf("  T0=%.4f  T1=%.4f  gap=%.4f  (%.1f%% of the starting gap)\n",
           T0_final, T1_final, gap_final, gap_final / gap_start * 100.0);
    printf("  thermal speed ratio sigma1/sigma0 = %.4f, equipartition predicts %.4f\n",
           sigma_ratio, sigma_ratio_pred);
    printf("  max |dE/E|          = %.3e\n", max_energy_drift);
    printf("  max |dp| (momentum) = %.3e   (must be ~machine precision)\n", max_momentum_drift);
    printf("Trajectory written to output/two_species_relaxation.csv\n");

    particle_system_free(&ps);
    free(force);
    free(force_new);

    int pass = 1;
    /* momentum must be conserved essentially exactly: forces are applied
     * as equal-and-opposite pairs, so only roundoff should accumulate */
    if (max_momentum_drift > 1e-10) {
        printf("\nFAIL: momentum not conserved (max drift %.3e) -- check per-particle mass in the integrator\n",
               max_momentum_drift);
        pass = 0;
    }
    if (max_energy_drift > 1e-4) {
        printf("\nFAIL: energy drift %.3e is too large\n", max_energy_drift);
        pass = 0;
    }
    /* relaxation must actually have happened */
    if (gap_final > 0.15 * gap_start) {
        printf("\nFAIL: species temperatures did not converge (gap still %.1f%% of initial)\n",
               gap_final / gap_start * 100.0);
        pass = 0;
    }
    /* equipartition: equal temperature, hence speed ratio sqrt(m0/m1) */
    if (fabs(sigma_ratio - sigma_ratio_pred) / sigma_ratio_pred > 0.10) {
        printf("\nFAIL: thermal speed ratio %.4f deviates from equipartition prediction %.4f\n",
               sigma_ratio, sigma_ratio_pred);
        pass = 0;
    }

    if (pass) {
        printf("\nPASS: momentum and energy conserved, species relaxed to a common temperature, equipartition satisfied\n");
        return 0;
    }
    return 1;
}
