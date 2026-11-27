/* Validates the soft-core Coulomb force against Rutherford scattering.
 *
 * Setup (in the center-of-mass frame, so total momentum is exactly zero):
 *   particle 0 starts at (-D,  b/2, 0) moving with velocity (+v0, 0, 0)
 *   particle 1 starts at (+D, -b/2, 0) moving with velocity (-v0, 0, 0)
 *
 * Their relative position is (-2D, b, 0) and relative velocity is
 * (2*v0, 0, 0), so the impact parameter of the *relative* motion is
 * exactly b (the asymptotic incoming line is y = b), regardless of D,
 * as long as D is large enough that the interaction hasn't started yet.
 *
 * For same-sign charges the force is repulsive and, outside the
 * soft-core radius, is an exact inverse-square Coulomb force
 * (F = coeff/r^2, coeff = gamma*charge_i*charge_j) -- so the standard
 * Rutherford deflection formula applies:
 *
 *   tan(theta/2) = coeff / (mu * v_rel^2 * b)
 *
 * where mu = m1*m2/(m1+m2) is the reduced mass and v_rel = 2*v0 is the
 * relative speed at infinity. rmin2 is kept tiny so the soft core never
 * engages for the b values tested here (see the printed energy drift
 * as a cross-check that nothing pathological happened at closest
 * approach).
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "particle.h"
#include "force.h"
#include "integrate.h"
#include "energy.h"

#define PI 3.14159265358979323846

/* Runs one scattering event and returns the measured deflection angle
 * (radians, always >= 0) between the initial and final relative
 * velocity direction. Also reports the relative energy drift, as a
 * sanity check on the integration itself.
 */
static double run_scattering(double D, double b, double v0, double mass,
                              double charge, double gamma, double rmin2,
                              double box_length, double rmax2, double dt, long max_steps,
                              double *energy_drift_out)
{
    ParticleSystem ps;
    if (particle_system_alloc(&ps, 2) != 0) {
        fprintf(stderr, "Error: allocation failed\n");
        exit(1);
    }

    ps.pos[0].x = -D;  ps.pos[0].y =  b / 2.0; ps.pos[0].z = 0.0;
    ps.pos[1].x =  D;  ps.pos[1].y = -b / 2.0; ps.pos[1].z = 0.0;
    ps.vel[0].x =  v0; ps.vel[0].y = 0.0;      ps.vel[0].z = 0.0;
    ps.vel[1].x = -v0; ps.vel[1].y = 0.0;      ps.vel[1].z = 0.0;
    ps.mass[0]   = ps.mass[1]   = mass;
    ps.charge[0] = ps.charge[1] = charge;

    Vec3 *force     = malloc(2 * sizeof(Vec3));
    Vec3 *force_new = malloc(2 * sizeof(Vec3));
    compute_forces_cpu(&ps, force, box_length, rmin2, rmax2, gamma);

    double energy0 = compute_total_energy_cpu(&ps, box_length, rmin2, rmax2, gamma);
    double r0 = 2.0 * D; /* initial separation, used as the "returned to far away" threshold */

    long step;
    for (step = 0; step < max_steps; step++) {
        verlet_step(&ps, force, force_new, dt, compute_forces_cpu, box_length, rmin2, rmax2, gamma);
        Vec3 *tmp = force; force = force_new; force_new = tmp;

        double dx = ps.pos[0].x - ps.pos[1].x;
        double dy = ps.pos[0].y - ps.pos[1].y;
        double dvx = ps.vel[0].x - ps.vel[1].x;
        double dvy = ps.vel[0].y - ps.vel[1].y;
        double sep = sqrt(dx * dx + dy * dy);
        double radial_dot = dx * dvx + dy * dvy; /* > 0 means separating */

        if (sep > r0 && radial_dot > 0.0) {
            break; /* back to (at least) the starting distance, moving apart */
        }
    }

    double energy1 = compute_total_energy_cpu(&ps, box_length, rmin2, rmax2, gamma);
    if (energy_drift_out) {
        *energy_drift_out = fabs((energy1 - energy0) / energy0);
    }

    double vrelx = ps.vel[0].x - ps.vel[1].x;
    double vrely = ps.vel[0].y - ps.vel[1].y;
    double angle = atan2(vrely, vrelx); /* initial relative velocity direction was angle 0 */

    particle_system_free(&ps);
    free(force);
    free(force_new);

    return fabs(angle);
}

int main(void)
{
    double mass     = 1.0;
    double charge   = 1.0;    /* same sign for both -> repulsive */
    double gamma    = 1.0;
    double rmin2    = 1e-6;   /* tiny: soft core should not engage for these b values */

    /* box_length must be MUCH larger than any separation that occurs --
     * otherwise the minimum-image PBC convention wraps the "far apart"
     * particles back into range and silently corrupts the long-range
     * force. This is effectively "open boundary conditions" for this
     * scattering test. (Hit this bug once while tuning D below: with
     * box_length=4000 and D=3000, the true separation of 6000 exceeded
     * box_length and gave badly wrong -- and larger, not smaller --
     * scattering angles.) */
    double box_length = 1.0e7;

    /* D (initial half-separation) must be large enough that the
     * Coulomb tail has negligible effect both well before the particles
     * meet and well after they separate -- the deflection is only
     * fully "done" as r -> infinity, and 1/r^2 falls off slowly enough
     * that D needs to be well above the largest impact parameter
     * tested (80) for the residual bending past the exit point to be
     * under our tolerance. D=3000 keeps that residual below ~0.1%. */
    double D  = 3000.0;
    double v0 = 0.5;          /* each particle's speed; v_rel = 2*v0 */
    double rmax2 = 1.0e18;    /* no cutoff -- must stay large for pure Coulomb to hold */
    double dt = 2e-3;
    long   max_steps = 20000000;

    double v_rel = 2.0 * v0;
    double mu    = mass * mass / (mass + mass); /* equal masses: mu = m/2 */
    double coeff = gamma * charge * charge;

    double b_values[] = { 5.0, 10.0, 20.0, 40.0, 80.0 };
    int n_b = (int)(sizeof(b_values) / sizeof(b_values[0]));

    printf("Rutherford scattering validation (same-charge repulsion)\n");
    printf("mass=%.2f charge=%.2f gamma=%.2f v_rel=%.2f mu=%.2f coeff=%.2f\n\n",
           mass, charge, gamma, v_rel, mu, coeff);
    printf("%-8s %-16s %-16s %-12s %-10s\n",
           "b", "theta_pred(deg)", "theta_meas(deg)", "rel_err(%)", "|dE/E|");

    const double tolerance_percent = 0.5;
    int all_pass = 1;
    for (int i = 0; i < n_b; i++) {
        double b = b_values[i];
        double theta_pred = 2.0 * atan(coeff / (mu * v_rel * v_rel * b));

        double energy_drift = 0.0;
        double theta_meas = run_scattering(D, b, v0, mass, charge, gamma, rmin2,
                                            box_length, rmax2, dt, max_steps, &energy_drift);

        double rel_err = fabs(theta_meas - theta_pred) / theta_pred * 100.0;
        printf("%-8.1f %-16.4f %-16.4f %-12.3f %-10.2e\n",
               b, theta_pred * 180.0 / PI, theta_meas * 180.0 / PI, rel_err, energy_drift);

        if (rel_err > tolerance_percent) {
            all_pass = 0;
        }
    }

    if (all_pass) {
        printf("\nPASS: measured scattering angles match the Rutherford formula within %.1f%%\n",
               tolerance_percent);
        return 0;
    } else {
        printf("\nFAIL: some scattering angles deviate from the Rutherford formula by more than %.1f%%\n",
               tolerance_percent);
        return 1;
    }
}
