/* Sets up two oppositely-charged particles in a circular "binary star"
 * configuration and observes the time evolution -- does the orbit stay
 * circular, does its period match the analytic prediction, is energy
 * conserved over many revolutions?
 *
 * Setup: opposite charges (q1 > 0, q2 < 0) make the Coulomb force
 * attractive (coeff = gamma*q1*q2 < 0), so the two-body problem is
 * exactly analogous to a gravitational binary / Kepler problem, with
 * coeff playing the role of -G*M1*M2 (attractive) and mu the reduced
 * mass. Both particles orbit their common center of mass, which is
 * placed at the origin and stays at rest (total momentum zero).
 *
 * For a circular orbit at separation r0:
 *   mu * v_rel^2 / r0 = |coeff| / r0^2   (centripetal = Coulomb force)
 *   => v_rel = sqrt(|coeff| / (mu * r0))
 *   => period T = 2*pi*r0 / v_rel = 2*pi*sqrt(mu*r0^3/|coeff|)
 *      (the Coulomb analog of Kepler's third law)
 *
 * Each particle's position/velocity is scaled from the relative
 * quantities by mass fraction so the center of mass stays fixed:
 *   pos[0] =  (m2/(m1+m2)) * r_vec,   pos[1] = -(m1/(m1+m2)) * r_vec
 *   vel[0] =  (m2/(m1+m2)) * v_vec,   vel[1] = -(m1/(m1+m2)) * v_vec
 * with r_vec along x and v_vec (perpendicular, along y) giving the
 * circular-orbit speed above.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "particle.h"
#include "force.h"
#include "integrate.h"
#include "energy.h"

#define PI 3.14159265358979323846

static double separation(const ParticleSystem *ps)
{
    double dx = ps->pos[0].x - ps->pos[1].x;
    double dy = ps->pos[0].y - ps->pos[1].y;
    double dz = ps->pos[0].z - ps->pos[1].z;
    return sqrt(dx * dx + dy * dy + dz * dz);
}

static double relative_angle(const ParticleSystem *ps)
{
    double dx = ps->pos[0].x - ps->pos[1].x;
    double dy = ps->pos[0].y - ps->pos[1].y;
    return atan2(dy, dx);
}

int main(void)
{
    double m1 = 2.0, m2 = 1.0;    /* unequal masses, like a real binary */
    double q1 = 1.0, q2 = -1.0;   /* opposite charges -> attractive */
    double gamma = 1.0;
    double rmin2 = 1e-6;
    double box_length = 1.0e6;    /* effectively open; orbit radius stays ~r0 */
    double rmax2 = 1.0e18;        /* no cutoff -- orbit must feel the full 1/r^2 force */
    double r0 = 10.0;             /* target circular-orbit separation */

    double mu    = m1 * m2 / (m1 + m2);
    double coeff = gamma * q1 * q2;              /* negative: attractive */
    double v_rel = sqrt(fabs(coeff) / (mu * r0));
    double period = 2.0 * PI * r0 / v_rel;

    int n_periods = 5;
    double dt = period / 4000.0;                  /* ~4000 steps/period */
    long   n_steps = (long)(n_periods * period / dt);
    int    output_interval = (int)(n_steps / (n_periods * 200)); /* ~200 samples/period */
    if (output_interval < 1) {
        output_interval = 1;
    }

    ParticleSystem ps;
    if (particle_system_alloc(&ps, 2) != 0) {
        fprintf(stderr, "Error: allocation failed\n");
        return 1;
    }

    double frac1 =  m2 / (m1 + m2);
    double frac2 = -m1 / (m1 + m2);

    ps.pos[0].x = frac1 * r0; ps.pos[0].y = 0.0;         ps.pos[0].z = 0.0;
    ps.pos[1].x = frac2 * r0; ps.pos[1].y = 0.0;         ps.pos[1].z = 0.0;
    ps.vel[0].x = 0.0;        ps.vel[0].y = frac1 * v_rel; ps.vel[0].z = 0.0;
    ps.vel[1].x = 0.0;        ps.vel[1].y = frac2 * v_rel; ps.vel[1].z = 0.0;
    ps.mass[0]   = m1; ps.mass[1]   = m2;
    ps.charge[0] = q1; ps.charge[1] = q2;

    Vec3 *force     = malloc(2 * sizeof(Vec3));
    Vec3 *force_new = malloc(2 * sizeof(Vec3));
    compute_forces_cpu(&ps, force, box_length, rmin2, rmax2, gamma);

    double energy0 = compute_total_energy_cpu(&ps, box_length, rmin2, rmax2, gamma);
    double angle0  = relative_angle(&ps);
    double r_min = separation(&ps), r_max = separation(&ps);

    FILE *out = fopen("output/binary_orbit_trajectory.csv", "w");
    if (!out) {
        fprintf(stderr, "Error: cannot open output/binary_orbit_trajectory.csv\n");
        particle_system_free(&ps);
        free(force);
        free(force_new);
        return 1;
    }
    fprintf(out, "step,time,x1,y1,x2,y2,separation,energy\n");

    double prev_angle = angle0;
    double unwrapped_angle = angle0;
    int    period_detected = 0;
    double measured_period = 0.0;

    for (long step = 0; step <= n_steps; step++) {
        if (step % output_interval == 0) {
            double sep = separation(&ps);
            double E = compute_total_energy_cpu(&ps, box_length, rmin2, rmax2, gamma);
            fprintf(out, "%ld,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6e\n",
                    step, step * dt, ps.pos[0].x, ps.pos[0].y, ps.pos[1].x, ps.pos[1].y, sep, E);
            if (sep < r_min) r_min = sep;
            if (sep > r_max) r_max = sep;
        }

        verlet_step(&ps, force, force_new, dt, compute_forces_cpu, box_length, rmin2, rmax2, gamma);
        Vec3 *tmp = force; force = force_new; force_new = tmp;

        double angle = relative_angle(&ps);
        double dtheta = angle - prev_angle;
        if (dtheta >  PI) dtheta -= 2.0 * PI;
        if (dtheta < -PI) dtheta += 2.0 * PI;
        unwrapped_angle += dtheta;
        prev_angle = angle;

        if (!period_detected && fabs(unwrapped_angle - angle0) >= 2.0 * PI) {
            measured_period = (double)(step + 1) * dt;
            period_detected = 1;
        }
    }

    fclose(out);

    double energy1 = compute_total_energy_cpu(&ps, box_length, rmin2, rmax2, gamma);
    double energy_drift = fabs((energy1 - energy0) / energy0);
    double radius_variation_percent = (r_max - r_min) / r0 * 100.0;

    printf("Binary orbit validation (opposite-charge attraction)\n");
    printf("m1=%.2f m2=%.2f q1=%.2f q2=%.2f gamma=%.2f r0=%.2f\n",
           m1, m2, q1, q2, gamma, r0);
    printf("mu=%.4f coeff=%.4f v_rel=%.4f\n\n", mu, coeff, v_rel);

    printf("Predicted period:       %.6f\n", period);
    if (period_detected) {
        double period_err = fabs(measured_period - period) / period * 100.0;
        printf("Measured period:        %.6f (rel err %.4f%%)\n", measured_period, period_err);
    } else {
        printf("Measured period:        not completed within %d periods -- something is off\n", n_periods);
    }
    printf("Orbit radius variation: %.4f%% (min=%.6f, max=%.6f, target=%.4f)\n",
           radius_variation_percent, r_min, r_max, r0);
    printf("Energy drift |dE/E|:    %.3e over %d periods\n", energy_drift, n_periods);
    printf("Trajectory written to output/binary_orbit_trajectory.csv (%ld steps, %d samples/period)\n",
           n_steps, n_periods > 0 ? (int)(n_steps / output_interval) / n_periods : 0);

    particle_system_free(&ps);
    free(force);
    free(force_new);

    int pass = period_detected
               && fabs(measured_period - period) / period < 0.01
               && radius_variation_percent < 1.0
               && energy_drift < 1e-6;

    if (pass) {
        printf("\nPASS: orbit stays circular, period matches prediction, energy conserved\n");
        return 0;
    } else {
        printf("\nFAIL: orbit deviates from the predicted circular Kepler-like orbit\n");
        return 1;
    }
}
