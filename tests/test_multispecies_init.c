/* Checks that a multi-species random initialization assigns each species
 * its own mass, charge, and species_id, and that each species' sampled
 * velocity distribution has the width that species' temperature implies.
 *
 * The width check is the important one: mass and charge being right only
 * proves the bookkeeping works, whereas the sampled sigma proves the
 * per-species temperature actually reached the Maxwellian sampler.
 *
 * Expected per-component width, in this codebase's stored convention
 * (sigma = sqrt(T/m), KB = 1):
 *     sigma^2 = temperature / mass
 * so the measured per-species temperature (which is mass*<dv^2>, i.e.
 * mass*sigma^2) should come back equal to that species' input temperature,
 * independent of its mass. Uses a large N so sampling noise is small.
 */
#include <stdio.h>
#include <math.h>
#include "params.h"
#include "particle.h"
#include "init.h"
#include "moments.h"

int main(void)
{
    SpeciesParams species[2];
    /* deliberately different in EVERY field, so a bug that copies one
     * species' value into the other cannot pass unnoticed */
    species[0].count = 40000; species[0].mass = 1.0; species[0].charge =  1.0; species[0].temperature = 1.0;
    species[1].count = 20000; species[1].mass = 4.0; species[1].charge = -2.0; species[1].temperature = 0.25;

    ParticleSystem ps;
    if (init_particles_random_maxwellian(&ps, species, 2, 50.0, 4242u) != 0) {
        fprintf(stderr, "Error: initialization failed\n");
        return 1;
    }

    int failed = 0;

    if (ps.n != 60000) {
        printf("FAIL: total particle count = %d, expected 60000\n", ps.n);
        failed = 1;
    }

    /* per-species bookkeeping: counts, mass, charge, species_id */
    int count[2] = {0, 0};
    for (int i = 0; i < ps.n; i++) {
        int s = ps.species_id[i];
        if (s < 0 || s > 1) {
            printf("FAIL: particle %d has species_id %d, expected 0 or 1\n", i, s);
            failed = 1;
            break;
        }
        count[s]++;
        if (fabs(ps.mass[i] - species[s].mass) > 1e-12) {
            printf("FAIL: particle %d (species %d) mass = %.6f, expected %.6f\n",
                   i, s, ps.mass[i], species[s].mass);
            failed = 1;
            break;
        }
        if (fabs(ps.charge[i] - species[s].charge) > 1e-12) {
            printf("FAIL: particle %d (species %d) charge = %.6f, expected %.6f\n",
                   i, s, ps.charge[i], species[s].charge);
            failed = 1;
            break;
        }
    }
    if (!failed && (count[0] != species[0].count || count[1] != species[1].count)) {
        printf("FAIL: species counts = (%d, %d), expected (%d, %d)\n",
               count[0], count[1], species[0].count, species[1].count);
        failed = 1;
    }

    /* per-species sampled temperature must match that species' input */
    for (int s = 0; s < 2; s++) {
        double measured = compute_species_temperature(&ps, s);
        double expected = species[s].temperature;
        double rel_err = fabs(measured - expected) / expected * 100.0;
        printf("  species %d: mass=%.1f charge=%+.1f  T_in=%.4f  T_measured=%.4f  (err %.2f%%)\n",
               s, species[s].mass, species[s].charge, expected, measured, rel_err);
        if (rel_err > 2.0) {
            printf("FAIL: species %d sampled temperature is off by more than 2%%\n", s);
            failed = 1;
        }
    }

    /* the two species must be resolvable separately: a global temperature
     * should NOT equal either one here (they differ by 4x) */
    double global_T = compute_temperature(&ps);
    printf("  global T = %.4f (deliberately between the two species)\n", global_T);

    particle_system_free(&ps);

    if (failed) {
        return 1;
    }
    printf("PASS: multi-species init assigns per-species mass/charge/id and samples each temperature correctly\n");
    return 0;
}
