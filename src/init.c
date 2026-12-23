#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "init.h"
#include "dump.h"
#include "constants.h"
#include "params.h"  /* MAX_SPECIES */
#include "force_core.h"   /* md-sim-84: md_box_lz */

#define TWO_PI 6.283185307179586

/* Uniform random double in [0, 1). */
static double rand_uniform(void)
{
    return (double)rand() / ((double)RAND_MAX + 1.0);
}

/* Standard normal sample via Box-Muller transform. */
static double rand_gaussian(void)
{
    double u1 = rand_uniform();
    double u2 = rand_uniform();
    if (u1 < 1e-12) {
        u1 = 1e-12; /* avoid log(0) */
    }
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
}

int init_particles_random_maxwellian(ParticleSystem *ps, const SpeciesParams *species,
                                      int num_species, double box_length,
                                      unsigned int seed)
{
    if (num_species <= 0) {
        fprintf(stderr, "Error: num_species must be >= 1\n");
        return -1;
    }

    int n = 0;
    for (int s = 0; s < num_species; s++) {
        if (species[s].count < 0) {
            fprintf(stderr, "Error: species[%d].count is negative\n", s);
            return -1;
        }
        n += species[s].count;
    }
    if (n == 0) {
        fprintf(stderr, "Error: total particle count is 0 (check species*_count)\n");
        return -1;
    }

    if (particle_system_alloc(ps, n) != 0) {
        fprintf(stderr, "Error: allocation failed for n=%d\n", n);
        return -1;
    }

    srand(seed);

    int idx = 0;
    for (int s = 0; s < num_species; s++) {
        double mass  = species[s].mass;
        double T     = species[s].temperature;
        double sigma = sqrt(KB * T / mass); /* per-component velocity std dev */

        for (int k = 0; k < species[s].count; k++) {
            /* uniform position in [-L/2, L/2), consistent with the
             * minimum-image PBC convention used in force_cpu.c */
            ps->pos[idx].x = (rand_uniform() - 0.5) * box_length;
            ps->pos[idx].y = (rand_uniform() - 0.5) * box_length;
            ps->pos[idx].z = (rand_uniform() - 0.5) * md_box_lz(box_length);   /* md-sim-84: L_z = K L */

            ps->vel[idx].x = sigma * rand_gaussian();
            ps->vel[idx].y = sigma * rand_gaussian();
            ps->vel[idx].z = sigma * rand_gaussian();

            ps->mass[idx]       = mass;
            ps->charge[idx]     = species[s].charge;
            ps->species_id[idx] = s;

            idx++;
        }
    }

    return 0;
}

int init_particles_from_file(ParticleSystem *ps, const char *filename)
{
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        fprintf(stderr, "Error: cannot open particle file '%s'\n", filename);
        return -1;
    }

    int n;
    if (fscanf(fp, "%d", &n) != 1 || n <= 0) {
        fprintf(stderr, "Error: '%s' must start with a positive particle count\n", filename);
        fclose(fp);
        return -1;
    }

    if (particle_system_alloc(ps, n) != 0) {
        fprintf(stderr, "Error: allocation failed for n=%d\n", n);
        fclose(fp);
        return -1;
    }
    /* consume the remainder of the count line so fgets starts on data */
    int ch;
    while ((ch = fgetc(fp)) != '\n' && ch != EOF) { }

    /* Read line-by-line (rather than a bare fscanf) so that the species
     * column can be OPTIONAL: 8 fields means one species (id 0), 9 fields
     * means the 9th is the species id. Files written before species
     * support existed therefore still load unchanged. */
    char line[512];
    int i = 0;
    while (i < n && fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') {
            continue; /* comment or blank line */
        }

        double x, y, z, vx, vy, vz, m, q;
        int sid = 0;
        int fields = sscanf(line, "%lf %lf %lf %lf %lf %lf %lf %lf %d",
                             &x, &y, &z, &vx, &vy, &vz, &m, &q, &sid);
        if (fields != 8 && fields != 9) {
            fprintf(stderr,
                    "Error: malformed line for particle %d in '%s' "
                    "(expected: x y z vx vy vz mass charge [species_id])\n",
                    i + 1, filename);
            particle_system_free(ps);
            fclose(fp);
            return -1;
        }
        if (sid < 0 || sid >= MAX_SPECIES) {
            fprintf(stderr, "Error: species_id %d out of range [0,%d) for particle %d in '%s'\n",
                    sid, MAX_SPECIES, i + 1, filename);
            particle_system_free(ps);
            fclose(fp);
            return -1;
        }

        ps->pos[i].x = x;  ps->pos[i].y = y;  ps->pos[i].z = z;
        ps->vel[i].x = vx; ps->vel[i].y = vy; ps->vel[i].z = vz;
        ps->mass[i]       = m;
        ps->charge[i]     = q;
        ps->species_id[i] = sid;
        i++;
    }

    if (i != n) {
        fprintf(stderr, "Error: '%s' declares %d particles but only %d were read\n",
                filename, n, i);
        particle_system_free(ps);
        fclose(fp);
        return -1;
    }

    fclose(fp);
    return 0;
}

int init_particles(const SimParams *params, ParticleSystem *ps)
{
    switch (params->init_mode) {
        case INIT_RANDOM_MAXWELLIAN:
            return init_particles_random_maxwellian(ps, params->species, params->num_species,
                                                      params->box_length, params->random_seed);
        case INIT_FROM_FILE:
            return init_particles_from_file(ps, params->init_file);
        case INIT_FROM_FORTRAN_DUMP:
            return read_fortran_dump(ps, params->fortran_pos_file, params->fortran_vel_file,
                                     params->species, params->num_species, params->box_length);
        default:
            fprintf(stderr, "Error: unknown init_mode\n");
            return -1;
    }
}

int apply_species_drift(const SimParams *params, ParticleSystem *ps)
{
    int changed = 0;
    for (int s = 0; s < params->num_species && s < MAX_SPECIES; s++) {
        const double *u = params->species[s].drift;
        if (u[0] == 0.0 && u[1] == 0.0 && u[2] == 0.0) {
            continue;
        }
        for (int i = 0; i < ps->n; i++) {
            if (ps->species_id[i] == s) {
                ps->vel[i].x += u[0];
                ps->vel[i].y += u[1];
                ps->vel[i].z += u[2];
            }
        }
        changed++;
    }
    return changed;
}
