#include "io.h"
#include "moments.h"

void write_header(FILE *fp, int num_species)
{
    fprintf(fp, "step,time,temperature,flux_x,flux_y,flux_z");
    for (int s = 0; s < num_species; s++) {
        fprintf(fp, ",T_species%d", s);
    }
    for (int s = 0; s < num_species; s++) {
        fprintf(fp, ",U%d_x,U%d_y,U%d_z", s, s, s);
    }
    fprintf(fp, ",energy,energy_health\n");
}

void write_step(FILE *fp, int step, double time, ParticleSystem *ps,
                 double temperature, Vec3 flux,
                 int num_species, double temperature_scale,
                 double energy, double energy_health)
{
    fprintf(fp, "%d,%.6f,%.6e,%.6e,%.6e,%.6e",
            step, time, temperature, flux.x, flux.y, flux.z);
    for (int s = 0; s < num_species; s++) {
        fprintf(fp, ",%.6e", temperature_scale * compute_species_temperature(ps, s));
    }
    /* per-species flow velocity (mass-weighted mean) -- the quantity a flow
     * velocity relaxation run is about; the Fortran code's FlowVel.csv Va/Vb */
    for (int s = 0; s < num_species; s++) {
        Vec3 u = compute_species_mean_velocity(ps, s);
        fprintf(fp, ",%.8e,%.8e,%.8e", u.x, u.y, u.z);
    }
    fprintf(fp, ",%.10e,%.10f\n", energy, energy_health);
}

int write_particles_file(const char *filename, const ParticleSystem *ps)
{
    FILE *fp = fopen(filename, "w");
    if (!fp) {
        fprintf(stderr, "Error: cannot open '%s' for writing\n", filename);
        return -1;
    }
    fprintf(fp, "%d\n", ps->n);
    for (int i = 0; i < ps->n; i++) {
        /* %.17g round-trips a double exactly, so reloading this file
         * reproduces the identical bit pattern -- essential when the
         * whole purpose is to rule out initial-condition differences */
        fprintf(fp, "%.17g %.17g %.17g  %.17g %.17g %.17g  %.17g %.17g  %d\n",
                ps->pos[i].x, ps->pos[i].y, ps->pos[i].z,
                ps->vel[i].x, ps->vel[i].y, ps->vel[i].z,
                ps->mass[i], ps->charge[i], ps->species_id[i]);
    }
    fclose(fp);
    return 0;
}
