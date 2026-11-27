#ifndef IO_H
#define IO_H

#include <stdio.h>
#include "types.h"
#include "params.h"
#include "particle.h"

/* Reads simple key=value parameters from filename into *params.
 * Unset keys fall back to defaults (see io_input.c).
 * Returns 0 on success, -1 if the file could not be opened.
 */
int read_params(const char *filename, SimParams *params);

/* Dumps the full particle state in the same format init_particles_from_file
 * reads: a count line, then one line per particle with
 *     x y z  vx vy vz  mass charge species_id
 *
 * The point is cross-code comparison: an initial state written here can be
 * replayed byte-for-byte identically by the CPU path, the GPU path, or an
 * external code, so a difference in the result cannot be blamed on a
 * difference in the starting configuration. Written with %.17g, which
 * round-trips an IEEE double exactly.
 *
 * Returns 0 on success, -1 if the file could not be opened.
 */
int write_particles_file(const char *filename, const ParticleSystem *ps);

/* Writes the CSV header line to an already-open output file.
 * num_species controls how many per-species temperature columns follow
 * the global ones; pass the same value to write_step. */
void write_header(FILE *fp, int num_species);
/* After the per-species temperatures come the per-species flow velocities
 * U<k>_x, U<k>_y, U<k>_z (mass-weighted mean velocity of species k).
 * The last two columns of every row are the total energy (kinetic +
 * shifted potential) and the energy-health factor r = sqrt((E0-U)/K) --
 * see compute_energy_health in energy.h. r should stay at 1 to roundoff;
 * a drift away from 1 means the run is losing energy. */

/* One output row. Global temperature/flux first, then one temperature
 * column per species -- a mixture out of equilibrium has no single
 * meaningful temperature, so the per-species values are what a
 * relaxation run actually needs.
 *
 * temperature and the per-species values are both scaled by
 * temperature_scale (SimParams.temperature_report_scale) so the output
 * reads back in the same convention the user typed in. */
void write_step(FILE *fp, int step, double time, ParticleSystem *ps,
                 double temperature, Vec3 flux,
                 int num_species, double temperature_scale,
                 double energy, double energy_health);

#endif /* IO_H */
