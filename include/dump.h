#ifndef DUMP_H
#define DUMP_H

#include "particle.h"
#include "params.h"

/* State dumps, in two formats.
 *
 * NATIVE: this code's own state file (write_particles_file / init_mode=file).
 *   Every value is written with %.17g, which round-trips a double exactly,
 *   and mass, charge and species are stored per particle. A run restarted
 *   from a native dump continues the SAME trajectory, not merely a
 *   statistically equivalent one -- velocity Verlet's state is fully
 *   (x, v), and the force is recomputed from x on restart.
 *
 * FORTRAN: the pair of CSVs the previous Fortran code's DumpWrite produces,
 *   "t=<F8.4>_pos.csv" and "t=<F8.4>_vel.csv", one line per particle:
 *       <id>,<ES25.10>,<ES25.10>,<ES25.10>
 *   This is for exchanging states with that code (e.g. reusing its
 *   position-optimized configurations, or handing it a state from here).
 *   Read docs/FORTRAN_INTEROP.txt before relying on it: the format carries
 *   no mass, charge or species, the Fortran code is single precision, and
 *   its temperature input/output follow a different convention.
 */

/* Reads a Fortran DumpWrite pos/vel pair.
 *
 * Species come from species[0..num_species-1].count IN ORDER: the first
 * species[0].count particles get species 0, and so on. That matches the
 * Fortran code, which assigns its first Na particles to species a. Mass and
 * charge are taken from the species entries; species temperatures are
 * ignored (the velocities are in the file).
 *
 * Velocities are used as-is. Both codes integrate the same normalized
 * equation of motion (force Gamma*Zi*Zj/(2 r^2), velocity unit
 * v_T = sqrt(2 T0/m0)), so no unit conversion is needed -- see
 * docs/FORTRAN_INTEROP.txt for why the TEMPERATURE convention nevertheless
 * differs.
 *
 * Checks, each an error: the line count of both files equals the sum of the
 * species counts; ids run 1..N in order; every position lies in [0, L]
 * within a small tolerance, where L = box_length. The last check is what
 * catches a mismatched particle count -- Fortran sets its box to N^(1/3), so
 * a file from a different N has coordinates up to a different L.
 *
 * Allocates ps (caller frees with particle_system_free). Returns 0 on
 * success, -1 on any error (message printed).
 */
int read_fortran_dump(ParticleSystem *ps, const char *pos_file, const char *vel_file,
                      const SpeciesParams *species, int num_species, double box_length);

/* Writes ps in Fortran DumpWrite format into dir, named exactly as the
 * Fortran code names them ("t=%8.4f_pos.csv" / "_vel.csv"). Positions are
 * wrapped into [0, L): this code leaves coordinates unwrapped, but the
 * Fortran explicit-image force loop assumes wrapped ones. Returns 0 on
 * success. */
int write_fortran_dump(const char *dir, double t, const ParticleSystem *ps, double box_length);

/* Writes a native, exactly-restartable state file "state_step<step>.in" into
 * dir. Returns 0 on success; on success also copies the path into path_out
 * (if non-NULL, size path_len) so the caller can tell the user how to
 * restart. */
int write_checkpoint(const char *dir, int step, const ParticleSystem *ps,
                     char *path_out, size_t path_len);

/* Creates dir and any missing parents (like mkdir -p). Returns 0 on success
 * or if it already exists. */
int ensure_dir(const char *dir);

#endif /* DUMP_H */
