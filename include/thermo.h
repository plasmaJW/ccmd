#ifndef THERMO_H
#define THERMO_H
/* md-sim-76: per-species Andersen, Langevin and Nose-Hoover chain thermostats (docs/THERMOSTAT.txt).
 * Preparation only, like the md-sim-40 rescale thermostat: they act after every step whose GLOBAL
 * number g is <= thermostat_steps, then the run is plain NVE.
 * Each acts on the host state (the GPU loop downloads and uploads around it, as for rescale), so
 * the CPU and GPU backends run the same code. Random numbers are counter-based (random_seed, g,
 * particle index): the same on every platform and MPI rank, and a continuation needs no RNG state.
 * The NHC variables are written to restart.in (thermostat_nhc_state). */
#include <stdio.h>
#include "particle.h"
#include "params.h"

/* reads the settings, prints them, opens <data_dir>/thermostat.csv; 0 or -1 */
int  thermo_init(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append);
/* the thermostat step after the step that ended at GLOBAL step g (only for thermostat_type != rescale) */
void thermo_apply(const SimParams *p, ParticleSystem *ps, long g);
/* restart.in lines (the NHC state while the thermostat is still on) */
void thermo_restart_lines(const SimParams *p, FILE *f, long g);
void thermo_sync(void);
void thermo_close(void);

#endif
