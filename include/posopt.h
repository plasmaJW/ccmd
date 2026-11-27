#ifndef POSOPT_H
#define POSOPT_H
/* md-sim-72: initial position optimization (docs/POSOPT.txt).
 * Jo, Lee, Ji, Phys. Plasmas 32, 053902 (2025), "combined method":
 *   stage 1  velocity scaling every step (each species held at its hold temperature) until the
 *            potential energy stops falling: least-squares slope of U(t) over the last window is
 *            within posopt_z standard errors of zero;
 *   stage 2  velocity reassignment cycles: fresh whitened Maxwellian at the hold temperatures, then
 *            posopt_cycle of free (NVE) motion; repeated until the relative change of the total
 *            temperature over a cycle averages to zero within posopt_z standard errors;
 *   release  a last reassignment at each species' own temperature, the state is written to
 *            dump/posopt_release.in, the species drifts are added, and the run starts at step 0.
 * Hold temperatures: posopt=two_temp -> each species' own (the paper; the positions then carry the
 * two-temperature correlation), posopt=one_temp -> one common T for all (posopt_temperature, or the
 * count-weighted mean of the species temperatures).
 * The optimization steps are not part of the run: they are not counted, not written to timeseries.csv,
 * and a continuation (restart.in) does not repeat them. */
#include "particle.h"
#include "params.h"

typedef struct {
    void *ctx;
    int (*step)(void *ctx);                                   /* one integration step (B rotation included) */
    int (*get)(void *ctx, ParticleSystem *ps);                /* device -> host state (NULL: host already) */
    int (*put)(void *ctx, ParticleSystem *ps);                /* host -> device state (NULL: host already) */
    int (*potential)(void *ctx, ParticleSystem *ps, double *u);   /* FP64 potential energy */
    int (*stop)(void *ctx);                                   /* stop requested (signal / wall_limit) */
} PosoptOps;

/* runs the optimization, leaves the released state (drift included) in ps and on the device;
 * returns 0, or -1 on an error or an interrupted optimization */
int posopt_run(SimParams *p, ParticleSystem *ps, const PosoptOps *ops, const char *data_dir);

#endif
