#ifndef SPECIES_POWER_H
#define SPECIES_POWER_H
/* md-sim-83: species_power.csv -- power exchanged between species pairs (docs/SPECIES_POWER.txt).
 *
 * For each pair (a, b) the forces are recomputed at the sample step with charge masks
 * {a}, {b} and {a, b} (each mask used once even if pairs share it):
 *     F^(b)_i = F_i[{a,b}] - F_i[{a}]  (i in a),    P_ab = sum_{i in a} v_i . F^(b)_i  (power of b on a)
 *     P_aa    = sum_{i in a} v_i . F_i[{a}]                                       (= -dU_aa/dt)
 * and symmetrically P_ba, P_bb. Columns: step, time, K_s of every species in a pair, P_ab and P_ba of each pair,
 * P_ss of every species in a pair. Totals over the species, in reported units (x temperature_report_scale):
 * energies in kT0, powers in kT0 per code time unit. K_a, K_b at the same (full) step.
 * The masked forces use the force method and precision of the stepping. */
#include "params.h"
#include "particle.h"

#ifdef __cplusplus
extern "C" {
#endif

/* parse the pairs into the mask list and allocate the host buffers; opens <data_dir>/species_power.csv
 * ("a" when append). Returns 0, or -1 on error. No-op (0) when species_power is off. */
int  spw_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append);
void spw_close(void);
/* is this (local) step a sample step? (global step grid; step 0 of an appending segment is skipped) */
int  spw_due(const SimParams *p, int step, int skip0);
int  spw_nmask(void);
const double *spw_mask_charge(int k);   /* masked charge array of mask k */
Vec3 *spw_mask_force(int k);            /* force buffer of mask k, to be filled by the caller */
/* writes one row from the filled force buffers and the state ps (positions/velocities at the step) */
int  spw_write(const SimParams *p, const ParticleSystem *ps, int global_step);

#ifdef __cplusplus
}
#endif
#endif
