#ifndef MODE_H
#define MODE_H

#include "params.h"

/* Resolves RUN_MODE_GAMMA into the same box_length/gamma/species.temperature
 * fields that RUN_MODE_CONVENTIONAL uses directly, so the rest of the
 * codebase (force.c, init.c, moments.c, ...) never needs to know which
 * mode was used -- it always just sees box_length, gamma, and per-species
 * mass/charge/temperature.
 *
 * No-op when p->mode == RUN_MODE_CONVENTIONAL.
 *
 * Derivation (see CutoffCoulombForce.pdf and decisions-and-learnings.md
 * for the full symbolic derivation):
 *
 *   r_0 (inter-particle spacing) is fixed to 1 as the simulation's length
 *   unit, so from L_0 = L_box * N^(-1/3):
 *       box_length = N_total^(1/3)   (md-sim-84: (N_total / box_aspect)^(1/3), L_z = box_aspect L)
 *
 *   The force law F_ij = Gamma*Z_i*Z_j/(2*r_ij^2) must match this
 *   codebase's coeff = gamma*charge_i*charge_j, so:
 *       gamma = coupling_gamma / 2
 *
 *   Species temperature is given as a ratio T_a/T_0 using the "most
 *   probable speed" convention v_T = sqrt(2*T_0/m_0); this codebase's
 *   Maxwellian sampler (init.c) uses the per-component std-dev
 *   convention sigma = sqrt(T/m). The two conventions differ by a
 *   factor of sqrt(2) in velocity (factor of 2 in temperature), so:
 *       species[i].temperature /= 2
 *   makes init.c's existing sigma = sqrt(temperature/mass) produce
 *   exactly the correct sigma in the paper's normalized units.
 *   species[i].mass and species[i].charge need no conversion: they are
 *   already the ratios (m_a/m_0) and charge numbers (Z_a) as given.
 *
 *   Finally sets temperature_report_scale = 2.0, which undoes the halving
 *   for the REPORTED temperature only (see params.h), so that the output
 *   file reads back in the same convention the user typed in. The physics
 *   still runs on the halved value.
 */
void resolve_gamma_mode(SimParams *p);

/* Call after the particles are loaded. In gamma mode the box must be
 * N^(1/3) for the ACTUAL N, so that the inter-particle spacing is 1. For
 * init_mode=random that is what resolve_gamma_mode already used; but for
 * init_mode=file the particle count comes from the file, and species<k>_count
 * in the input may be absent or stale -- left alone, the box would silently be
 * computed from the default count. This resets box_length from n and prints a
 * note if that changed it. No-op in conventional mode. */
void resolve_gamma_box(SimParams *p, int n);

#endif /* MODE_H */
