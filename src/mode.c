#include <stdio.h>
#include <math.h>
#include "mode.h"

void resolve_gamma_mode(SimParams *p)
{
    if (p->mode != RUN_MODE_GAMMA) {
        return; /* conventional mode: box_length/gamma/species.temperature used as-is */
    }

    int n_total = 0;
    for (int s = 0; s < p->num_species; s++) {
        n_total += p->species[s].count;
    }

    /* r_0 = 1 (length unit) => box_length = N^(1/3); md-sim-84: L_x = (N/K)^(1/3), L_z = K L_x */
    p->box_length = cbrt((double)n_total / (double)(p->box_aspect > 0 ? p->box_aspect : 1));

    /* coeff = gamma*Z_i*Z_j must equal Gamma*Z_i*Z_j/2 */
    p->gamma = p->coupling_gamma / 2.0;

    /* T_a/T_0 (their v_T=sqrt(2T/m) convention) -> our sigma=sqrt(T/m)
     * convention: halve the temperature ratio (mass ratio unchanged). */
    for (int s = 0; s < p->num_species; s++) {
        p->species[s].temperature /= 2.0;
    }

    /* Undo that halving for the REPORTED temperature only, so the output
     * file reads back in the same convention the user typed in. Physics
     * (sampling, forces, integration) still uses the halved value above. */
    p->temperature_report_scale = 2.0;
}

void resolve_gamma_box(SimParams *p, int n)
{
    if (p->mode != RUN_MODE_GAMMA || n <= 0) {
        return;
    }
    double L = cbrt((double)n / (double)(p->box_aspect > 0 ? p->box_aspect : 1));   /* md-sim-84 */
    if (fabs(L - p->box_length) > 1e-12 * L) {
        printf("Note: gamma mode box_length set from the loaded particle count: N=%d -> L=%.6f "
               "(input species counts implied %.6f)\n", n, L, p->box_length);
    }
    p->box_length = L;
}
