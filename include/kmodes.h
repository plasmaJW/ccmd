#ifndef KMODES_H
#define KMODES_H
/* md-sim-84: kmodes.csv -- Fourier modes along z of species density, flow, temperature, stress,
 * heat flux and the next vector moment (docs/KMODES.txt).
 *
 * For species s (N_s particles), k = 2 pi m / L_z, m = 1 .. kmodes_m, w_i = v_i - U_s with U_s the
 * species mean velocity at the sample, and c_i = cos(k z_i) (the _s columns use sin(k z_i)):
 *   n_k      = (2/N_s) sum c_i
 *   u_k      = (2/N_s) sum w_i c_i                          (3 components)
 *   Tpar_k   = (2/N_s) sum m w_z^2 c_i
 *   Tperp_k  = (2/N_s) sum (m/2)(w_x^2 + w_y^2) c_i
 *   pixz_k   = (2/N_s) sum m w_x w_z c_i,   piyz_k likewise
 *   q_k      = (2/N_s) sum (m/2) w^2 w c_i                  (3 components)
 *   r_k      = (2/N_s) sum (m/2) w^2 w^2 w c_i              (3 components)
 * One row per (step, species, m). U_s and N_s are repeated on every row of the sample. Positions and
 * velocities (U_s, u_k) are in code units; every mass-weighted column (Tpar, Tperp, pi, q, r) is
 * multiplied once by temperature_report_scale (reported temperature units in gamma mode). */
#include "params.h"
#include "particle.h"

#ifdef __cplusplus
extern "C" {
#endif

int  km_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append);
void km_close(void);
int  km_due(const SimParams *p, int step, int skip0);
int  km_write(const SimParams *p, const ParticleSystem *ps, int global_step);

#ifdef __cplusplus
}
#endif
#endif
