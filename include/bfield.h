#ifndef BFIELD_H
#define BFIELD_H

/* hb1: uniform magnetic field along z and the gyrotropic moment diagnostic (docs/BFIELD.txt). */

#include <stdio.h>
#include "params.h"
#include "particle.h"

/* bfield_beta > 0: B = beta * omega_p (species 0, n = N / L^3). Prints the resolved
 * field and the derived scales (omega_p, Omega, lambda_D, r_c, Omega dt). Call after
 * the box length is final. Returns 0, or -1 on an inconsistent input. */
int resolve_bfield(SimParams *p, const ParticleSystem *ps);

/* v_perp of every particle rotated by Omega_i * tau about z, Omega_i = Z_i B / m_i,
 * following dv/dt = Omega v x e_z (exact rotation; |v_perp| and v_z unchanged). */
void bfield_rotate_cpu(ParticleSystem *ps, double B, double tau);

/* bmom.csv: step,time,T_par,T_perp,A,M_par,M_perp,Mq,Vx,Vy,Vz,E
 *   w = v - <v> (all particles), c = w / v_T with v_T fixed (bmom_vt or the first measurement),
 *   A = <c_z^2 - c_perp^2/2>, M_par = <c_z^3 - 3/2 c_z>, M_perp = <c_z (c_perp^2 - 1)>, Mq = M_par + M_perp,
 *   T_par = s m <w_z^2>, T_perp = s m <w_perp^2>/2 with s = temperature_report_scale (single mass). */
int  bmom_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append);
void bmom_write(const SimParams *p, const ParticleSystem *ps, int global_step, double energy);
void bmom_sync(void);
void bmom_close(void);
double bmom_vt(void);          /* the fixed v_T in use (0 before it is known) */

/* the measurement itself, also used by tests: out[0..5] = T_par, T_perp, A, M_par, M_perp, Mq
 * (temperatures without the report scale); vmean = <v>. v_T <= 0 measures it from the sample. */
void bmom_compute(const ParticleSystem *ps, double vt, double out[6], double vmean[3]);

#endif /* BFIELD_H */
