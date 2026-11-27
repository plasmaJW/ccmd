#ifndef GPU_INTEGRATE_H
#define GPU_INTEGRATE_H

#include "gpu_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Advances the device-resident state by one timestep, velocity Verlet in
 * kick-drift-kick form:
 *
 *     v += (dt/2)*F/m        (kick, using the force already in ctx)
 *     x += v*dt              (drift)
 *     F  = force(x)          (one force evaluation per step)
 *     v += (dt/2)*F/m        (kick, using the new force)
 *
 * Why KDK rather than the position-Verlet form in integrate.c: KDK needs
 * only ONE force buffer, where the host version needs two (force and
 * force_new) plus a pointer swap every step. On the device that is a
 * saved allocation of 3N doubles and one less thing to get wrong. The
 * two forms are the same integrator -- verified on CPU over 2000 steps
 * with N=1000, two species: positions agree to ~1e-10 in a box of side
 * 10, and the energy drift matches to four significant figures
 * (4.712e-08 both ways). The residual difference is roundoff amplified
 * by the chaotic dynamics, not a difference in the scheme.
 *
 * IMPORTANT: this leaves ctx->d_frc_* holding the force at the NEW
 * positions, which is exactly what the next call's opening kick needs.
 * So the caller must compute forces ONCE before the first step (via
 * gpu_compute_forces) and then never again -- calling it between steps
 * would be harmless but wasteful, and forgetting the initial call makes
 * the first kick use garbage.
 *
 * Positions are not wrapped back into the box, matching the host
 * behaviour: the minimum-image convention inside the force kernel makes
 * wrapping unnecessary, and leaving coordinates unwrapped keeps
 * displacement-based diagnostics (e.g. diffusion) meaningful.
 *
 * Returns 0 on success.
 */
/* hb1: uniform magnetic field along z (code units, Omega_i = Z_i B / m_i). When B != 0,
 * gpu_verlet_step rotates every velocity about z by Omega_i dt/2 before the first kick and after
 * the second kick, the same R(dt/2) KDK(dt) R(dt/2) as the CPU backend. */
void gpu_set_bfield(double B);

int gpu_verlet_step(GpuCtx *ctx, double dt, double box_length,
                     double rmin2, double rmax2, double gamma);

#ifdef __cplusplus
}
#endif

#endif /* GPU_INTEGRATE_H */
