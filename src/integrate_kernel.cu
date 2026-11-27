#include <stdio.h>
#include <cuda_runtime.h>
#include "gpu_ctx.h"
#include "gpu_force.h"
#include "gpu_integrate.h"

/* v += (dt/2) * F / m
 *
 * Elementwise over particles: thread i touches only index i of each
 * array, so this is purely memory-bound and needs no shared memory or
 * synchronization. Per-particle mass is read from the device array --
 * the same reason the host integrator uses ps->mass[i] rather than one
 * global mass, and what makes momentum conservation come out right for
 * a multi-species run.
 */
__global__ void kick_kernel(double * __restrict__ vel_x,
                             double * __restrict__ vel_y,
                             double * __restrict__ vel_z,
                             const double * __restrict__ frc_x,
                             const double * __restrict__ frc_y,
                             const double * __restrict__ frc_z,
                             const double * __restrict__ mass,
                             int n, double half_dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    double h = half_dt / mass[i];
    vel_x[i] += h * frc_x[i];
    vel_y[i] += h * frc_y[i];
    vel_z[i] += h * frc_z[i];
}

/* x += v * dt */
__global__ void drift_kernel(double * __restrict__ pos_x,
                              double * __restrict__ pos_y,
                              double * __restrict__ pos_z,
                              const double * __restrict__ vel_x,
                              const double * __restrict__ vel_y,
                              const double * __restrict__ vel_z,
                              int n, double dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    pos_x[i] += vel_x[i] * dt;
    pos_y[i] += vel_y[i] * dt;
    pos_z[i] += vel_z[i] * dt;
}

/* hb1: v_perp rotated by Omega_i tau about z, Omega_i = Z_i B / m_i (dv/dt = Omega v x e_z) */
__global__ void bfield_rotate_kernel(double * __restrict__ vel_x,
                                     double * __restrict__ vel_y,
                                     const double * __restrict__ charge,
                                     const double * __restrict__ mass,
                                     int n, double B_tau)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    double s, c;
    sincos(charge[i] * B_tau / mass[i], &s, &c);
    double vx = vel_x[i], vy = vel_y[i];
    vel_x[i] =  c * vx + s * vy;
    vel_y[i] = -s * vx + c * vy;
}

static double g_bfield = 0.0;
extern "C" void gpu_set_bfield(double B) { g_bfield = B; }

static int check_launch(const char *what)
{
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s launch failed: %s\n", what, cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

extern "C" int gpu_verlet_step(GpuCtx *ctx, double dt, double box_length,
                                double rmin2, double rmax2, double gamma)
{
    int block = ctx->block_size;
    int grid  = (ctx->n + block - 1) / block;
    double half_dt = 0.5 * dt;

    if (g_bfield != 0.0) {
        bfield_rotate_kernel<<<grid, block>>>(ctx->d_vel_x, ctx->d_vel_y, ctx->d_charge, ctx->d_mass,
                                              ctx->n, g_bfield * half_dt);
        if (check_launch("bfield_rotate_kernel") != 0) {
            return -1;
        }
    }

    /* kick: uses the force left in ctx by the previous step (or by the
     * caller's one-time gpu_compute_forces before the first step) */
    kick_kernel<<<grid, block>>>(ctx->d_vel_x, ctx->d_vel_y, ctx->d_vel_z,
                                  ctx->d_frc_x, ctx->d_frc_y, ctx->d_frc_z,
                                  ctx->d_mass, ctx->n, half_dt);
    if (check_launch("kick_kernel") != 0) {
        return -1;
    }

    /* drift */
    drift_kernel<<<grid, block>>>(ctx->d_pos_x, ctx->d_pos_y, ctx->d_pos_z,
                                   ctx->d_vel_x, ctx->d_vel_y, ctx->d_vel_z,
                                   ctx->n, dt);
    if (check_launch("drift_kernel") != 0) {
        return -1;
    }

    /* forces at the new positions -- the one expensive step */
    if (gpu_compute_forces(ctx, box_length, rmin2, rmax2, gamma) != 0) {
        return -1;
    }

    /* second kick, with the new force */
    kick_kernel<<<grid, block>>>(ctx->d_vel_x, ctx->d_vel_y, ctx->d_vel_z,
                                  ctx->d_frc_x, ctx->d_frc_y, ctx->d_frc_z,
                                  ctx->d_mass, ctx->n, half_dt);
    if (check_launch("kick_kernel (second)") != 0) {
        return -1;
    }
    if (g_bfield != 0.0) {
        bfield_rotate_kernel<<<grid, block>>>(ctx->d_vel_x, ctx->d_vel_y, ctx->d_charge, ctx->d_mass,
                                              ctx->n, g_bfield * half_dt);
        if (check_launch("bfield_rotate_kernel (second)") != 0) {
            return -1;
        }
    }

    /* All four launches go into the default stream, so they serialize in
     * order and no extra synchronization is needed for correctness.
     *
     * Note that gpu_compute_forces does call cudaDeviceSynchronize, so
     * there is one host-device round trip per step. That is deliberate
     * for now -- it is what makes a CUDA error surface on the step that
     * caused it rather than somewhere later -- and it is cheap relative
     * to the force kernel at the particle counts this is built for
     * (tens of microseconds against hundreds of milliseconds at
     * N = 65536). If a future profile shows it mattering at small N,
     * the sync can be lifted out into an explicit call the stepping
     * loop makes only when it reads results back. */
    return 0;
}
