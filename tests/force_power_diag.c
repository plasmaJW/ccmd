/* Per-species power and force-difference diagnostic along a trajectory.
 *
 *   ./tests/force_power_diag Gamma rmax_box out.bin state1.in state2.in ...
 *
 * For every state (positions + velocities, as written by dump_format=native)
 * the forces are computed with all three methods on the SAME configuration:
 *
 *   ap  : all-pairs minimum image
 *   ew  : Ewald (tol 1e-6, background, tinfoil)
 *   img : explicit images inside a sphere of radius rmax_box * L
 *          (rmax_box <= 0 skips it)
 *
 * stdout, one row per state:
 *   k  P0_ap P1_ap  P0_ew P1_ew  P0_img P1_img
 * where Ps_m = sum_{i in species s} F_i^m . v_i is the rate at which method m
 * would change the kinetic energy of species s in that configuration.
 * The difference P_ap - P_ew (or P_img - P_ew) is the instantaneous energy
 * transfer that the method adds or removes relative to Ewald.
 *
 * out.bin: for every state, the N x 3 arrays F_ew, F_ap - F_ew, F_img - F_ew
 * (doubles, row-major), for force autocorrelation functions.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "particle.h"
#include "force.h"
#include "ewald.h"
#include "init.h"

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "usage: %s Gamma rmax_box out.bin state.in [state.in ...]\n", argv[0]);
        return 1;
    }
    double Gamma = atof(argv[1]), rmax_box = atof(argv[2]);
    FILE *fb = fopen(argv[3], "wb");
    if (!fb) { perror(argv[3]); return 1; }
    double gamma = Gamma / 2.0, rmin2 = 1e-4;
    EwaldCtx e; int have_e = 0;
    Vec3 *fa = NULL, *fe = NULL, *fi = NULL, *tmp = NULL;
    int n0 = -1;
    for (int k = 4; k < argc; k++) {
        ParticleSystem ps;
        if (init_particles_from_file(&ps, argv[k]) != 0) return 1;
        int n = ps.n;
        double L = cbrt((double)n);
        if (n0 < 0) {
            n0 = n;
            fa = malloc(sizeof(Vec3) * n); fe = malloc(sizeof(Vec3) * n);
            fi = malloc(sizeof(Vec3) * n); tmp = malloc(sizeof(Vec3) * n);
            ewald_init(&e, n, L, 1e-6, 0, 0, 0, ps.charge); have_e = 1;
        } else if (n != n0) { fprintf(stderr, "N changed\n"); return 1; }
        compute_forces_cpu(&ps, fa, L, rmin2, 1e18, gamma);
        ewald_compute(&e, &ps, fe, rmin2, gamma, NULL);
        if (rmax_box > 0)
            compute_forces_images_cpu(&ps, fi, L, rmin2, (rmax_box * L) * (rmax_box * L), gamma);
        else
            for (int i = 0; i < n; i++) fi[i] = fe[i];
        double P[3][2] = {{0}};
        for (int i = 0; i < n; i++) {
            int s = ps.species_id[i] ? 1 : 0;
            Vec3 v = ps.vel[i];
            P[0][s] += fa[i].x * v.x + fa[i].y * v.y + fa[i].z * v.z;
            P[1][s] += fe[i].x * v.x + fe[i].y * v.y + fe[i].z * v.z;
            P[2][s] += fi[i].x * v.x + fi[i].y * v.y + fi[i].z * v.z;
        }
        printf("%d %.10e %.10e %.10e %.10e %.10e %.10e\n", k - 4, P[0][0], P[0][1], P[1][0], P[1][1], P[2][0], P[2][1]);
        fwrite(fe, sizeof(Vec3), n, fb);
        for (int i = 0; i < n; i++) { tmp[i].x = fa[i].x - fe[i].x; tmp[i].y = fa[i].y - fe[i].y; tmp[i].z = fa[i].z - fe[i].z; }
        fwrite(tmp, sizeof(Vec3), n, fb);
        for (int i = 0; i < n; i++) { tmp[i].x = fi[i].x - fe[i].x; tmp[i].y = fi[i].y - fe[i].y; tmp[i].z = fi[i].z - fe[i].z; }
        fwrite(tmp, sizeof(Vec3), n, fb);
        particle_system_free(&ps);
    }
    fclose(fb);
    if (have_e) ewald_free(&e);
    free(fa); free(fe); free(fi); free(tmp);
    return 0;
}
