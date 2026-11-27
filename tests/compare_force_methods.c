/* Force comparison: Ewald (periodic Coulomb + background) vs all-pairs
 * minimum image, on the same configuration.
 *
 *   ./tests/compare_force_methods random N seed Gamma
 *   ./tests/compare_force_methods file state.in Gamma
 *
 * Prints RMS and max force differences relative to the RMS force, the
 * difference of the total force (momentum), and the potential energies.
 * The two methods solve different problems (minimum image is the Coulomb
 * interaction truncated to each particle's own cube, without background),
 * so the difference is not an error of either; it is the long-range part.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "particle.h"
#include "force.h"
#include "energy.h"
#include "ewald.h"
#include "init.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s random N seed Gamma | file state.in Gamma\n", argv[0]);
        return 1;
    }
    ParticleSystem ps;
    double Gamma;
    if (strcmp(argv[1], "random") == 0) {
        int n = atoi(argv[2]); unsigned seed = (unsigned)atoi(argv[3]); Gamma = atof(argv[4]);
        particle_system_alloc(&ps, n);
        srand(seed);
        double L = cbrt((double)n);
        for (int i = 0; i < n; i++) {
            ps.pos[i].x = L * (rand() / (RAND_MAX + 1.0) - 0.5);
            ps.pos[i].y = L * (rand() / (RAND_MAX + 1.0) - 0.5);
            ps.pos[i].z = L * (rand() / (RAND_MAX + 1.0) - 0.5);
            ps.vel[i].x = ps.vel[i].y = ps.vel[i].z = 0;
            ps.mass[i] = 1; ps.charge[i] = 1; ps.species_id[i] = 0;
        }
    } else {
        if (init_particles_from_file(&ps, argv[2]) != 0) return 1;
        Gamma = atof(argv[3]);
    }
    int n = ps.n;
    double L = cbrt((double)n), gamma = Gamma / 2.0, rmin2 = 1e-4;
    Vec3 *fa = malloc(sizeof(Vec3) * n), *fe = malloc(sizeof(Vec3) * n);

    double t0 = now();
    compute_forces_cpu(&ps, fa, L, rmin2, 1e18, gamma);
    double ta = now() - t0;
    double ua = compute_potential_energy_cpu(&ps, L, rmin2, 1e18, gamma);

    EwaldCtx e;
    ewald_init(&e, n, L, 1e-6, 0, 0, 0, ps.charge);
    double ue;
    t0 = now();
    ewald_compute(&e, &ps, fe, rmin2, gamma, NULL);
    double te = now() - t0;
    ewald_compute(&e, &ps, fe, rmin2, gamma, &ue);

    Vec3 *fi = malloc(sizeof(Vec3) * n);
    double rmax_box = getenv("RMAX_BOX") ? atof(getenv("RMAX_BOX")) : 1.5;
    t0 = now();
    compute_forces_images_cpu(&ps, fi, L, rmin2, (rmax_box * L) * (rmax_box * L), gamma);
    double ti = now() - t0;
    double rmsi = 0, rmsie = 0;
    for (int i = 0; i < n; i++) {
        double dx = fi[i].x - fa[i].x, dy = fi[i].y - fa[i].y, dz = fi[i].z - fa[i].z;
        rmsi += dx * dx + dy * dy + dz * dz;
        dx = fi[i].x - fe[i].x; dy = fi[i].y - fe[i].y; dz = fi[i].z - fe[i].z;
        rmsie += dx * dx + dy * dy + dz * dz;
    }
    double rms = 0, rmsd = 0, maxd = 0, sa[3] = {0}, se[3] = {0};
    double rmsd_typ = 0; int ntyp = 0;
    for (int i = 0; i < n; i++) {
        double dx = fe[i].x - fa[i].x, dy = fe[i].y - fa[i].y, dz = fe[i].z - fa[i].z;
        double d2 = dx * dx + dy * dy + dz * dz, f2 = fa[i].x * fa[i].x + fa[i].y * fa[i].y + fa[i].z * fa[i].z;
        rms += f2; rmsd += d2; maxd = fmax(maxd, sqrt(d2));
        sa[0] += fa[i].x; sa[1] += fa[i].y; sa[2] += fa[i].z;
        se[0] += fe[i].x; se[1] += fe[i].y; se[2] += fe[i].z;
        (void)rmsd_typ; (void)ntyp;
    }
    rms = sqrt(rms / n); rmsd = sqrt(rmsd / n);
    printf("N=%6d L=%7.3f Gamma=%g | RMS|F|=%.4e  RMS|dF|=%.4e (rel %.3e)  max|dF|=%.4e | "
           "|sumF| allpairs %.1e ewald %.1e | U/N allpairs %.6f ewald %.6f | time allpairs %.3fs ewald %.3fs (alpha %.3f rc %.2f nk %d)\n",
           n, L, Gamma, rms, rmsd, rmsd / rms, maxd,
           sqrt(sa[0] * sa[0] + sa[1] * sa[1] + sa[2] * sa[2]), sqrt(se[0] * se[0] + se[1] * se[1] + se[2] * se[2]),
           ua / n, ue / n, ta, te, e.alpha, e.rc, e.nk);
    printf("        images(rmax=%.2gL): RMS|F_img - F_allpairs| = %.4e   RMS|F_img - F_ewald| = %.4e   (time %.3fs)\n",
           rmax_box, sqrt(rmsi / n), sqrt(rmsie / n), ti);
    /* write per-particle forces for plotting */
    if (getenv("DUMP_FORCES")) {
        FILE *fp = fopen(getenv("DUMP_FORCES"), "w");
        for (int i = 0; i < n; i++)
            fprintf(fp, "%.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e\n", ps.pos[i].x, ps.pos[i].y, ps.pos[i].z,
                    fa[i].x, fa[i].y, fa[i].z, fe[i].x, fe[i].y, fe[i].z, fi[i].x, fi[i].y, fi[i].z);
        fclose(fp);
    }
    ewald_free(&e); free(fa); free(fe); free(fi); particle_system_free(&ps);
    return 0;
}
