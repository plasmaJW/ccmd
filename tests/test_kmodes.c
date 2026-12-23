/* md-sim-84: kmodes.csv normalization (docs/KMODES.txt).
 * A synthetic state in a box L x L x 8 L (N = 400000, one species, m = 1, T = 1, no gamma-mode scale):
 *   density   n(z) = n0 (1 + delta cos k z),          delta = 0.1         -> n_c(m=1)    = delta
 *   flow      u_x(z) = A sin(3 k z),                  A = 0.05            -> ux_s(m=3)   = A
 *   T_z(z)    = T (1 + eps cos 2 k z), T_x = T_y = T, eps = 0.2           -> Tpar_c(m=2) = eps T
 * The columns are density-weighted sums with w = v - U_s (the flow is part of w), so also
 *   Tpar_c(1)  = delta (1 + eps/2) T,  Tperp_c(1) = delta T     (density x temperature)
 *   qx_s(3)    = (5/2) A T,            rx_s(3)    = (35/2) A T^2 (flow carried by the moments)
 * and every other listed column at these m is zero (to O(A delta)); all within 5 standard errors.
 * Then the file is read back. usage: tests/test_kmodes <dir>   exit 0 = PASS
 * (md-sim-85: two species of masses 1 and 4, see below) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "kmodes.h"
#include "force_core.h"

static unsigned long long rs = 88172645463325252ULL;
static double ur(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return ((rs >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static double gr(void) { return sqrt(-2.0 * log(ur())) * cos(2.0 * M_PI * ur()); }

/* md-sim-85: a second species of a different mass (checks the mass factors): mass 4, T 0.5, its own waves:
 *   n_c(1) = -0.05, Tpar_c(2) = 0.3 T, uy_s(3) = A2 = 0.02, qy_s(3) = (5/2) A2 T, ry_s(3) = (35/2) A2 T^2 / m,
 *   Tpar_c(1) = delta (1 + eps/2) T, Tperp_c(1) = delta T (mass-weighted columns are temperatures). */
typedef struct { double mass, T, delta, eps, A; int flow_axis; } SpecWave;

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : ".";
    const int Ns = 400000, K = 8, NSP = 2;
    const SpecWave W[2] = { { 1.0, 1.0, 0.1, 0.2, 0.05, 0 }, { 4.0, 0.5, -0.05, 0.3, 0.02, 1 } };
    const int N = Ns * NSP;
    const double L = cbrt((double)N / K), Lz = K * L, k = 2.0 * M_PI / Lz;
    md_box_aspect_host = K;
    SimParams p; memset(&p, 0, sizeof(p));
    p.box_length = L; p.box_aspect = K; p.kmodes = 1; p.kmodes_m = 4; p.kmodes_interval = 1; p.num_species = NSP;
    p.dt = 0.01; p.temperature_report_scale = 1.0;
    ParticleSystem ps; particle_system_alloc(&ps, N);
    for (int i = 0; i < N; i++) {
        const int sp = i / Ns;
        const SpecWave *w = &W[sp];
        const double dmax = 1.0 + fabs(w->delta), sg = sqrt(w->T / w->mass);
        double z;   /* rejection sampling of 1 + delta cos k z */
        do { z = ur() * Lz; } while (ur() * dmax > 1.0 + w->delta * cos(k * z));
        ps.pos[i].x = ur() * L; ps.pos[i].y = ur() * L; ps.pos[i].z = z;
        double v[3] = { sg * gr(), sg * gr(), sqrt(1.0 + w->eps * cos(2.0 * k * z)) * sg * gr() };
        v[w->flow_axis] += w->A * sin(3.0 * k * z);
        ps.vel[i].x = v[0]; ps.vel[i].y = v[1]; ps.vel[i].z = v[2];
        ps.mass[i] = w->mass; ps.charge[i] = 1.0; ps.species_id[i] = sp;
    }
    if (km_open(&p, &ps, dir, 0) != 0 || km_write(&p, &ps, 0) != 0) return 1;
    km_close();
    char path[1200]; snprintf(path, sizeof(path), "%s/kmodes.csv", dir);
    FILE *f = fopen(path, "r"); char line[8192], *names[64]; int nc = 0;
    if (!f || !fgets(line, sizeof(line), f)) return 1;
    for (char *t = strtok(line, ",\n"); t && nc < 64; t = strtok(NULL, ",\n")) names[nc++] = strdup(t);
    double v[16][64]; int rows = 0;
    while (rows < 16 && fgets(line, sizeof(line), f)) { int c = 0; for (char *t = strtok(line, ",\n"); t && c < 64; t = strtok(NULL, ",\n")) v[rows][c++] = atof(t); rows++; }
    fclose(f);
    int fails = 0; const double se = sqrt(2.0 / Ns);
    for (int r = 0; r < rows; r++) {
        const int sp = (int)v[r][2], m = (int)v[r][3];
        const SpecWave *w = &W[sp];
        const char fa = w->flow_axis == 0 ? 'x' : 'y';
        char ucol[8], qcol[8], rcol[8];
        snprintf(ucol, 8, "u%c_s", fa); snprintf(qcol, 8, "q%c_s", fa); snprintf(rcol, 8, "r%c_s", fa);
        const double vT2 = w->T / w->mass;          /* thermal velocity^2 */
        for (int c = 9; c < nc; c++) {
            const char *nm = names[c];
            double expect = 0.0, scale = 1.0;
            if (m == 1 && !strcmp(nm, "n_c")) expect = w->delta;
            if (m == 3 && !strcmp(nm, ucol)) expect = w->A;
            if (m == 2 && !strcmp(nm, "Tpar_c")) expect = w->eps * w->T;
            if (m == 1 && !strcmp(nm, "Tpar_c")) expect = w->delta * (1.0 + 0.5 * w->eps) * w->T;
            if (m == 1 && !strcmp(nm, "Tperp_c")) expect = w->delta * w->T;
            if (m == 3 && !strcmp(nm, qcol)) expect = 2.5 * w->A * w->T;
            if (m == 3 && !strcmp(nm, rcol)) expect = 17.5 * w->A * w->T * w->T / w->mass;
            if (nm[0] == 'u') scale = sqrt(vT2);
            if (!strncmp(nm, "T", 1) || !strncmp(nm, "pi", 2)) scale = 1.5 * w->T;
            if (nm[0] == 'q') scale = 4.0 * w->T * sqrt(vT2);
            if (nm[0] == 'r') scale = 25.0 * w->T * vT2 * sqrt(vT2);
            double tol = 5.0 * se * scale;
            int ok = fabs(v[r][c] - expect) < tol;
            if (!ok || expect != 0.0) printf("%s species %d m=%d %-7s = %+.5f (expected %+.4f, tolerance %.4f)\n", ok ? "PASS" : "FAIL", sp, m, nm, v[r][c], expect, tol);
            fails += !ok;
        }
    }
    printf("%s: %d rows checked (2 species, masses 1 and 4), %d outside 5 standard errors\n", fails ? "FAIL" : "PASS", rows, fails);
    return fails ? 1 : 0;
}
