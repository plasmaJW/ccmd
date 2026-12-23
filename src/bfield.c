/* Uniform magnetic field along z + gyrotropic moments (docs/BFIELD.txt).
 * Added in md-sim-48-hb1/hb2 for strongly magnetized collision studies; in the main code since md-sim-50. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include "bfield.h"
#include "rundir.h"
#include "force_core.h"   /* md-sim-84: md_box_volume */

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int resolve_bfield(SimParams *p, const ParticleSystem *ps)
{
    if (p->bfield_beta > 0.0 && p->bfield != 0.0) {
        fprintf(stderr, "Error: give either bfield or bfield_beta, not both\n");
        return -1;
    }
    double L = p->box_length, n = ps->n / md_box_volume(L);   /* md-sim-84: L x L x K L */
    double z0 = p->species[0].charge, m0 = p->species[0].mass;
    if (ps->n > 0) { z0 = ps->charge[0]; m0 = ps->mass[0]; }
    double wp = sqrt(4.0 * M_PI * n * p->gamma * z0 * z0 / m0);
    if (p->bfield_beta > 0.0) p->bfield = p->bfield_beta * wp * m0 / z0;
    if (p->bfield == 0.0 && !p->bmom) return 0;

    double Om = z0 * p->bfield / m0;
    /* thermal scales of species 0 at the present temperature (code units) */
    double s2 = 0.0;
    int cnt = 0;
    for (int i = 0; i < ps->n; i++) {
        if (ps->species_id[i] != ps->species_id[0]) continue;
        s2 += ps->vel[i].x * ps->vel[i].x + ps->vel[i].y * ps->vel[i].y + ps->vel[i].z * ps->vel[i].z;
        cnt++;
    }
    double sig2 = cnt ? s2 / (3.0 * cnt) : 0.0;          /* T/m per component */
    double lD = (wp > 0.0) ? sqrt(sig2) / wp : 0.0;      /* Debye length = sqrt(T/m)/omega_p */
    printf("Magnetic field (hb1): B = %.10g along z (code units)\n", p->bfield);
    printf("  species 0: Omega = %.6g, omega_p = %.6g, beta = Omega/omega_p = %.6g, Omega dt = %.4g\n",
           Om, wp, wp > 0 ? Om / wp : 0.0, Om * p->dt);
    if (Om != 0.0)
        printf("  lambda_D = %.4g, r_c = sqrt(T/m)/Omega = %.4g, L/lambda_D = %.3g\n",
               lD, sqrt(sig2) / fabs(Om), lD > 0 ? L / lD : 0.0);
    if (fabs(Om * p->dt) > 0.1)
        printf("Warning: |Omega dt| = %.3g > 0.1 -- the gyration is resolved by fewer than 60 steps\n",
               fabs(Om * p->dt));
    for (int s = 1; s < p->num_species && p->bfield != 0.0; s++)
        printf("  species %d: Omega = %.6g\n", s, p->species[s].charge * p->bfield / p->species[s].mass);
    return 0;
}

void bfield_rotate_cpu(ParticleSystem *ps, double B, double tau)
{
    if (B == 0.0) return;
    for (int i = 0; i < ps->n; i++) {
        double ph = ps->charge[i] * B / ps->mass[i] * tau;
        double c = cos(ph), s = sin(ph);
        double vx = ps->vel[i].x, vy = ps->vel[i].y;
        ps->vel[i].x =  c * vx + s * vy;   /* dv/dt = Omega (v_y, -v_x, 0) */
        ps->vel[i].y = -s * vx + c * vy;
    }
}

/* ---- bmom.csv -------------------------------------------------------------- */
static FILE  *g_bm = NULL;
static double g_vt = 0.0;

double bmom_vt(void) { return g_vt; }

void bmom_compute(const ParticleSystem *ps, double vt, double out[6], double vmean[3])
{
    int n = ps->n;
    double vx = 0, vy = 0, vz = 0;
    for (int i = 0; i < n; i++) { vx += ps->vel[i].x; vy += ps->vel[i].y; vz += ps->vel[i].z; }
    vx /= n; vy /= n; vz /= n;
    double m = ps->mass[0];
    double szz = 0, spp = 0, s3 = 0, s1 = 0, sp1 = 0;
    for (int i = 0; i < n; i++) {
        double wx = ps->vel[i].x - vx, wy = ps->vel[i].y - vy, wz = ps->vel[i].z - vz;
        double wp2 = wx * wx + wy * wy;
        szz += wz * wz;
        spp += wp2;
        s3  += wz * wz * wz;
        s1  += wz;
        sp1 += wz * wp2;
    }
    szz /= n; spp /= n; s3 /= n; s1 /= n; sp1 /= n;
    if (vt <= 0.0) vt = sqrt(2.0 * (szz + spp) / 3.0);
    double v2 = vt * vt, v3 = v2 * vt;
    out[0] = m * szz;                         /* T_par  (m <w_z^2>) */
    out[1] = 0.5 * m * spp;                   /* T_perp (m <w_perp^2>/2) */
    out[2] = (szz - 0.5 * spp) / v2;          /* A */
    out[3] = s3 / v3 - 1.5 * s1 / vt;         /* M_par  (s1 = 0 up to roundoff: w about the mean) */
    out[4] = sp1 / v3 - s1 / vt;              /* M_perp */
    out[5] = out[3] + out[4];                 /* Mq */
    vmean[0] = vx; vmean[1] = vy; vmean[2] = vz;
}

int bmom_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append)
{
    if (!p->bmom) return 0;
    for (int i = 1; i < ps->n; i++) {
        if (ps->mass[i] != ps->mass[0]) {
            fprintf(stderr, "Error: bmom=on is defined for equal-mass particles (one-component plasma)\n");
            return -1;
        }
    }
    g_vt = p->bmom_vt;
    char path[1200];
    snprintf(path, sizeof(path), "%s/bmom.csv", data_dir);
    g_bm = fopen(path, append ? "a" : "w");
    if (!g_bm) { fprintf(stderr, "Error: cannot open %s\n", path); return -1; }
    if (!append) fprintf(g_bm, "step,time,T_par,T_perp,A,M_par,M_perp,Mq,Vx,Vy,Vz,E\n");
    if (g_vt > 0.0) { printf("bmom=on: %s, v_T fixed at %.10g (bmom_vt)\n", path, g_vt);
                      run_info_note("bmom_vt_used     %.17g\n", g_vt); }
    else            printf("bmom=on: %s, v_T fixed at its value at the first output step\n", path);
    return 0;
}

void bmom_write(const SimParams *p, const ParticleSystem *ps, int global_step, double energy)
{
    if (!g_bm) return;
    double o[6], V[3];
    if (g_vt <= 0.0) {
        bmom_compute(ps, -1.0, o, V);
        double t = (o[0] + 2.0 * o[1]) / 3.0;     /* m <w^2>/3 */
        g_vt = sqrt(2.0 * t / ps->mass[0]);
        printf("bmom: v_T fixed at %.10g (step %d)\n", g_vt, global_step);
        run_info_note("bmom_vt_used     %.17g\n", g_vt);   /* md-sim-50: tools/runs/extend_runs.py */
    }
    bmom_compute(ps, g_vt, o, V);
    double s = p->temperature_report_scale;
    fprintf(g_bm, "%d,%.10g,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.6e,%.6e,%.6e,%.12e\n",
            global_step, global_step * p->dt, s * o[0], s * o[1], o[2], o[3], o[4], o[5],
            V[0], V[1], V[2], energy);
    fflush(g_bm);
}

void bmom_sync(void)
{
    if (g_bm) { fflush(g_bm); fsync(fileno(g_bm)); }
}

void bmom_close(void)
{
    if (g_bm) fclose(g_bm);
    g_bm = NULL;
}
