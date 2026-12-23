/* md-sim-84: kmodes.csv (include/kmodes.h, docs/KMODES.txt) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "kmodes.h"
#include "force_core.h"   /* md_box_lz */

#define KM_NQ 14   /* n, u(3), Tpar, Tperp, pixz, piyz, q(3), r(3) */
static FILE *g_f = NULL;
static double *g_acc = NULL;   /* [ns][M][KM_NQ][2] */
static int g_M = 0, g_ns = 0;

int km_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append)
{
    (void)ps;
    if (!p->kmodes) return 0;
    g_M = p->kmodes_m; g_ns = p->num_species;
    g_acc = malloc(sizeof(double) * (size_t)g_ns * g_M * KM_NQ * 2);
    if (!g_acc) { fprintf(stderr, "Error: kmodes: allocation failed\n"); return -1; }
    char path[1200];
    snprintf(path, sizeof(path), "%s/kmodes.csv", data_dir);
    g_f = fopen(path, append ? "a" : "w");
    if (!g_f) { fprintf(stderr, "Error: cannot open %s\n", path); return -1; }
    if (!append) {
        static const char *q[KM_NQ] = { "n", "ux", "uy", "uz", "Tpar", "Tperp", "pixz", "piyz",
                                        "qx", "qy", "qz", "rx", "ry", "rz" };
        fprintf(g_f, "step,time,species,m,k,N_s,Ux,Uy,Uz");
        for (int j = 0; j < KM_NQ; j++) fprintf(g_f, ",%s_c,%s_s", q[j], q[j]);
        fprintf(g_f, "\n");
    }
    const double Lz = md_box_lz(p->box_length);
    printf("kmodes: m = 1..%d (k = 2 pi m / L_z, L_z = %.6g, k_min = %.6g), every %d steps (docs/KMODES.txt)\n",
           g_M, Lz, 2.0 * M_PI / Lz, p->kmodes_interval);
    return 0;
}

void km_close(void)
{
    if (g_f) { fflush(g_f); fclose(g_f); g_f = NULL; }
    free(g_acc); g_acc = NULL;
}

int km_due(const SimParams *p, int step, int skip0)
{
    if (!p->kmodes || skip0) return 0;
    return (p->start_step + step) % p->kmodes_interval == 0;
}

int km_write(const SimParams *p, const ParticleSystem *ps, int gstep)
{
    if (!g_f) return 0;
    const int ns = g_ns, M = g_M, n = ps->n;
    const double Lz = md_box_lz(p->box_length), k1 = 2.0 * M_PI / Lz;
    const double sc = p->temperature_report_scale > 0.0 ? p->temperature_report_scale : 1.0;
    double U[MAX_SPECIES][3];
    int cnt[MAX_SPECIES];
    for (int s = 0; s < ns; s++) { U[s][0] = U[s][1] = U[s][2] = 0.0; cnt[s] = 0; }
    for (int i = 0; i < n; i++) {
        const int s = ps->species_id[i];
        if (s < 0 || s >= ns) continue;
        U[s][0] += ps->vel[i].x; U[s][1] += ps->vel[i].y; U[s][2] += ps->vel[i].z; cnt[s]++;
    }
    for (int s = 0; s < ns; s++) if (cnt[s] > 0) for (int a = 0; a < 3; a++) U[s][a] /= cnt[s];
    memset(g_acc, 0, sizeof(double) * (size_t)ns * M * KM_NQ * 2);
    for (int i = 0; i < n; i++) {
        const int s = ps->species_id[i];
        if (s < 0 || s >= ns) continue;
        const double m = ps->mass[i];
        const double wx = ps->vel[i].x - U[s][0], wy = ps->vel[i].y - U[s][1], wz = ps->vel[i].z - U[s][2];
        const double w2 = wx * wx + wy * wy + wz * wz, e = 0.5 * m * w2, e2 = e * w2;
        const double q[KM_NQ] = { 1.0, wx, wy, wz, m * wz * wz, 0.5 * m * (wx * wx + wy * wy), m * wx * wz, m * wy * wz,
                                  e * wx, e * wy, e * wz, e2 * wx, e2 * wy, e2 * wz };
        /* e^{i m t}, t = k1 z: exact sincos every 32 modes, complex products in between */
        const double t = k1 * ps->pos[i].z;
        const double c1 = cos(t), s1 = sin(t);
        double cm = 1.0, sm = 0.0;
        double *A = g_acc + (size_t)s * M * KM_NQ * 2;
        for (int mm = 1; mm <= M; mm++) {
            if ((mm & 31) == 1) { cm = cos(mm * t); sm = sin(mm * t); }
            else { const double c = cm * c1 - sm * s1; sm = sm * c1 + cm * s1; cm = c; }
            double *a = A + (size_t)(mm - 1) * KM_NQ * 2;
            for (int j = 0; j < KM_NQ; j++) { a[2 * j] += q[j] * cm; a[2 * j + 1] += q[j] * sm; }
        }
    }
    for (int s = 0; s < ns; s++) {
        if (cnt[s] == 0) continue;
        const double f = 2.0 / cnt[s];
        for (int mm = 1; mm <= M; mm++) {
            const double *a = g_acc + ((size_t)s * M + (mm - 1)) * KM_NQ * 2;
            fprintf(g_f, "%d,%.10f,%d,%d,%.12e,%d,%.12e,%.12e,%.12e", gstep, gstep * p->dt, s, mm, mm * k1, cnt[s],
                    U[s][0], U[s][1], U[s][2]);
            for (int j = 0; j < KM_NQ; j++) {
                const double w = (j >= 4) ? f * sc : f;   /* mass-weighted columns: x temperature_report_scale */
                fprintf(g_f, ",%.12e,%.12e", w * a[2 * j], w * a[2 * j + 1]);
            }
            fprintf(g_f, "\n");
        }
    }
    fflush(g_f);
    return 0;
}
