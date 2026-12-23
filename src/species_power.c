/* md-sim-83: species_power.csv (include/species_power.h, docs/SPECIES_POWER.txt) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "species_power.h"

#define SPW_MAXMASK 12
static FILE *g_f = NULL;
static int g_nmask = 0, g_n = 0;
static int g_mask_a[SPW_MAXMASK], g_mask_b[SPW_MAXMASK];   /* species in the mask (b = -1: single species) */
static double *g_q[SPW_MAXMASK];
static Vec3 *g_F[SPW_MAXMASK];
static int g_pair_ia[4], g_pair_ib[4], g_pair_iab[4];      /* mask index of {a}, {b}, {a,b} per pair */
static int g_nsp = 0, g_sp[MAX_SPECIES], g_spmask[MAX_SPECIES];   /* species in the pairs and their {s} mask */

static int mask_index(int a, int b, const ParticleSystem *ps)
{
    if (b >= 0 && b < a) { int t = a; a = b; b = t; }
    for (int k = 0; k < g_nmask; k++) if (g_mask_a[k] == a && g_mask_b[k] == b) return k;
    if (g_nmask >= SPW_MAXMASK) return -1;
    int k = g_nmask++;
    g_mask_a[k] = a; g_mask_b[k] = b;
    g_q[k] = malloc(sizeof(double) * (size_t)ps->n);
    g_F[k] = malloc(sizeof(Vec3) * (size_t)ps->n);
    if (!g_q[k] || !g_F[k]) return -1;
    for (int i = 0; i < ps->n; i++) {
        const int s = ps->species_id[i];
        g_q[k][i] = (s == a || s == b) ? ps->charge[i] : 0.0;
    }
    return k;
}

int spw_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append)
{
    if (!p->species_power) return 0;
    g_n = ps->n; g_nmask = 0;
    for (int k = 0; k < p->species_power_npair; k++) {
        const int a = p->species_power_pair[k][0], b = p->species_power_pair[k][1];
        g_pair_ia[k] = mask_index(a, -1, ps); g_pair_ib[k] = mask_index(b, -1, ps); g_pair_iab[k] = mask_index(a, b, ps);
        if (g_pair_ia[k] < 0 || g_pair_ib[k] < 0 || g_pair_iab[k] < 0) { fprintf(stderr, "Error: species_power: allocation failed\n"); return -1; }
    }
    char path[1200];
    snprintf(path, sizeof(path), "%s/species_power.csv", data_dir);
    g_f = fopen(path, append ? "a" : "w");
    if (!g_f) { fprintf(stderr, "Error: cannot open %s\n", path); return -1; }
    g_nsp = 0;   /* species in any pair, ascending */
    for (int t = 0; t < p->num_species; t++)
        for (int k = 0; k < p->species_power_npair; k++)
            if (p->species_power_pair[k][0] == t || p->species_power_pair[k][1] == t) { g_sp[g_nsp] = t; g_spmask[g_nsp] = mask_index(t, -1, ps); g_nsp++; break; }
    if (!append) {
        fprintf(g_f, "step,time");
        for (int j = 0; j < g_nsp; j++) fprintf(g_f, ",K_%d", g_sp[j]);
        for (int k = 0; k < p->species_power_npair; k++) {
            const int a = p->species_power_pair[k][0], b = p->species_power_pair[k][1];
            fprintf(g_f, ",P_%d%d,P_%d%d", a, b, b, a);
        }
        for (int j = 0; j < g_nsp; j++) fprintf(g_f, ",P_%d%d", g_sp[j], g_sp[j]);
        fprintf(g_f, "\n");
    }
    printf("species_power: pairs");
    for (int k = 0; k < p->species_power_npair; k++) printf(" %d-%d", p->species_power_pair[k][0], p->species_power_pair[k][1]);
    printf(", every %d steps, %d masked force evaluations per sample (docs/SPECIES_POWER.txt)\n", p->species_power_interval, g_nmask);
    return 0;
}

void spw_close(void)
{
    if (g_f) { fflush(g_f); fclose(g_f); g_f = NULL; }
    for (int k = 0; k < g_nmask; k++) { free(g_q[k]); free(g_F[k]); g_q[k] = NULL; g_F[k] = NULL; }
    g_nmask = 0;
}

int spw_due(const SimParams *p, int step, int skip0)
{
    if (!p->species_power || skip0) return 0;
    return (p->start_step + step) % p->species_power_interval == 0;
}

int spw_nmask(void) { return g_nmask; }
const double *spw_mask_charge(int k) { return g_q[k]; }
Vec3 *spw_mask_force(int k) { return g_F[k]; }

static double dotsum(const ParticleSystem *ps, int s, const Vec3 *F, const Vec3 *G)
{
    double sum = 0.0;
    for (int i = 0; i < ps->n; i++) {
        if (ps->species_id[i] != s) continue;
        const Vec3 v = ps->vel[i];
        double fx = F[i].x, fy = F[i].y, fz = F[i].z;
        if (G) { fx -= G[i].x; fy -= G[i].y; fz -= G[i].z; }
        sum += v.x * fx + v.y * fy + v.z * fz;
    }
    return sum;
}
static double kin(const ParticleSystem *ps, int s)
{
    double k = 0.0;
    for (int i = 0; i < ps->n; i++) {
        if (ps->species_id[i] != s) continue;
        const Vec3 v = ps->vel[i];
        k += 0.5 * ps->mass[i] * (v.x * v.x + v.y * v.y + v.z * v.z);
    }
    return k;
}

int spw_write(const SimParams *p, const ParticleSystem *ps, int gstep)
{
    if (!g_f) return 0;
    const double sc = p->temperature_report_scale > 0.0 ? p->temperature_report_scale : 1.0;
    fprintf(g_f, "%d,%.10f", gstep, gstep * p->dt);
    for (int j = 0; j < g_nsp; j++) fprintf(g_f, ",%.15e", sc * kin(ps, g_sp[j]));
    for (int k = 0; k < p->species_power_npair; k++) {
        const int a = p->species_power_pair[k][0], b = p->species_power_pair[k][1];
        const Vec3 *Fa = g_F[g_pair_ia[k]], *Fb = g_F[g_pair_ib[k]], *Fab = g_F[g_pair_iab[k]];
        fprintf(g_f, ",%.15e,%.15e", sc * dotsum(ps, a, Fab, Fa), sc * dotsum(ps, b, Fab, Fb));
    }
    for (int j = 0; j < g_nsp; j++) fprintf(g_f, ",%.15e", sc * dotsum(ps, g_sp[j], g_F[g_spmask[j]], NULL));
    fprintf(g_f, "\n");
    fflush(g_f);
    return 0;
}
