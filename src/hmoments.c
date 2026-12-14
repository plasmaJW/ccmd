#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "hmoments.h"
#include "hermite.h"

#define HM_MAXFILES 64
#define HM_MAXGROUPS (MAX_SPECIES + 1)

typedef struct {
    int   l, k;
    FILE *fp;
} HmFile;

static HmFile g_files[HM_MAXFILES];
static int    g_nfiles = 0;
static FILE  *g_ref = NULL;
static int    g_groups[HM_MAXGROUPS];   /* species id, or -1 for "all" */
static int    g_ngroups = 0;
static int    g_kmax[HM_LMAX + 1];      /* highest k requested per l */

static void group_name(int g, char *buf, size_t len)
{
    if (g < 0) snprintf(buf, len, "all");
    else       snprintf(buf, len, "s%d", g);
}

/* Group statistics: count, flow V, and <w^2> in the requested frame. */
static int group_stats(const ParticleSystem *ps, int species, int frame,
                       double V[3], double *vT)
{
    int n = 0;
    double sv[3] = {0, 0, 0};
    for (int i = 0; i < ps->n; i++) {
        if (species >= 0 && ps->species_id[i] != species) continue;
        sv[0] += ps->vel[i].x; sv[1] += ps->vel[i].y; sv[2] += ps->vel[i].z;
        n++;
    }
    if (n == 0) {
        V[0] = V[1] = V[2] = 0.0;
        *vT = 0.0;
        return 0;
    }
    for (int a = 0; a < 3; a++) V[a] = sv[a] / n;
    double w2 = 0.0;
    double off[3] = {0, 0, 0};
    if (frame == 0) { off[0] = V[0]; off[1] = V[1]; off[2] = V[2]; }
    for (int i = 0; i < ps->n; i++) {
        if (species >= 0 && ps->species_id[i] != species) continue;
        double wx = ps->vel[i].x - off[0], wy = ps->vel[i].y - off[1], wz = ps->vel[i].z - off[2];
        w2 += wx * wx + wy * wy + wz * wz;
    }
    *vT = sqrt(2.0 * (w2 / n) / 3.0);
    return n;
}

/* Accumulates every requested (l,k) for one group in a single pass.
 * acc[l][k][c] receives the group average. */
static int group_moments(const ParticleSystem *ps, int species, int frame,
                         const int kmax[HM_LMAX + 1],
                         double acc[HM_LMAX + 1][HM_KMAX + 1][HM_MAXC],
                         double *vT_out, double V_out[3])
{
    double V[3], vT;
    int n = group_stats(ps, species, frame, V, &vT);
    memset(acc, 0, sizeof(double) * (HM_LMAX + 1) * (HM_KMAX + 1) * HM_MAXC);
    if (vT_out) *vT_out = vT;
    if (V_out) { V_out[0] = V[0]; V_out[1] = V[1]; V_out[2] = V[2]; }
    if (n == 0 || vT <= 0.0) return n;

    double off[3] = {0, 0, 0};
    if (frame == 0) { off[0] = V[0]; off[1] = V[1]; off[2] = V[2]; }
    double inv = 1.0 / vT;
    double L[HM_KMAX + 1], P[HM_MAXC];

    for (int i = 0; i < ps->n; i++) {
        if (species >= 0 && ps->species_id[i] != species) continue;
        double s[3] = {(ps->vel[i].x - off[0]) * inv, (ps->vel[i].y - off[1]) * inv,
                       (ps->vel[i].z - off[2]) * inv};
        double s2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
        for (int l = 0; l <= HM_LMAX; l++) {
            if (kmax[l] < 0) continue;
            hm_sonine_all(l, kmax[l], s2, L);
            hm_tensor(l, s, s2, P);
            for (int k = 0; k <= kmax[l]; k++) {
                for (int c = 0; c < hm_ncomp(l); c++) {
                    acc[l][k][c] += P[c] * L[k];
                }
            }
        }
    }
    for (int l = 0; l <= HM_LMAX; l++)
        for (int k = 0; k <= HM_KMAX; k++)
            for (int c = 0; c < HM_MAXC; c++)
                acc[l][k][c] /= n;
    return n;
}

int hm_compute(const ParticleSystem *ps, int species, int frame, int l, int k,
               double *out, double *vT_out, double V_out[3])
{
    int kmax[HM_LMAX + 1] = {-1, -1, -1, -1};
    if (l < 0 || l > HM_LMAX || k < 0 || k > HM_KMAX) return -1;
    kmax[l] = k;
    static double acc[HM_LMAX + 1][HM_KMAX + 1][HM_MAXC];
    int n = group_moments(ps, species, frame, kmax, acc, vT_out, V_out);
    for (int c = 0; c < hm_ncomp(l); c++) out[c] = acc[l][k][c];
    return n;
}

/* md-sim-80: every (l,k) up to kmax[l] for one group in one pass (used by entropy.c) */
int hm_group_moments(const ParticleSystem *ps, int species, int frame, const int kmax[HM_LMAX + 1],
                     double acc[HM_LMAX + 1][HM_KMAX + 1][HM_MAXC], double *vT_out, double V_out[3])
{
    return group_moments(ps, species, frame, kmax, acc, vT_out, V_out);
}

/* "M02 M20,M30" -> list of (l,k). Returns count, or -1 on a bad token. */
static int parse_list(const char *spec, int lk[][2], int max)
{
    char buf[256];
    strncpy(buf, spec, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    if (strcmp(buf, "none") == 0 || buf[0] == '\0') return 0;
    int n = 0;
    for (char *tok = strtok(buf, " ,\t"); tok; tok = strtok(NULL, " ,\t")) {
        if ((tok[0] != 'M' && tok[0] != 'm') || strlen(tok) != 3
            || tok[1] < '0' || tok[1] > '0' + HM_LMAX || tok[2] < '0' || tok[2] > '9') {
            fprintf(stderr, "Error: moments: cannot read '%s' (expected M<l><k>, l=0..%d, k=0..9)\n",
                    tok, HM_LMAX);
            return -1;
        }
        if (n >= max) {
            fprintf(stderr, "Error: moments: too many entries (max %d)\n", max);
            return -1;
        }
        lk[n][0] = tok[1] - '0';
        lk[n][1] = tok[2] - '0';
        n++;
    }
    return n;
}

/* continue_run segment: append to an existing, non-empty moment file
 * (header already there) instead of starting it over */
static int hm_append_ok(const SimParams *p, const char *path)
{
    if (!(p->continue_run && p->start_step > 0)) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int c = fgetc(f);
    fclose(f);
    return c != EOF;
}

int hm_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir)
{
    int lk[HM_MAXFILES][2];
    int n = parse_list(p->moments, lk, HM_MAXFILES);
    if (n <= 0) return n;

    /* groups: each species, plus "all" when the masses agree (the thermal
     * speed sqrt(2T/m) is only shared by the whole system if m is) */
    g_ngroups = 0;
    for (int sp = 0; sp < p->num_species; sp++) g_groups[g_ngroups++] = sp;
    if (p->num_species > 1) {
        int same = 1;
        for (int i = 1; i < ps->n; i++) {
            if (ps->mass[i] != ps->mass[0]) { same = 0; break; }
        }
        if (same) g_groups[g_ngroups++] = -1;
        else printf("Moments: species masses differ, so no whole-system ('all') group is written.\n");
    }

    for (int l = 0; l <= HM_LMAX; l++) g_kmax[l] = -1;
    g_nfiles = 0;
    for (int i = 0; i < n; i++) {
        int l = lk[i][0], k = lk[i][1];
        int dup = 0;
        for (int j = 0; j < g_nfiles; j++) dup |= (g_files[j].l == l && g_files[j].k == k);
        if (dup) continue;
        char path[1024];
        snprintf(path, sizeof(path), "%s/M%d%d.csv", data_dir, l, k);
        int app = hm_append_ok(p, path);
        FILE *fp = fopen(path, app ? "a" : "w");
        if (!fp) {
            fprintf(stderr, "Error: cannot open '%s'\n", path);
            hm_close();
            return -1;
        }
        if (!app) {
        fprintf(fp, "step,time");
        for (int g = 0; g < g_ngroups; g++) {
            char gn[16];
            group_name(g_groups[g], gn, sizeof(gn));
            for (int c = 0; c < hm_ncomp(l); c++) {
                if (l == 0) fprintf(fp, ",%s", gn);
                else        fprintf(fp, ",%s_%s", gn, hm_label(l, c));
            }
        }
        fprintf(fp, "\n");
        }
        g_files[g_nfiles].l = l;
        g_files[g_nfiles].k = k;
        g_files[g_nfiles].fp = fp;
        g_nfiles++;
        if (k > g_kmax[l]) g_kmax[l] = k;
    }

    char path[1024];
    snprintf(path, sizeof(path), "%s/moments_ref.csv", data_dir);
    int app_ref = hm_append_ok(p, path);
    g_ref = fopen(path, app_ref ? "a" : "w");
    if (g_ref && !app_ref) {
        fprintf(g_ref, "step,time");
        for (int g = 0; g < g_ngroups; g++) {
            char gn[16];
            group_name(g_groups[g], gn, sizeof(gn));
            fprintf(g_ref, ",%s_n,%s_vT,%s_Vx,%s_Vy,%s_Vz", gn, gn, gn, gn, gn);
        }
        fprintf(g_ref, "\n");
    }
    printf("Moments: %d file(s) in %s, frame=%s, every %d steps\n", g_nfiles, data_dir,
           p->moment_frame ? "total" : "random",
           p->moment_interval > 0 ? p->moment_interval : p->output_interval);
    return g_nfiles;
}

int hm_due(const SimParams *p, int step)
{
    if (g_nfiles == 0) return 0;
    int every = (p->moment_interval > 0) ? p->moment_interval : p->output_interval;
    return every > 0 && (p->start_step + step) % every == 0;   /* md-sim-49: global grid (stops at any step) */
}

void hm_write(const SimParams *p, const ParticleSystem *ps, int global_step)
{
    if (g_nfiles == 0) return;
    static double acc[HM_MAXGROUPS][HM_LMAX + 1][HM_KMAX + 1][HM_MAXC];
    double vT[HM_MAXGROUPS], V[HM_MAXGROUPS][3];
    int cnt[HM_MAXGROUPS];
    for (int g = 0; g < g_ngroups; g++) {
        cnt[g] = group_moments(ps, g_groups[g], p->moment_frame, g_kmax, acc[g], &vT[g], V[g]);
    }
    double t = global_step * p->dt;
    for (int f = 0; f < g_nfiles; f++) {
        int l = g_files[f].l, k = g_files[f].k;
        fprintf(g_files[f].fp, "%d,%.6f", global_step, t);
        for (int g = 0; g < g_ngroups; g++)
            for (int c = 0; c < hm_ncomp(l); c++)
                fprintf(g_files[f].fp, ",%.10e", acc[g][l][k][c]);
        fprintf(g_files[f].fp, "\n");
        fflush(g_files[f].fp);
    }
    if (g_ref) {
        fprintf(g_ref, "%d,%.6f", global_step, t);
        for (int g = 0; g < g_ngroups; g++)
            fprintf(g_ref, ",%d,%.10e,%.10e,%.10e,%.10e", cnt[g], vT[g], V[g][0], V[g][1], V[g][2]);
        fprintf(g_ref, "\n");
        fflush(g_ref);
    }
}

void hm_sync(void)
{
    for (int f = 0; f < g_nfiles; f++) {
        if (g_files[f].fp) { fflush(g_files[f].fp); fsync(fileno(g_files[f].fp)); }
    }
    if (g_ref) { fflush(g_ref); fsync(fileno(g_ref)); }
}

void hm_close(void)
{
    for (int f = 0; f < g_nfiles; f++) {
        if (g_files[f].fp) fclose(g_files[f].fp);
    }
    g_nfiles = 0;
    if (g_ref) fclose(g_ref);
    g_ref = NULL;
}
