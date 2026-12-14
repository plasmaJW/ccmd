#include <unistd.h>
/* md-sim-40 diagnostics: species_energy.csv, g_st(r), legacy rescale.
 * All energies are written PER PARTICLE and in the reported temperature unit
 * (x temperature_report_scale): a Maxwellian species then has k_s = 1.5 T_s with T_s as in
 * timeseries.csv, and u/T is the excess energy per particle of the OCP literature. */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "diag.h"
#include "force_core.h"

static FILE *g_f = NULL;
static FILE *g_fs = NULL;    /* md-sim-47: stress.csv */
static char g_dir[1024];


/* ---------------- md-sim-42: equilibrium VACF ---------------- */
static int     g_vk = 0, g_vn = 0, g_vns = 0, g_vfill = 0, g_vhead = 0;   /* lags, particles, species, filled, next slot */
static double *g_vring = NULL;            /* [lags][n][3] */
static double *g_vsum = NULL;             /* [lags][ns] */
static long long *g_vcnt = NULL;          /* [lags] */
static int     g_vcount_s[MAX_SPECIES];
static int     g_vinterval = 0;
static double  g_vdt = 0.0;
static char    g_vpath[1200];

static void vacf_free(void) { free(g_vring); free(g_vsum); free(g_vcnt); g_vring = NULL; g_vsum = NULL; g_vcnt = NULL; g_vk = 0; }

static int vacf_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append)
{
    if (p->vacf_interval <= 0) return 0;
    if (p->vacf_lags < 1 || p->vacf_lags > 4096) { fprintf(stderr, "Error: vacf_lags must be 1..4096 (got %d)\n", p->vacf_lags); return -1; }
    double bytes = (double)p->vacf_lags * ps->n * 3 * sizeof(double);
    if (bytes > 2.0e9) { fprintf(stderr, "Error: vacf ring buffer %.2f GB > 2 GB: lower vacf_lags (N %d)\n", bytes / 1e9, ps->n); return -1; }
    g_vk = p->vacf_lags; g_vn = ps->n; g_vns = p->num_species > 0 ? p->num_species : 1; g_vfill = 0; g_vhead = 0;
    g_vinterval = p->vacf_interval; g_vdt = p->dt;
    g_vring = malloc((size_t)g_vk * g_vn * 3 * sizeof(double));
    g_vsum = calloc((size_t)g_vk * g_vns, sizeof(double));
    g_vcnt = calloc((size_t)g_vk, sizeof(long long));
    if (!g_vring || !g_vsum || !g_vcnt) { vacf_free(); fprintf(stderr, "Error: vacf: out of memory\n"); return -1; }
    memset(g_vcount_s, 0, sizeof(g_vcount_s));
    for (int i = 0; i < ps->n; i++) { int s = ps->species_id[i]; if (s >= 0 && s < g_vns) g_vcount_s[s]++; }
    snprintf(g_vpath, sizeof(g_vpath), "%s/vacf.csv", data_dir);
    if (append) {                         /* resume the sums of the previous segment(s) */
        FILE *f = fopen(g_vpath, "r");
        if (f) {
            char line[4096];
            if (fgets(line, sizeof(line), f)) {
                while (fgets(line, sizeof(line), f)) {
                    int k; long long c; char *q = line, *e;
                    k = (int)strtol(q, &e, 10);
                    if (e == q || *e != ',') continue;
                    q = e + 1;
                    strtod(q, &e);                                                /* tau */
                    if (*e != ',') continue;
                    q = e + 1;
                    c = strtoll(q, &e, 10);
                    if (*e != ',') continue;
                    q = e + 1;
                    if (k < 0 || k >= g_vk) continue;
                    g_vcnt[k] = c;
                    for (int s = 0; s < g_vns; s++) {
                        double v = strtod(q, &e);                                 /* c_s = sum / (count N_s) */
                        g_vsum[(size_t)k * g_vns + s] = v * (double)c * (g_vcount_s[s] > 0 ? g_vcount_s[s] : 1);
                        if (*e != ',') break;
                        q = e + 1;
                        strtod(q, &e);                                            /* skip z_s */
                        if (*e == ',') q = e + 1;
                    }
                }
            }
            fclose(f);
            printf("vacf: resumed sums from %s (ring buffer restarts empty)\n", g_vpath);
        }
    }
    printf("vacf: every %d steps (from global step %d), %d lags (tau max %.6g), frame %s, ring %.1f MB -> %s\n",
           p->vacf_interval, p->vacf_start, g_vk, (g_vk - 1) * p->vacf_interval * p->dt, p->vacf_frame ? "species" : "lab",
           bytes / 1e6, g_vpath);
    return 0;
}

int diag_vacf_due(const SimParams *p, int step)
{
    if (p->vacf_interval <= 0 || !g_vring) return 0;
    int g = p->start_step + step;
    return g >= p->vacf_start && (g - p->vacf_start) % p->vacf_interval == 0;
}

int diag_vacf_sample(const SimParams *p, const ParticleSystem *ps)
{
    if (!g_vring) return 0;
    int n = g_vn, ns = g_vns;
    double mean[MAX_SPECIES][3] = {{0}};
    if (p->vacf_frame) {
        for (int i = 0; i < n; i++) { int s = ps->species_id[i]; if (s < 0 || s >= ns) continue;
            mean[s][0] += ps->vel[i].x; mean[s][1] += ps->vel[i].y; mean[s][2] += ps->vel[i].z; }
        for (int s = 0; s < ns; s++) if (g_vcount_s[s] > 0) for (int d = 0; d < 3; d++) mean[s][d] /= g_vcount_s[s];
    }
    double *cur = g_vring + (size_t)g_vhead * n * 3;
    for (int i = 0; i < n; i++) {
        int s = ps->species_id[i]; if (s < 0 || s >= ns) s = 0;
        cur[3 * i] = ps->vel[i].x - mean[s][0]; cur[3 * i + 1] = ps->vel[i].y - mean[s][1]; cur[3 * i + 2] = ps->vel[i].z - mean[s][2];
    }
    if (g_vfill < g_vk) g_vfill++;
    for (int k = 0; k < g_vfill; k++) {                     /* pair (now, now - k) */
        int slot = (g_vhead - k + g_vk) % g_vk;
        const double *old = g_vring + (size_t)slot * n * 3;
        double acc[MAX_SPECIES] = {0};
        for (int i = 0; i < n; i++) {
            int s = ps->species_id[i]; if (s < 0 || s >= ns) s = 0;
            acc[s] += cur[3 * i] * old[3 * i] + cur[3 * i + 1] * old[3 * i + 1] + cur[3 * i + 2] * old[3 * i + 2];
        }
        for (int s = 0; s < ns; s++) g_vsum[(size_t)k * ns + s] += acc[s];
        g_vcnt[k]++;
    }
    g_vhead = (g_vhead + 1) % g_vk;
    return 0;
}

static void vacf_write(void)
{
    if (!g_vring) return;
    char tmp[1300]; snprintf(tmp, sizeof(tmp), "%s.tmp", g_vpath);
    FILE *f = fopen(tmp, "w");
    if (!f) { fprintf(stderr, "Warning: cannot write %s\n", tmp); return; }
    fprintf(f, "lag,tau,count");
    for (int s = 0; s < g_vns; s++) fprintf(f, ",c_%d,z_%d", s, s);
    fprintf(f, "\n");
    for (int k = 0; k < g_vk; k++) {
        if (g_vcnt[k] == 0) continue;
        fprintf(f, "%d,%.10g,%lld", k, k * g_vinterval * g_vdt, g_vcnt[k]);
        for (int s = 0; s < g_vns; s++) {
            double ns_ = g_vcount_s[s] > 0 ? g_vcount_s[s] : 1;
            double c = g_vsum[(size_t)k * g_vns + s] / ((double)g_vcnt[k] * ns_);
            double c0 = g_vcnt[0] > 0 ? g_vsum[s] / ((double)g_vcnt[0] * ns_) : 0.0;
            fprintf(f, ",%.17g,%.10g", c, c0 != 0.0 ? c / c0 : 0.0);
        }
        fprintf(f, "\n");
    }
    fflush(f); fsync(fileno(f)); fclose(f);
    rename(tmp, g_vpath);
}

int diag_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append)
{
    strncpy(g_dir, data_dir, sizeof(g_dir) - 1);
    g_dir[sizeof(g_dir) - 1] = '\0';
    if (vacf_open(p, ps, data_dir, append) != 0) return -1;
    if (p->stress) {   /* md-sim-47 */
        char sp[1200];
        snprintf(sp, sizeof(sp), "%s/stress.csv", data_dir);
        g_fs = fopen(sp, append ? "a" : "w");
        if (!g_fs) { fprintf(stderr, "Error: cannot open %s\n", sp); return -1; }
        if (!append)
            fprintf(g_fs, "step,time,Kxx,Kyy,Kzz,Kxy,Kxz,Kyz,Wxx,Wyy,Wzz,Wxy,Wxz,Wyz\n");
    }
    if (!p->species_energy) return 0;
    char path[1200];
    snprintf(path, sizeof(path), "%s/species_energy.csv", data_dir);
    g_f = fopen(path, append ? "a" : "w");
    if (!g_f) { fprintf(stderr, "Error: cannot open %s\n", path); return -1; }
    if (!append) {
        int ns = p->num_species;
        fprintf(g_f, "step,time");
        for (int s = 0; s < ns; s++) fprintf(g_f, ",k_%d", s);
        for (int s = 0; s < ns; s++) for (int t = s; t < ns; t++) fprintf(g_f, ",u_%d%d", s, t);
        fprintf(g_f, ",u_total,e_total");
        for (int s = 0; s < ns; s++) fprintf(g_f, ",P%d_x,P%d_y,P%d_z", s, s, s);
        fprintf(g_f, ",legacy_vratio\n");
    }
    return 0;
}

void diag_close(void)
{
    if (g_f) fclose(g_f);
    if (g_fs) fclose(g_fs);
    g_f = NULL; g_fs = NULL;
    vacf_write(); vacf_free();
}
void diag_sync(void)   /* periodic checkpoint (md-sim-41: + fsync; md-sim-47: + stress.csv) */
{
    if (g_f) { fflush(g_f); fsync(fileno(g_f)); }
    if (g_fs) { fflush(g_fs); fsync(fileno(g_fs)); }
    vacf_write();
}

/* md-sim-47: one stress.csv row. K_ab = sum_i m_i w_a w_b with w = v - (centre-of-mass velocity),
 * W = virial (ewald_virial / gpu_ewald_virial); both totals in code energy units (not per
 * particle, not x temperature_report_scale): P_ab V = K_ab + W_ab, and trace K / 2 + U = energy
 * column of timeseries.csv when the total momentum is zero. */
int diag_stress_write(const SimParams *p, const ParticleSystem *ps, int gstep, const double W[6])
{
    if (!g_fs) return 0;
    double M = 0.0, U[3] = {0, 0, 0}, K[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 0; i < ps->n; i++) {
        M += ps->mass[i];
        U[0] += ps->mass[i] * ps->vel[i].x; U[1] += ps->mass[i] * ps->vel[i].y; U[2] += ps->mass[i] * ps->vel[i].z;
    }
    for (int c = 0; c < 3; c++) U[c] /= M;
    for (int i = 0; i < ps->n; i++) {
        double m = ps->mass[i], wx = ps->vel[i].x - U[0], wy = ps->vel[i].y - U[1], wz = ps->vel[i].z - U[2];
        K[0] += m * wx * wx; K[1] += m * wy * wy; K[2] += m * wz * wz;
        K[3] += m * wx * wy; K[4] += m * wx * wz; K[5] += m * wy * wz;
    }
    fprintf(g_fs, "%d,%.6f", gstep, gstep * p->dt);
    for (int c = 0; c < 6; c++) fprintf(g_fs, ",%.12e", K[c]);
    for (int c = 0; c < 6; c++) fprintf(g_fs, ",%.12e", W[c]);
    fputc('\n', g_fs);
    return 0;
}

/* md-sim-79: pe_all = the full potential of this configuration (NAN = not known). A species pair whose
 * mask holds every particle (two species: the pair (0,1)) is then pe_all itself, the same call with the
 * same charges -- one masked call fewer per output row (4 -> 3 for two species). */
int diag_species_pe(const SimParams *p, ParticleSystem *ps, DiagPotFn pot, void *arg, double *ust, double pe_all)
{
    int ns = p->num_species, n = ps->n;
    double *q = malloc(sizeof(double) * n);
    if (!q) return -1;
    double uself[MAX_SPECIES];
    int cnt[MAX_SPECIES] = {0};
    for (int i = 0; i < n; i++) if (ps->species_id[i] >= 0 && ps->species_id[i] < ns) cnt[ps->species_id[i]]++;
    for (int s = 0; s < ns; s++) {
        for (int i = 0; i < n; i++) q[i] = ps->species_id[i] == s ? ps->charge[i] : 0.0;
        if (pot(arg, ps, q, &uself[s]) != 0) { free(q); return -1; }
        ust[s * ns + s] = uself[s];
    }
    for (int s = 0; s < ns; s++)
        for (int t = s + 1; t < ns; t++) {
            double u2;
            if (!isnan(pe_all) && cnt[s] + cnt[t] == n) u2 = pe_all;
            else {
                for (int i = 0; i < n; i++) q[i] = (ps->species_id[i] == s || ps->species_id[i] == t) ? ps->charge[i] : 0.0;
                if (pot(arg, ps, q, &u2) != 0) { free(q); return -1; }
            }
            ust[s * ns + t] = u2 - uself[s] - uself[t];
        }
    free(q);
    return 0;
}

int diag_species_write(const SimParams *p, const ParticleSystem *ps, int gstep, double u_total,
                       const double *ust, double vratio)
{
    if (!g_f) return 0;
    int ns = p->num_species;
    double k[MAX_SPECIES] = {0}, P[MAX_SPECIES][3] = {{0}};
    int cnt[MAX_SPECIES] = {0};
    for (int i = 0; i < ps->n; i++) {
        int s = ps->species_id[i];
        if (s < 0 || s >= ns) continue;
        const Vec3 v = ps->vel[i];
        k[s] += 0.5 * ps->mass[i] * (v.x * v.x + v.y * v.y + v.z * v.z);
        P[s][0] += ps->mass[i] * v.x; P[s][1] += ps->mass[i] * v.y; P[s][2] += ps->mass[i] * v.z;
        cnt[s]++;
    }
    double sc = p->temperature_report_scale, N = (double)ps->n, ktot = 0.0;
    fprintf(g_f, "%d,%.6f", gstep, gstep * p->dt);
    for (int s = 0; s < ns; s++) { fprintf(g_f, ",%.10e", cnt[s] ? sc * k[s] / cnt[s] : 0.0); ktot += k[s]; }
    for (int s = 0; s < ns; s++) for (int t = s; t < ns; t++) fprintf(g_f, ",%.10e", sc * ust[s * ns + t] / N);
    fprintf(g_f, ",%.10e,%.12e", sc * u_total / N, sc * (u_total + ktot) / N);
    for (int s = 0; s < ns; s++) fprintf(g_f, ",%.10e,%.10e,%.10e", P[s][0], P[s][1], P[s][2]);
    fprintf(g_f, ",%.10f\n", vratio);
    return 0;
}

int diag_gr_due(const SimParams *p, int step)
{
    int g = p->start_step + step, last = p->start_step + p->num_steps;
    for (int k = 0; k < p->gr_count; k++) {
        if (p->gr_steps[k] == g) return 1;
        if (p->gr_steps[k] < 0 && g == last && step == p->num_steps) return 1;
    }
    return 0;
}

/* Pair-distance histogram by a cell list (minimum image), r < rmax (capped at L/2 by the caller).
 * h[(s*ns+t)*nb + b] (s <= t) counts each unordered pair once; cnt[s] = particles of species s.
 * md-sim-80: split out of diag_gr_write so that entropy.c can use the same counts. */
int diag_pair_hist(const SimParams *p, const ParticleSystem *ps, double rmax, int nb, double *h, int *cnt)
{
    int ns = p->num_species, n = ps->n;
    double L = p->box_length;
    double dr = rmax / nb, rmax2 = rmax * rmax;
    /* md-sim-80: cells of side >= rmax/2 searched two cells out (about 40 % fewer distance checks than
     * cells of side rmax); the counts are integers, so the histogram is the same as before */
    int nc = (int)floor(2.0 * L / rmax); if (nc < 1) nc = 1; if (nc > 512) nc = 512;
    int reach = nc >= 5 ? 2 : 0;
    if (reach == 0) { nc = (int)floor(L / rmax); if (nc < 1) nc = 1; if (nc > 256) nc = 256; reach = nc >= 3 ? 1 : 0; }
    double cl = L / nc;
    int ncell = nc * nc * nc;
    int *head = malloc(sizeof(int) * ncell), *next = malloc(sizeof(int) * n);
    if (!head || !next) { free(head); free(next); return -1; }
    memset(h, 0, sizeof(double) * (size_t)ns * ns * nb);
    for (int c = 0; c < ncell; c++) head[c] = -1;
    for (int s = 0; s < ns; s++) cnt[s] = 0;
    for (int i = 0; i < n; i++) {
        double x = ps->pos[i].x - L * floor(ps->pos[i].x / L), y = ps->pos[i].y - L * floor(ps->pos[i].y / L),
               z = ps->pos[i].z - L * floor(ps->pos[i].z / L);
        int cx = (int)(x / cl) % nc, cy = (int)(y / cl) % nc, cz = (int)(z / cl) % nc;
        int c = (cx * nc + cy) * nc + cz;
        next[i] = head[c]; head[c] = i;
        if (ps->species_id[i] >= 0 && ps->species_id[i] < ns) cnt[ps->species_id[i]]++;
    }
    for (int cx = 0; cx < nc; cx++) for (int cy = 0; cy < nc; cy++) for (int cz = 0; cz < nc; cz++) {
        int c = (cx * nc + cy) * nc + cz;
        for (int ox = -reach; ox <= reach; ox++) for (int oy = -reach; oy <= reach; oy++) for (int oz = -reach; oz <= reach; oz++) {
            int d = (((cx + ox + nc) % nc) * nc + (cy + oy + nc) % nc) * nc + (cz + oz + nc) % nc;
            if (reach == 0 && d != c) continue;
            for (int i = head[c]; i >= 0; i = next[i])
                for (int j = (reach == 0 ? 0 : head[d]); reach == 0 ? j < n : j >= 0; j = (reach == 0 ? j + 1 : next[j])) {
                    if (j <= i) continue;                      /* each unordered pair once */
                    double dx = md_min_image(ps->pos[i].x - ps->pos[j].x, L);
                    double dy = md_min_image(ps->pos[i].y - ps->pos[j].y, L);
                    double dz = md_min_image(ps->pos[i].z - ps->pos[j].z, L);
                    double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= rmax2) continue;
                    int b = (int)(sqrt(r2) / dr); if (b >= nb) continue;
                    int s = ps->species_id[i], t = ps->species_id[j];
                    if (s > t) { int tmp = s; s = t; t = tmp; }
                    h[(s * ns + t) * nb + b] += 1.0;
                }
            if (reach == 0) goto cell_done;
        }
        cell_done:;
    }
    free(head); free(next);
    return 0;
}

/* g_st(r) = V/(N_s N_t) * <pairs s-t in shell>/(4 pi r^2 dr), s != t counted once per ordered pair
 * normalisation (s,t) and (t,s) are the same quantity; written for s <= t. */
int diag_gr_write(const SimParams *p, const ParticleSystem *ps, int gstep)
{
    int ns = p->num_species, n = ps->n, nb = p->gr_bins > 0 ? p->gr_bins : 250;
    double L = p->box_length, rmax = p->gr_rmax > 0 ? p->gr_rmax : 5.0;
    if (rmax > 0.5 * L) rmax = 0.5 * L;
    double dr = rmax / nb;
    double *h = calloc((size_t)ns * ns * nb, sizeof(double));
    int cnt[MAX_SPECIES] = {0};
    if (!h || diag_pair_hist(p, ps, rmax, nb, h, cnt) != 0) { free(h); return -1; }
    char path[1400];
    snprintf(path, sizeof(path), "%s/gr_step%010d.dat", g_dir, gstep);
    FILE *f = fopen(path, "w");
    if (!f) { free(h); return -1; }
    double V = L * L * L;
    fprintf(f, "# g_st(r) at step %d (t = %.6f), N = %d, L = %.6f, dr = %.6g, minimum image, r in r0 units\n# r", gstep, gstep * p->dt, n, L, dr);
    for (int s = 0; s < ns; s++) for (int t = s; t < ns; t++) fprintf(f, " g_%d%d", s, t);
    fprintf(f, "\n");
    for (int b = 0; b < nb; b++) {
        double r0 = b * dr, r1 = r0 + dr, shell = 4.0 / 3.0 * M_PI * (r1 * r1 * r1 - r0 * r0 * r0);
        fprintf(f, "%.6f", r0 + 0.5 * dr);
        for (int s = 0; s < ns; s++) for (int t = s; t < ns; t++) {
            double pairs = (s == t) ? 0.5 * cnt[s] * (cnt[s] - 1.0) : (double)cnt[s] * cnt[t];
            fprintf(f, " %.6f", pairs > 0 ? h[(s * ns + t) * nb + b] * V / (pairs * shell) : 0.0);
        }
        fprintf(f, "\n");
    }
    fclose(f);
    printf("  g(r) step %d -> %s\n", gstep, path);
    free(h);
    return 0;
}

double diag_legacy_k(const SimParams *p, const ParticleSystem *ps)
{
    int ns = p->num_species;
    double k[MAX_SPECIES] = {0}, m[MAX_SPECIES] = {0};
    int cnt[MAX_SPECIES] = {0};
    double ktot = 0.0;
    for (int i = 0; i < ps->n; i++) {
        int s = ps->species_id[i];
        const Vec3 v = ps->vel[i];
        double e = 0.5 * ps->mass[i] * (v.x * v.x + v.y * v.y + v.z * v.z);
        ktot += e;
        if (s >= 0 && s < ns) { k[s] += e; m[s] = ps->mass[i]; cnt[s]++; }
    }
    if (p->legacy_rescale == 2) {             /* MJUFLOW: Ktotal = (ma Ka + mb Kb)/(ma + mb), K per particle */
        double num = 0.0, den = 0.0;
        for (int s = 0; s < ns; s++) if (cnt[s]) { num += m[s] * k[s] / cnt[s]; den += m[s]; }
        return den > 0 ? num / den : 0.0;
    }
    return ktot / ps->n;                       /* MD5: Ktotal = (Ka + Kb)/N0 */
}
