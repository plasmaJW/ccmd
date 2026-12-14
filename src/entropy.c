/* md-sim-80: entropy per particle (docs/ENTROPY.txt, include/entropy.h). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include "entropy.h"
#include "hermite.h"
#include "hmoments.h"
#include "diag.h"

#define EN_MAXLK 40
#define EN_PSI_FLOOR 1e-3  /* 1 + psi is floored here (en_kinetic; counted in nclip) */
#define EN_MINCOUNT 20.0   /* pairs per merged g(r) bin at g = 1 (en_pair) */

static FILE *g_f = NULL;
static int   g_lk[EN_MAXLK][2];
static int   g_nlk = 0;
static int   g_on = 0;

int en_parse_list(const char *spec, int lk[][2], int max)
{
    char buf[256];
    strncpy(buf, spec, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    if (strcmp(buf, "none") == 0 || buf[0] == '\0') return 0;
    int n = 0;
    for (char *tok = strtok(buf, " ,\t"); tok; tok = strtok(NULL, " ,\t")) {
        if ((tok[0] != 'M' && tok[0] != 'm') || strlen(tok) != 3 || tok[1] < '0' || tok[1] > '0' + HM_LMAX
            || tok[2] < '0' || tok[2] > '9') {
            fprintf(stderr, "Error: entropy_moments: cannot read '%s' (expected M<l><k>, l=0..%d, k=0..9)\n",
                    tok, HM_LMAX);
            return -1;
        }
        int l = tok[1] - '0', k = tok[2] - '0';
        if ((l == 0 && k <= 1) || (l == 1 && k == 0)) continue;   /* density, temperature, flow: zero */
        int dup = 0;
        for (int i = 0; i < n; i++) dup |= (lk[i][0] == l && lk[i][1] == k);
        if (dup) continue;
        if (n >= max) { fprintf(stderr, "Error: entropy_moments: too many entries (max %d)\n", max); return -1; }
        lk[n][0] = l; lk[n][1] = k; n++;
    }
    return n;
}

int en_kinetic(const ParticleSystem *ps, double box_length, int species, int nlk, const int lk[][2],
               EnKinetic *out, double *terms)
{
    static double acc[HM_LMAX + 1][HM_KMAX + 1][HM_MAXC];
    int kmax[HM_LMAX + 1] = {-1, -1, -1, -1};
    for (int i = 0; i < nlk; i++) if (lk[i][1] > kmax[lk[i][0]]) kmax[lk[i][0]] = lk[i][1];
    double vT, V[3];
    int n = hm_group_moments(ps, species, 0, kmax, acc, &vT, V);   /* random frame */
    memset(out, 0, sizeof(*out));
    out->vT = vT;
    out->n = n;
    if (n == 0 || vT <= 0.0) return n;
    double vol = box_length * box_length * box_length;
    out->sM = -log(n / vol) + 1.5 * log(M_PI * vT * vT) + 1.5;
    /* second order, and the expansion coefficients c_lk = M^{lk}/sigma_k^l of psi = f/f_M - 1 */
    double raw2 = 0.0, bias = 0.0;
    static double coef[EN_MAXLK][HM_MAXC];
    for (int i = 0; i < nlk; i++) {
        int l = lk[i][0], k = lk[i][1];
        double mm = 0.0, sig = hm_sigma(l, k);
        for (int c = 0; c < hm_ncomp(l); c++) {
            mm += hm_mult(l, c) * acc[l][k][c] * acc[l][k][c];
            coef[i][c] = hm_mult(l, c) * acc[l][k][c] / sig;
        }
        double t = -0.5 * mm / sig;
        if (terms) terms[i] = t;
        raw2 += t;
        bias += -0.5 * (2.0 * l + 1.0) / n;   /* <M.M/sigma> of a Maxwellian sample = (2l+1)/n */
    }
    /* Grad form: s - s_M = -<ln(f/f_M)>_f = -(1/n) sum_i ln(1 + psi(s_i)), psi = sum c_lk . P^l L_k.
     * Exact for a distribution of the truncated Grad form; equal to the second order for small psi. */
    double inv = 1.0 / vT, sumlog = 0.0, Lk[HM_KMAX + 1], P[HM_MAXC];
    int clip = 0;
    for (int i = 0; i < ps->n; i++) {
        if (ps->species_id[i] != species) continue;
        double sv[3] = {(ps->vel[i].x - V[0]) * inv, (ps->vel[i].y - V[1]) * inv, (ps->vel[i].z - V[2]) * inv};
        double s2 = sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2], psi = 0.0;
        int lastl = -1;
        for (int j = 0; j < nlk; j++) {
            int l = lk[j][0], k = lk[j][1];
            if (l != lastl) { hm_sonine_all(l, kmax[l], s2, Lk); hm_tensor(l, sv, s2, P); lastl = l; }
            double dot = 0.0;
            for (int c = 0; c < hm_ncomp(l); c++) dot += coef[j][c] * P[c];
            psi += dot * Lk[k];
        }
        if (1.0 + psi < EN_PSI_FLOOR) { psi = EN_PSI_FLOOR - 1.0; clip++; }
        sumlog += log1p(psi);
    }
    out->ds2   = raw2 - bias;
    out->dsg   = -sumlog / n - bias;
    out->bias  = bias;
    out->sd    = 0.5 * sqrt(4.0 * fabs(bias) * n) / n;   /* 1/2 sqrt(2 nu)/n, nu = sum (2l+1) = -2 n bias */
    out->nclip = clip;
    return n;
}

int en_pair(const SimParams *p, const ParticleSystem *ps, double *s2_raw, double *s2_corr, double *s2_pair)
{
    int ns = p->num_species, nb = p->gr_bins > 0 ? p->gr_bins : 250;
    double L = p->box_length, rmax = p->gr_rmax > 0 ? p->gr_rmax : 5.0;
    if (rmax > 0.5 * L) rmax = 0.5 * L;
    double dr = rmax / nb, V = L * L * L, N = (double)ps->n;
    double *h = malloc(sizeof(double) * (size_t)ns * ns * nb);
    int cnt[MAX_SPECIES] = {0};
    if (!h || diag_pair_hist(p, ps, rmax, nb, h, cnt) != 0) { free(h); return -1; }
    double raw = 0.0, corr = 0.0;
    int ip = 0;
    for (int s = 0; s < ns; s++) for (int t = s; t < ns; t++) {
        double P = (s == t) ? 0.5 * cnt[s] * (cnt[s] - 1.0) : (double)cnt[s] * cnt[t];
        double integ = 0.0, nz = 0.0;
        if (P > 0) {
            /* Bins are merged from r = 0 outward until a merged bin would hold EN_MINCOUNT pairs at g = 1,
             * so that the counting-noise bias 1/(2 mu) of each bin is the small-noise value. At N 1e5 and
             * dr 0.02 r0 only r < ~0.04 r0 is merged. */
            double c = 0.0, shell = 0.0;
            for (int b = 0; b < nb; b++) {
                double r0 = b * dr, r1 = r0 + dr;
                shell += 4.0 / 3.0 * M_PI * (r1 * r1 * r1 - r0 * r0 * r0);
                c += h[(s * ns + t) * nb + b];
                double expc = P * shell / V;
                if (expc < EN_MINCOUNT && b < nb - 1) continue;
                double g = c / expc;
                integ += ((g > 0 ? g * log(g) : 0.0) - g + 1.0) * shell;   /* [g ln g - g + 1] 4 pi r^2 dr */
                if (c > 0) nz += 1.0;
                c = 0.0; shell = 0.0;
            }
        }
        double part = -(P / V) * integ / N;          /* this pair's share of s2, per particle */
        double fix  = 0.5 * nz / N;                  /* counting-noise bias of the nonzero bins */
        raw  += part;
        corr += part + fix;
        if (s2_pair) s2_pair[ip] = part + fix;
        ip++;
    }
    free(h);
    *s2_raw = raw;
    *s2_corr = corr;
    return 0;
}

int en_open(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append)
{
    (void)ps;
    g_on = 0;
    if (!p->entropy) return 0;
    g_nlk = en_parse_list(p->entropy_moments, g_lk, EN_MAXLK);
    if (g_nlk < 0) return -1;
    char path[1100];
    snprintf(path, sizeof(path), "%s/entropy.csv", data_dir);
    int app = 0;
    if (append) {
        FILE *t = fopen(path, "r");
        if (t) { app = fgetc(t) != EOF; fclose(t); }
    }
    g_f = fopen(path, app ? "a" : "w");
    if (!g_f) { fprintf(stderr, "Error: cannot open '%s'\n", path); return -1; }
    int ns = p->num_species;
    if (!app) {
        fprintf(g_f, "step,time");
        for (int s = 0; s < ns; s++)
            fprintf(g_f, ",vT_s%d,sM_s%d,dkin2_s%d,dkin_s%d,bias_s%d,sd_s%d,nclip_s%d,skin_s%d", s, s, s, s, s, s, s, s);
        for (int s = 0; s < ns; s++)
            for (int i = 0; i < g_nlk; i++) fprintf(g_f, ",d%d%d_s%d", g_lk[i][0], g_lk[i][1], s);
        fprintf(g_f, ",s_kin");
        if (p->entropy_pair) {
            for (int s = 0; s < ns; s++) for (int t = s; t < ns; t++) fprintf(g_f, ",s2_%d%d", s, t);
            fprintf(g_f, ",s2_raw,s2,s_total");
        }
        fprintf(g_f, "\n");
        fflush(g_f);
    }
    g_on = 1;
    double rmax = p->gr_rmax > 0 ? p->gr_rmax : 5.0;
    if (rmax > 0.5 * p->box_length) rmax = 0.5 * p->box_length;
    printf("Entropy: %s/entropy.csv every %d steps; kinetic part with %d moment(s)", data_dir,
           p->entropy_interval > 0 ? p->entropy_interval : p->output_interval, g_nlk);
    if (p->entropy_pair) printf(", pair part s2 from g(r) up to r = %.3g r0 (%d bins)", rmax,
                                p->gr_bins > 0 ? p->gr_bins : 250);
    printf("\n");
    return 1;
}

int en_due(const SimParams *p, int step)
{
    if (!g_on) return 0;
    int every = p->entropy_interval > 0 ? p->entropy_interval : p->output_interval;
    return every > 0 && (p->start_step + step) % every == 0;
}

int en_write(const SimParams *p, const ParticleSystem *ps, int global_step)
{
    if (!g_on) return 0;
    int ns = p->num_species;
    EnKinetic k[MAX_SPECIES];
    static double terms[MAX_SPECIES][EN_MAXLK];
    double skin = 0.0, N = (double)ps->n;
    for (int s = 0; s < ns; s++) {
        en_kinetic(ps, p->box_length, s, g_nlk, (const int (*)[2])g_lk, &k[s], terms[s]);
        skin += k[s].n / N * (k[s].sM + k[s].dsg);
    }
    fprintf(g_f, "%d,%.6f", global_step, global_step * p->dt);
    for (int s = 0; s < ns; s++)
        fprintf(g_f, ",%.10e,%.12e,%.10e,%.10e,%.4e,%.3e,%d,%.12e", k[s].vT, k[s].sM, k[s].ds2, k[s].dsg, k[s].bias,
                k[s].sd, k[s].nclip, k[s].sM + k[s].dsg);
    for (int s = 0; s < ns; s++)
        for (int i = 0; i < g_nlk; i++) fprintf(g_f, ",%.6e", terms[s][i]);
    fprintf(g_f, ",%.12e", skin);
    if (p->entropy_pair) {
        double s2r, s2c, s2p[MAX_SPECIES * (MAX_SPECIES + 1) / 2];
        if (en_pair(p, ps, &s2r, &s2c, s2p) != 0) return -1;
        int np = ns * (ns + 1) / 2;
        for (int i = 0; i < np; i++) fprintf(g_f, ",%.10e", s2p[i]);
        fprintf(g_f, ",%.10e,%.10e,%.12e", s2r, s2c, skin + s2c);
    }
    fprintf(g_f, "\n");
    fflush(g_f);
    return 0;
}

void en_sync(void)
{
    if (g_f) { fflush(g_f); fsync(fileno(g_f)); }
}

void en_close(void)
{
    if (g_f) fclose(g_f);
    g_f = NULL;
    g_on = 0;
}
