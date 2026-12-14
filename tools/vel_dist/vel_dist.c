/* vel_dist -- velocity sampler for a prescribed set of higher-order moments.
 *
 * Stand-alone C version of the Fortran vel_dist program (Init.cuf /
 * Vel_Dist.cuf). The target distribution is Grad's moment expansion
 *
 *   f(s) = f_M(s) [ 1 + sum_{lk} (1/sigma_k^l) M^{lk} . P^l(s) L_k^{(l+1/2)}(s^2) ],
 *   s = (v - drift) / v_T,  f_M = pi^{-3/2} exp(-s^2)
 *
 * (Ji & Held, Phys. Plasmas 13, 102103 (2006), Eqs. (8)-(17); conventions in
 * include/hermite.h), and particles are drawn from it by Monte-Carlo rejection:
 *
 *   1. propose s from the Maxwellian f_M itself (a Gaussian, so no proposals
 *      are wasted far out in the tails, unlike the Fortran code's uniform
 *      proposals in the cube [-vmax, vmax]^3);
 *   2. accept with probability max(r(s), 0) / C, r(s) = f/f_M = 1 + sum(...),
 *      C >= max r over |s| <= smax, found on a grid and enforced at run time
 *      (if any proposal exceeds C, the species is redrawn with a larger C);
 *   3. optionally fix the low moments exactly with an affine map (mean flow,
 *      temperature, and the anisotropy M^20) -- fix_low_moments=on;
 *   4. measure every moment up to check_kmax, compare with the target in
 *      units of the sampling noise, and with tries > 1 keep the draw with
 *      the smallest worst deviation (what the Fortran driver did by re-running
 *      with new seeds until M21/M20 and M22/M20 were below a tolerance).
 *
 * The Grad expansion can be negative for large |s|. Those regions are
 * clipped to zero by the rejection step, which shifts the realized moments
 * away from the target; the report prints how much Maxwellian probability
 * fell in the negative region so this can be judged.
 *
 * Output: the Fortran DumpWrite velocity format ("%d,%25.10E,%25.10E,%25.10E"),
 * ids 1..N with species in input order -- pair it with any position file and
 * load it in md-sim with init_mode=fortran_dump.
 *
 * Usage:   vel_dist <input file>          (see vel_dist_example.in)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include "hermite.h"

#define MAXSP 8
#define MAXTERMS 32

typedef struct {
    int    l, k;
    double M[HM_MAXC];   /* target components */
    double W[HM_MAXC];   /* mult_c * M_c / sigma_k^l, for the contraction */
} Term;

typedef struct {
    int    count;
    double vT;           /* thermal speed sqrt(2T/m), output velocity units */
    double temperature, mass;
    int    vT_set, T_set;
    double drift[3];
    int    nterms;
    Term   term[MAXTERMS];   /* expansion actually sampled (targets + corrections) */
    int    ntgt;
    Term   tgt[MAXTERMS];    /* the moments asked for */
} Species;

typedef struct {
    char     output[512];
    char     report[512];
    uint64_t seed;
    double   smax;
    int      grid;
    int      fix_low;
    int      tries;
    int      check_kmax;
    int      correct_iter;  /* bias-correction iterations (0 = off) */
    long     pilot;         /* pilot sample size for the correction */
    int      temp_conv;  /* 0 physical: vT = sqrt(2T/m); 1 gamma: vT = sqrt(T/m) */
    int      nsp;
    Species  sp[MAXSP];
} Input;

/* ---------------------------------------------------------------- RNG ---- */
/* xoshiro256** seeded through splitmix64: fast, high quality, reproducible */
static uint64_t rng_s[4];
static int    rng_have_spare = 0;
static double rng_spare;
static uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static void rng_seed(uint64_t seed)
{
    for (int i = 0; i < 4; i++) rng_s[i] = splitmix64(&seed);
    rng_have_spare = 0;
}
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(void)
{
    uint64_t r = rotl(rng_s[1] * 5, 7) * 9, t = rng_s[1] << 17;
    rng_s[2] ^= rng_s[0]; rng_s[3] ^= rng_s[1]; rng_s[1] ^= rng_s[2]; rng_s[0] ^= rng_s[3];
    rng_s[2] ^= t; rng_s[3] = rotl(rng_s[3], 45);
    return r;
}
static inline double rng_uniform(void) { return (rng_next() >> 11) * 0x1.0p-53; }
static double rng_gauss(void)   /* standard normal, polar Box-Muller */
{
    if (rng_have_spare) { rng_have_spare = 0; return rng_spare; }
    double u, v, q;
    do {
        u = 2.0 * rng_uniform() - 1.0;
        v = 2.0 * rng_uniform() - 1.0;
        q = u * u + v * v;
    } while (q >= 1.0 || q == 0.0);
    double f = sqrt(-2.0 * log(q) / q);
    rng_spare = v * f;
    rng_have_spare = 1;
    return u * f;
}

/* ------------------------------------------------------------ input ---- */
static void trim(char *s)
{
    for (size_t k = strlen(s); k > 0 && (s[k-1] == '\n' || s[k-1] == '\r' || s[k-1] == ' '
                                        || s[k-1] == '\t'); k--) s[k-1] = '\0';
    char *p = s;
    while (*p == ' ' || *p == '\t') p++;
    if (p != s) memmove(s, p, strlen(p) + 1);
}

/* value of species<k>_M<l><k>:
 *   l=0  "0.2"
 *   l=1  "0.22,0,0"                         (x,y,z)
 *   l>=2 "xx:0.1, zz:-0.1"                  (unlisted components are 0) */
static int parse_moment(int l, char *value, double *M, const char *key)
{
    for (int c = 0; c < HM_MAXC; c++) M[c] = 0.0;
    if (l == 0) {
        char *end;
        M[0] = strtod(value, &end);
        return (end == value) ? -1 : 0;
    }
    if (l == 1) {
        return (sscanf(value, " %lf , %lf , %lf", &M[0], &M[1], &M[2]) == 3) ? 0 : -1;
    }
    for (char *tok = strtok(value, ","); tok; tok = strtok(NULL, ",")) {
        char lab[16];
        double x;
        trim(tok);
        if (sscanf(tok, "%15[xyz] : %lf", lab, &x) != 2) {
            fprintf(stderr, "Error: %s: cannot read '%s' (expected e.g. xx:0.1)\n", key, tok);
            return -1;
        }
        int c = hm_comp_from_label(l, lab);
        if (c < 0) {
            fprintf(stderr, "Error: %s: '%s' is not a rank-%d component\n", key, lab, l);
            return -1;
        }
        M[c] = x;
    }
    return 0;
}

static int read_input(const char *fname, Input *in)
{
    FILE *fp = fopen(fname, "r");
    if (!fp) {
        fprintf(stderr, "Error: cannot open '%s'\n", fname);
        return -1;
    }
    memset(in, 0, sizeof(*in));
    strcpy(in->output, "vel.csv");
    in->seed = 12345;
    in->smax = 5.0;
    in->grid = 64;
    in->fix_low = 1;
    in->tries = 1;
    in->check_kmax = 3;
    in->correct_iter = 0;
    in->pilot = 400000;
    in->nsp = 1;
    for (int i = 0; i < MAXSP; i++) { in->sp[i].mass = 1.0; }

    char raw[1024];
    int bad = 0;
    while (fgets(raw, sizeof(raw), fp)) {
        char *line = raw;
        while (*line == ' ' || *line == '\t') line++;
        if (*line == '#' || *line == '\n' || *line == '\r' || *line == '\0') continue;
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        char key[128], value[900];
        strncpy(key, line, sizeof(key) - 1); key[sizeof(key) - 1] = '\0';
        strncpy(value, eq + 1, sizeof(value) - 1); value[sizeof(value) - 1] = '\0';
        for (char *c = value + 1; *c; c++)
            if (*c == '#' && (c[-1] == ' ' || c[-1] == '\t')) { *c = '\0'; break; }
        trim(key);
        trim(value);

        if      (!strcmp(key, "output"))      snprintf(in->output, sizeof(in->output), "%.500s", value);
        else if (!strcmp(key, "report"))      snprintf(in->report, sizeof(in->report), "%.500s", value);
        else if (!strcmp(key, "seed"))        in->seed = strtoull(value, NULL, 10);
        else if (!strcmp(key, "smax"))        in->smax = atof(value);
        else if (!strcmp(key, "grid"))        in->grid = atoi(value);
        else if (!strcmp(key, "tries"))       in->tries = atoi(value);
        else if (!strcmp(key, "check_kmax"))  in->check_kmax = atoi(value);
        else if (!strcmp(key, "correct_iter")) in->correct_iter = atoi(value);
        else if (!strcmp(key, "pilot"))       in->pilot = atol(value);
        else if (!strcmp(key, "num_species")) in->nsp = atoi(value);
        else if (!strcmp(key, "fix_low_moments")) in->fix_low = !strcmp(value, "on");
        else if (!strcmp(key, "temperature_convention")) {
            if      (!strcmp(value, "physical")) in->temp_conv = 0;
            else if (!strcmp(value, "gamma"))    in->temp_conv = 1;
            else { fprintf(stderr, "Error: temperature_convention must be physical or gamma\n"); bad = 1; }
        }
        else if (!strncmp(key, "species", 7)) {
            int idx;
            char field[32];
            if (sscanf(key, "species%d_%31s", &idx, field) != 2 || idx < 0 || idx >= MAXSP) {
                fprintf(stderr, "Error: cannot read key '%s'\n", key);
                bad = 1;
                continue;
            }
            Species *sp = &in->sp[idx];
            if      (!strcmp(field, "count"))       sp->count = atoi(value);
            else if (!strcmp(field, "vT"))          { sp->vT = atof(value); sp->vT_set = 1; }
            else if (!strcmp(field, "temperature")) { sp->temperature = atof(value); sp->T_set = 1; }
            else if (!strcmp(field, "mass"))        sp->mass = atof(value);
            else if (!strcmp(field, "drift")) {
                if (sscanf(value, " %lf , %lf , %lf", &sp->drift[0], &sp->drift[1], &sp->drift[2]) != 3) {
                    fprintf(stderr, "Error: %s must be ux,uy,uz\n", key);
                    bad = 1;
                }
            }
            else if (field[0] == 'M' && strlen(field) == 3 && field[1] >= '0' && field[1] <= '3'
                     && field[2] >= '0' && field[2] <= '9') {
                int l = field[1] - '0', k = field[2] - '0';
                if ((l == 0 && k <= 1) || (l == 1 && k == 0)) {
                    fprintf(stderr, "Error: %s: M00, M01 and M10 are fixed by count, temperature "
                                    "and drift -- set those instead\n", key);
                    bad = 1;
                    continue;
                }
                if (sp->nterms >= MAXTERMS) { fprintf(stderr, "Error: too many moments\n"); bad = 1; continue; }
                Term *t = &sp->term[sp->nterms];
                t->l = l; t->k = k;
                if (parse_moment(l, value, t->M, key) != 0) {
                    fprintf(stderr, "Error: cannot read %s = %s\n", key, value);
                    bad = 1;
                    continue;
                }
                double tr[3];
                int ntr = hm_traces(l, t->M, tr);
                for (int i = 0; i < ntr; i++) {
                    if (fabs(tr[i]) > 1e-12) {
                        fprintf(stderr, "Error: %s is not traceless (trace %d = %g). Moment tensors "
                                        "are symmetric and traceless:\n"
                                        "       l=2: xx+yy+zz = 0;  l=3: xxx+xyy+xzz = xxy+yyy+yzz = "
                                        "xxz+yyz+zzz = 0.\n"
                                        "       Unlisted components are 0, so list e.g. both "
                                        "xx:0.1 and zz:-0.1.\n", key, i, tr[i]);
                        bad = 1;
                        break;
                    }
                }
                double sig = hm_sigma(l, k);
                for (int c = 0; c < hm_ncomp(l); c++) t->W[c] = hm_mult(l, c) * t->M[c] / sig;
                sp->tgt[sp->ntgt++] = *t;
                sp->nterms++;
            }
            else { fprintf(stderr, "Error: unknown key '%s'\n", key); bad = 1; }
        }
        else { fprintf(stderr, "Error: unknown key '%s'\n", key); bad = 1; }
    }
    fclose(fp);

    if (in->nsp < 1 || in->nsp > MAXSP) { fprintf(stderr, "Error: num_species must be 1..%d\n", MAXSP); bad = 1; }
    for (int i = 0; i < in->nsp && !bad; i++) {
        Species *sp = &in->sp[i];
        if (sp->count <= 0) { fprintf(stderr, "Error: species%d_count must be > 0\n", i); bad = 1; }
        if (!sp->vT_set) {
            if (!sp->T_set) { fprintf(stderr, "Error: species%d needs _vT or _temperature\n", i); bad = 1; }
            else sp->vT = in->temp_conv ? sqrt(sp->temperature / sp->mass)
                                        : sqrt(2.0 * sp->temperature / sp->mass);
        }
        if (sp->vT <= 0) { fprintf(stderr, "Error: species%d thermal speed must be > 0\n", i); bad = 1; }
    }
    if (in->check_kmax < 0) in->check_kmax = 0;
    if (in->check_kmax > HM_KMAX) in->check_kmax = HM_KMAX;
    if (in->report[0] == '\0') snprintf(in->report, sizeof(in->report), "%.499s.report.txt", in->output);
    return bad ? -1 : 0;
}

/* ---------------------------------------------------------- sampling ---- */
/* r(s) = f(s)/f_M(s) */
static double ratio(const Species *sp, const double s[3])
{
    double s2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
    double r = 1.0, L[HM_KMAX + 1], P[HM_MAXC];
    for (int t = 0; t < sp->nterms; t++) {
        const Term *tm = &sp->term[t];
        hm_sonine_all(tm->l, tm->k, s2, L);
        hm_tensor(tm->l, s, s2, P);
        double dot = 0.0;
        for (int c = 0; c < hm_ncomp(tm->l); c++) dot += tm->W[c] * P[c];
        r += dot * L[tm->k];
    }
    return r;
}

static double grid_max_ratio(const Species *sp, double smax, int grid)
{
    double best = 1.0;
    for (int i = 0; i < grid; i++)
        for (int j = 0; j < grid; j++)
            for (int k = 0; k < grid; k++) {
                double s[3] = {-smax + 2 * smax * (i + 0.5) / grid, -smax + 2 * smax * (j + 0.5) / grid,
                               -smax + 2 * smax * (k + 0.5) / grid};
                if (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] > smax * smax) continue;
                double r = ratio(sp, s);
                if (r > best) best = r;
            }
    return best;
}

typedef struct {
    long   proposals, negative;
    double neg_mass;     /* Maxwellian-weighted integral of the clipped negative part */
    double C, accept;
    int    redraws;
} SampleStats;

/* draws sp->count dimensionless s vectors into out[3*count] */
static int sample_species(const Species *sp, const Input *in, double *out, SampleStats *st)
{
    const double sd = sqrt(0.5);       /* exp(-s^2) = normal with variance 1/2 per axis */
    double C = 1.2 * grid_max_ratio(sp, in->smax, in->grid);
    st->redraws = 0;
    for (;;) {
        long prop = 0, neg = 0;
        double negm = 0.0, rmax_seen = 0.0;
        int n = 0;
        while (n < sp->count) {
            double s[3] = {sd * rng_gauss(), sd * rng_gauss(), sd * rng_gauss()};
            prop++;
            if (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] > in->smax * in->smax) continue;
            double r = ratio(sp, s);
            if (r < 0) { neg++; negm -= r; }
            if (r > rmax_seen) rmax_seen = r;
            if (rng_uniform() * C < r) {
                out[3 * n] = s[0]; out[3 * n + 1] = s[1]; out[3 * n + 2] = s[2];
                n++;
            }
        }
        if (rmax_seen <= C) {
            st->proposals = prop; st->negative = neg; st->neg_mass = negm / prop;
            st->C = C; st->accept = (double)sp->count / prop;
            return 0;
        }
        /* the grid missed the true maximum: the accepted set is biased, redraw */
        st->redraws++;
        C = 1.2 * rmax_seen;
        if (st->redraws > 10) {
            fprintf(stderr, "Error: could not bound f/f_M (max seen %g); reduce the moments or smax\n",
                    rmax_seen);
            return -1;
        }
    }
}

/* symmetric 3x3 eigen-decomposition (cyclic Jacobi): A = V diag(e) V^T */
static void jacobi3(double A[3][3], double V[3][3], double e[3])
{
    double a[3][3];
    memcpy(a, A, sizeof(a));
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) V[i][j] = (i == j);
    for (int sweep = 0; sweep < 50; sweep++) {
        double off = fabs(a[0][1]) + fabs(a[0][2]) + fabs(a[1][2]);
        if (off < 1e-300) break;
        for (int p = 0; p < 2; p++) for (int q = p + 1; q < 3; q++) {
            if (fabs(a[p][q]) < 1e-300) continue;
            double th = 0.5 * atan2(2 * a[p][q], a[q][q] - a[p][p]);
            double c = cos(th), s = sin(th);
            for (int k = 0; k < 3; k++) {     /* columns */
                double akp = a[k][p], akq = a[k][q];
                a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
            }
            for (int k = 0; k < 3; k++) {     /* rows */
                double apk = a[p][k], aqk = a[q][k];
                a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
            }
            for (int k = 0; k < 3; k++) {
                double vkp = V[k][p], vkq = V[k][q];
                V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
            }
        }
    }
    for (int i = 0; i < 3; i++) e[i] = a[i][i];
}

/* B = V diag(f(e)) V^T */
static void mat_func(double A[3][3], double B[3][3], int inverse_sqrt)
{
    double V[3][3], e[3];
    jacobi3(A, V, e);
    for (int i = 0; i < 3; i++) e[i] = inverse_sqrt ? 1.0 / sqrt(e[i]) : sqrt(e[i]);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        B[i][j] = 0.0;
        for (int k = 0; k < 3; k++) B[i][j] += V[i][k] * e[k] * V[j][k];
    }
}

/* Exact mean (= 0), and second-moment tensor <s s> = M20 + I/2, by
 * s -> A (s - <s>), A = S*^{1/2} S^{-1/2}. This fixes the flow, the
 * temperature and the anisotropy M^20 exactly and leaves everything else
 * changed only at the level of the sampling noise. */
static void fix_low(const Species *sp, double *s, int n)
{
    double m[3] = {0, 0, 0};
    for (int i = 0; i < n; i++) for (int a = 0; a < 3; a++) m[a] += s[3 * i + a];
    for (int a = 0; a < 3; a++) m[a] /= n;
    double S[3][3] = {{0}};
    for (int i = 0; i < n; i++) {
        for (int a = 0; a < 3; a++) s[3 * i + a] -= m[a];
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) S[a][b] += s[3 * i + a] * s[3 * i + b];
    }
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) S[a][b] /= n;

    double T[3][3] = {{0.5, 0, 0}, {0, 0.5, 0}, {0, 0, 0.5}};
    for (int t = 0; t < sp->ntgt; t++) {
        if (sp->tgt[t].l == 2 && sp->tgt[t].k == 0) {
            for (int c = 0; c < 6; c++) {
                int i = hm_idx2[c][0], j = hm_idx2[c][1];
                T[i][j] += sp->tgt[t].M[c];
                if (i != j) T[j][i] += sp->tgt[t].M[c];
            }
        }
    }
    double Th[3][3], Sih[3][3], A[3][3];
    mat_func(T, Th, 0);
    mat_func(S, Sih, 1);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        A[i][j] = 0.0;
        for (int k = 0; k < 3; k++) A[i][j] += Th[i][k] * Sih[k][j];
    }
    for (int i = 0; i < n; i++) {
        double x[3] = {s[3 * i], s[3 * i + 1], s[3 * i + 2]};
        for (int a = 0; a < 3; a++) s[3 * i + a] = A[a][0] * x[0] + A[a][1] * x[1] + A[a][2] * x[2];
    }
}

/* ------------------------------------------------------- measurement ---- */
typedef struct {
    int    l, k;
    double meas[HM_MAXC], target[HM_MAXC], se[HM_MAXC];
    double maxz;
} Check;

static int checked(int l, int k) { return !((l == 0 && k <= 1) || (l == 1 && k == 0)); }

/* Moments in the random frame with the sample's own v_T -- the definition
 * md-sim uses with moment_frame=random. */
static int measure(const Species *sp, const double *v, int n, int kmax, Check *chk)
{
    double m[3] = {0, 0, 0}, w2 = 0.0;
    for (int i = 0; i < n; i++) for (int a = 0; a < 3; a++) m[a] += v[3 * i + a];
    for (int a = 0; a < 3; a++) m[a] /= n;
    for (int i = 0; i < n; i++) for (int a = 0; a < 3; a++) {
        double w = v[3 * i + a] - m[a];
        w2 += w * w;
    }
    double vT = sqrt(2.0 * (w2 / n) / 3.0);

    int nc = 0;
    for (int l = 0; l <= HM_LMAX; l++) for (int k = 0; k <= kmax; k++) {
        if (!checked(l, k)) continue;
        Check *c = &chk[nc++];
        memset(c, 0, sizeof(*c));
        c->l = l; c->k = k;
        for (int t = 0; t < sp->ntgt; t++)
            if (sp->tgt[t].l == l && sp->tgt[t].k == k)
                memcpy(c->target, sp->tgt[t].M, sizeof(c->target));
    }
    double sum[64][HM_MAXC], sum2[64][HM_MAXC];
    memset(sum, 0, sizeof(sum));
    memset(sum2, 0, sizeof(sum2));
    double L[HM_KMAX + 1], P[HM_MAXC];
    for (int i = 0; i < n; i++) {
        double s[3] = {(v[3 * i] - m[0]) / vT, (v[3 * i + 1] - m[1]) / vT, (v[3 * i + 2] - m[2]) / vT};
        double s2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
        for (int j = 0; j < nc; j++) {
            int l = chk[j].l, k = chk[j].k;
            hm_sonine_all(l, k, s2, L);
            hm_tensor(l, s, s2, P);
            for (int c = 0; c < hm_ncomp(l); c++) {
                double x = P[c] * L[k];
                sum[j][c] += x;
                sum2[j][c] += x * x;
            }
        }
    }
    for (int j = 0; j < nc; j++) {
        Check *c = &chk[j];
        c->maxz = 0.0;
        for (int q = 0; q < hm_ncomp(c->l); q++) {
            c->meas[q] = sum[j][q] / n;
            double var = sum2[j][q] / n - c->meas[q] * c->meas[q];
            c->se[q] = sqrt(var > 0 ? var / n : 0);
            double z = c->se[q] > 0 ? fabs(c->meas[q] - c->target[q]) / c->se[q] : 0.0;
            /* with fix_low_moments, M20 is exact: report z = 0 rather than 0/0 noise */
            if (z > c->maxz) c->maxz = z;
        }
    }
    return nc;
}

static void print_report(FILE *f, const Input *in, int isp, const SampleStats *st,
                         const Check *chk, int nc)
{
    const Species *sp = &in->sp[isp];
    fprintf(f, "species %d: N=%d  vT=%.10g  drift=(%g,%g,%g)\n", isp, sp->count, sp->vT,
            sp->drift[0], sp->drift[1], sp->drift[2]);
    fprintf(f, "  rejection: bound C=%.4f, acceptance %.3f, %ld proposals", st->C, st->accept,
            st->proposals);
    if (st->redraws) fprintf(f, ", %d redraw(s) after the bound was exceeded", st->redraws);
    fprintf(f, "\n");
    fprintf(f, "  negative region of the Grad expansion: %.3g of proposals, clipped mass %.3g%s\n",
            (double)st->negative / st->proposals, st->neg_mass,
            st->neg_mass > 1e-3 ? "   <-- realized moments will deviate from the target" : "");
    if (in->correct_iter > 0) {
        fprintf(f, "  expansion coefficients actually sampled (after bias correction):\n");
        for (int t = 0; t < sp->nterms; t++) {
            fprintf(f, "    M%d%d:", sp->term[t].l, sp->term[t].k);
            for (int q = 0; q < hm_ncomp(sp->term[t].l); q++)
                if (sp->term[t].M[q] != 0.0)
                    fprintf(f, " %s%s%+.5f", sp->term[t].l ? hm_label(sp->term[t].l, q) : "",
                            sp->term[t].l ? ":" : "", sp->term[t].M[q]);
            fprintf(f, "\n");
        }
    }
    fprintf(f, "  %-5s %-4s %15s %15s %12s %7s\n", "M", "comp", "target", "measured", "noise(1sd)", "z");
    for (int j = 0; j < nc; j++) {
        const Check *c = &chk[j];
        int any = 0;
        for (int q = 0; q < hm_ncomp(c->l); q++) any |= (c->target[q] != 0.0);
        for (int q = 0; q < hm_ncomp(c->l); q++) {
            double z = c->se[q] > 0 ? (c->meas[q] - c->target[q]) / c->se[q] : 0.0;
            /* print every component of targeted moments, and only the notable
             * components (|z| > 2) of untargeted ones, to keep the table short */
            if (!any && fabs(z) <= 2.0 && !(q == 0 && c->l == 0)) continue;
            fprintf(f, "  M%d%d   %-4s %+15.6e %+15.6e %12.3e %+7.2f\n", c->l, c->k,
                    c->l ? hm_label(c->l, q) : "-", c->target[q], c->meas[q], c->se[q], z);
        }
    }
    double worst = 0.0;
    for (int j = 0; j < nc; j++) if (chk[j].maxz > worst) worst = chk[j].maxz;
    fprintf(f, "  worst |z| over all %d checked moments (l<=3, k<=%d): %.2f\n", nc, in->check_kmax, worst);
    fprintf(f, "  (components not listed above are untargeted and within 2 noise units of 0)\n\n");
}

/* ------------------------------------------------- bias correction ---- */
/* Where the Grad expansion is negative the sampler clips it to zero, so the
 * realized moments are biased -- typically a few % of a large M30, plus
 * spurious M02 / M31 / ... The bias is a deterministic property of the
 * clipped distribution, so it can be iterated away: draw a large pilot
 * sample, and for every checked moment that misses its target by more than
 * 3 pilot noise units, shift the expansion coefficient by (target - measured).
 * The targets themselves are untouched; only the sampled expansion changes. */
static Term *find_or_add(Species *sp, int l, int k)
{
    for (int t = 0; t < sp->nterms; t++)
        if (sp->term[t].l == l && sp->term[t].k == k) return &sp->term[t];
    if (sp->nterms >= MAXTERMS) return NULL;
    Term *t = &sp->term[sp->nterms++];
    memset(t, 0, sizeof(*t));
    t->l = l; t->k = k;
    return t;
}

static int correct_species(Species *sp, const Input *in, int isp)
{
    if (in->correct_iter <= 0) return 0;
    Species pilot = *sp, best = *sp;
    pilot.count = (int)in->pilot;
    double *s = malloc(sizeof(double) * 3 * pilot.count);
    if (!s) return -1;
    Check chk[64];
    SampleStats st;
    double best_worst = INFINITY;
    for (int it = 0; it <= in->correct_iter; it++) {
        rng_seed(in->seed ^ (0xC0FFEEULL + 1000ULL * isp + it));
        if (sample_species(&pilot, in, s, &st) != 0) { free(s); return -1; }
        if (in->fix_low) fix_low(&pilot, s, pilot.count);
        int nc = measure(&pilot, s, pilot.count, in->check_kmax, chk);
        double worst = 0.0;
        for (int j = 0; j < nc; j++) {
            if (in->fix_low && chk[j].l == 2 && chk[j].k == 0) continue;   /* exact anyway */
            if (chk[j].maxz > worst) worst = chk[j].maxz;
        }
        printf("species %d pilot %d: N=%d, worst |z| = %.2f (in pilot noise units), clipped mass %.2g%s\n",
               isp, it, pilot.count, worst, st.neg_mass, it == 0 ? "  (uncorrected)" : "");
        fflush(stdout);
        if (worst < best_worst) {
            best_worst = worst;
            best.nterms = pilot.nterms;
            memcpy(best.term, pilot.term, sizeof(best.term));
        } else {
            printf("species %d: correction no longer improves -- keeping the best expansion so far.\n"
                   "           (the clipped region is too large for these moments; consider smaller "
                   "amplitudes)\n", isp);
            break;
        }
        if (worst <= 3.0 || it == in->correct_iter) break;
        for (int j = 0; j < nc; j++) {
            if (in->fix_low && chk[j].l == 2 && chk[j].k == 0) continue;
            if (chk[j].maxz <= 3.0) continue;
            Term *t = find_or_add(&pilot, chk[j].l, chk[j].k);
            if (!t) break;
            /* damped step: the response of the clipped distribution is not exactly 1 */
            for (int q = 0; q < hm_ncomp(chk[j].l); q++)
                t->M[q] += 0.8 * (chk[j].target[q] - chk[j].meas[q]);
            double tr[3];
            if (chk[j].l == 2) {             /* keep it traceless (noise in the measurement) */
                double m = (t->M[0] + t->M[1] + t->M[2]) / 3.0;
                for (int q = 0; q < 3; q++) t->M[q] -= m;
            } else if (chk[j].l == 3 && hm_traces(3, t->M, tr) == 3) {
                /* subtract the trace part: T_ijk -= (d_ij a_k + d_ik a_j + d_jk a_i)/5 with a = tr */
                for (int q = 0; q < 10; q++) {
                    int i = hm_idx3[q][0], j2 = hm_idx3[q][1], k = hm_idx3[q][2];
                    double corr = ((i == j2) ? tr[k] : 0) + ((i == k) ? tr[j2] : 0) + ((j2 == k) ? tr[i] : 0);
                    t->M[q] -= corr / 5.0;
                }
            }
            double sig = hm_sigma(t->l, t->k);
            for (int q = 0; q < hm_ncomp(t->l); q++) t->W[q] = hm_mult(t->l, q) * t->M[q] / sig;
        }
    }
    free(s);
    sp->nterms = best.nterms;
    memcpy(sp->term, best.term, sizeof(sp->term));
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <input file>\n", argv[0]);
        return 1;
    }
    Input in;
    if (read_input(argv[1], &in) != 0) return 1;

    int N = 0;
    for (int i = 0; i < in.nsp; i++) N += in.sp[i].count;
    for (int i = 0; i < in.nsp; i++)
        if (correct_species(&in.sp[i], &in, i) != 0) return 1;
    double *best = malloc(sizeof(double) * 3 * N);
    double *cur  = malloc(sizeof(double) * 3 * N);
    if (!best || !cur) { fprintf(stderr, "Error: allocation failed\n"); return 1; }

    static Check chk[MAXSP][64], best_chk[MAXSP][64];
    SampleStats st[MAXSP], best_st[MAXSP];
    int nc[MAXSP];
    double best_score = INFINITY;
    int best_try = -1;
    clock_t c0 = clock();

    for (int tr = 0; tr < in.tries; tr++) {
        rng_seed(in.seed + (uint64_t)tr);
        double score = 0.0;
        int off = 0;
        for (int i = 0; i < in.nsp; i++) {
            Species *sp = &in.sp[i];
            double *s = cur + 3 * off;
            if (sample_species(sp, &in, s, &st[i]) != 0) return 1;
            if (in.fix_low) fix_low(sp, s, sp->count);
            for (int p = 0; p < sp->count; p++)
                for (int a = 0; a < 3; a++) s[3 * p + a] = sp->vT * s[3 * p + a] + sp->drift[a];
            nc[i] = measure(sp, s, sp->count, in.check_kmax, chk[i]);
            for (int j = 0; j < nc[i]; j++) {
                /* M20 is exact by construction with fix_low: leave it out of the score */
                if (in.fix_low && chk[i][j].l == 2 && chk[i][j].k == 0) continue;
                if (chk[i][j].maxz > score) score = chk[i][j].maxz;
            }
            off += sp->count;
        }
        if (in.tries > 1) printf("try %d (seed %llu): worst |z| = %.2f\n", tr + 1,
                                 (unsigned long long)(in.seed + tr), score);
        if (score < best_score) {
            best_score = score;
            best_try = tr;
            memcpy(best, cur, sizeof(double) * 3 * N);
            memcpy(best_chk, chk, sizeof(chk));
            memcpy(best_st, st, sizeof(st));
        }
    }
    double secs = (double)(clock() - c0) / CLOCKS_PER_SEC;

    FILE *fo = fopen(in.output, "w");
    if (!fo) { fprintf(stderr, "Error: cannot write '%s'\n", in.output); return 1; }
    for (int i = 0; i < N; i++)
        fprintf(fo, "%d,%25.10E,%25.10E,%25.10E\n", i + 1, best[3 * i], best[3 * i + 1], best[3 * i + 2]);
    fclose(fo);

    FILE *fr = fopen(in.report, "w");
    FILE *outs[2] = {stdout, fr};
    for (int o = 0; o < 2; o++) {
        FILE *f = outs[o];
        if (!f) continue;
        fprintf(f, "vel_dist: input %s -> %s\n", argv[1], in.output);
        fprintf(f, "seed %llu (best of %d tries: seed %llu), smax=%g, grid=%d, fix_low_moments=%s, "
                   "correct_iter=%d, %.2f s\n\n", (unsigned long long)in.seed, in.tries,
                (unsigned long long)(in.seed + best_try), in.smax, in.grid, in.fix_low ? "on" : "off",
                in.correct_iter, secs);
        fprintf(f, "Moments below are M^lk = <P^l(s) L_k(s^2)> in the random frame (s = (v-V)/vT, vT from\n"
                   "the sample's own temperature) -- md-sim's moment_frame=random definition.\n"
                   "z = (measured - target) / sampling noise.\n\n");
        for (int i = 0; i < in.nsp; i++) print_report(f, &in, i, &best_st[i], best_chk[i], nc[i]);
        fprintf(f, "Load in md-sim with init_mode=fortran_dump, fortran_vel_file=%s and species<k>_count\n"
                   "in the same order; ids 1..%d.\n", in.output, N);
    }
    if (fr) fclose(fr);
    free(best);
    free(cur);
    return 0;
}
