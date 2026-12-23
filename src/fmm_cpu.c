/* CPU reference FMM (milestone M2): uniform octree, free space or periodic
 * with the Ewald convention. Clarity over speed: this is the version the GPU
 * code (M3) is compared against element by element. See include/fmm.h and
 * docs/FMM.txt.
 *
 * Box frame: periodic -> positions wrapped into [0, L); free -> shifted to
 * the bounding cube. Level l has 2^l cells per side (side h_l = L / 2^l),
 * cell index (ix * n + iy) * n + iz. Leaves are at level f->lev.
 *
 * Interaction list of cell t at level l >= 1 (child parity ct): offsets
 *   o = 2 po + cs - ct,  po in [-ws, ws]^3 (parent neighbours), cs in {0,1}^3,
 * with max|o_a| > ws. Periodic: the source is cell (t + o) mod n, seen at its
 * image t + o (displacement -o h_l exactly). This covers, over all levels plus
 * P2P at the leaves (|o_a| <= ws), exactly the box and its images with
 * max|n_a| <= ws -- the "near block" that fmm_lattice.c subtracts.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "fmm.h"
#include "force_core.h"

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int fmm_init(FmmCtx *f, int n, int p, int ws, int periodic, double L, int leaf_level, int leaf_target)
{
    return fmm_init_box(f, n, p, ws, periodic, L, 1, leaf_level, leaf_target);
}

int fmm_init_box(FmmCtx *f, int n, int p, int ws, int periodic, double L, int K, int leaf_level, int leaf_target)
{
    memset(f, 0, sizeof(*f));
    if (p < 0 || p > 30 || ws < 1 || ws > 3 || K < 1 || (K > 1 && !periodic)) return -1;
    f->p = p; f->ws = ws; f->periodic = periodic; f->L = L; f->n = n;
    f->K = K; f->Lz = L * K;   /* md-sim-84 */
    if (leaf_target <= 0) leaf_target = 64;
    if (leaf_level < 0) {     /* auto: ~leaf_target particles per leaf (md-sim-84: per root) */
        int lev = 0;
        while (lev < 8 && (double)n / K / pow(8.0, lev + 1) >= leaf_target / sqrt(8.0)) lev++;
        leaf_level = lev;
    }
    f->lev = leaf_level;
    f->lev_off = malloc(sizeof(int) * (f->lev + 2));
    int tot = 0;
    for (int l = 0; l <= f->lev; l++) { f->lev_off[l] = tot; tot += K * (1 << (3 * l)); }
    f->lev_off[f->lev + 1] = tot;
    f->nc_total = tot;
    size_t nc = FMM_NC(p);
    f->M = malloc(sizeof(fmm_c) * nc * tot);
    f->Lc = malloc(sizeof(fmm_c) * nc * tot);
    int nleaf = K * (1 << (3 * f->lev));
    f->order = malloc(sizeof(int) * n);
    f->pleaf = malloc(sizeof(int) * n);
    f->leaf_start = malloc(sizeof(int) * (nleaf + 1));
    f->u = malloc(sizeof(double) * 3 * n);
    f->phi = malloc(sizeof(double) * n);
    f->grad = malloc(sizeof(double) * 3 * n);
    f->fnear = malloc(sizeof(double) * 3 * n);
    if (!f->fnear || !f->M || !f->Lc || !f->order || !f->pleaf || !f->leaf_start || !f->u || !f->phi || !f->grad) { fmm_free(f); return -1; }
    if (periodic) {
        f->T = malloc(sizeof(fmm_c) * FMM_NC(2 * p) * K);
        if (!f->T) { fmm_free(f); return -1; }
        if (K == 1) {
            if (fmm_lattice_tensor(2 * p, ws, L, 0.0, f->T, &f->xi)) { fmm_free(f); return -1; }
        } else {
            int bad = 0;
            #pragma omp parallel for schedule(dynamic, 1) reduction(+:bad)
            for (int d = 0; d < K; d++)
                bad += fmm_lattice_tensor_box(2 * p, ws, L, K, d, 0.0, f->T + (size_t)d * FMM_NC(2 * p), d == 0 ? &f->xi : NULL) != 0;
            if (bad) { fmm_free(f); return -1; }
        }
    }
    return 0;
}

void fmm_free(FmmCtx *f)
{
    free(f->lev_off); free(f->M); free(f->Lc); free(f->order); free(f->pleaf); free(f->leaf_start);
    free(f->u); free(f->phi); free(f->grad); free(f->fnear); free(f->T);
    memset(f, 0, sizeof(*f));
}

/* ---- adapters with the compute_forces_cpu signature (md_sim, backend=cpu) ---- */
static FmmCtx *g_active = NULL;
void fmm_set_active(FmmCtx *f) { g_active = f; }
void compute_forces_fmm(ParticleSystem *ps, Vec3 *force, double box_length, double rmin2, double rmax2, double gamma)
{
    (void)box_length; (void)rmax2;
    fmm_compute(g_active, ps, force, rmin2, gamma, NULL);
}
double compute_potential_energy_fmm(ParticleSystem *ps, double box_length, double rmin2, double rmax2, double gamma)
{
    (void)box_length; (void)rmax2;
    Vec3 *tmp = malloc(sizeof(Vec3) * ps->n);
    double pe = 0.0;
    fmm_compute(g_active, ps, tmp, rmin2, gamma, &pe);
    free(tmp);
    return pe;
}

static inline int wrapi(int i, int n) { i %= n; return i < 0 ? i + n : i; }

void fmm_compute(FmmCtx *f, const ParticleSystem *ps, Vec3 *force, double rmin2, double gamma, double *pe)
{
    double t0 = now();
    const int n = ps->n, p = f->p, ws = f->ws, lev = f->lev, nc = FMM_NC(p);
    const int K = f->K > 0 ? f->K : 1;                       /* md-sim-84: K roots along z */
    const int nside = 1 << lev, nsz = K * nside, nleaf = nside * nside * nsz;
    double L = f->L, org[3] = { 0, 0, 0 };
    if (!f->periodic) {   /* bounding cube */
        double lo[3] = { INFINITY, INFINITY, INFINITY }, hi[3] = { -INFINITY, -INFINITY, -INFINITY };
        for (int i = 0; i < n; i++) {
            double x[3] = { ps->pos[i].x, ps->pos[i].y, ps->pos[i].z };
            for (int a = 0; a < 3; a++) { lo[a] = fmin(lo[a], x[a]); hi[a] = fmax(hi[a], x[a]); }
        }
        L = fmax(hi[0] - lo[0], fmax(hi[1] - lo[1], hi[2] - lo[2]));
        L = L * (1.0 + 1e-9) + 1e-300;
        for (int a = 0; a < 3; a++) org[a] = 0.5 * (lo[a] + hi[a]) - 0.5 * L;
        f->L = L;
    }
    const double hleaf = L / nside, Lz = f->periodic ? f->Lz : L;
    const double Lw[3] = { L, L, Lz };
    /* leaf of each particle, counting sort */
    int *cnt = calloc(nleaf + 1, sizeof(int));
    double *ub = malloc(sizeof(double) * 3 * n);
    for (int i = 0; i < n; i++) {
        double x[3] = { ps->pos[i].x - org[0], ps->pos[i].y - org[1], ps->pos[i].z - org[2] };
        int c[3];
        for (int a = 0; a < 3; a++) {
            if (f->periodic) { x[a] -= Lw[a] * floor(x[a] / Lw[a]); if (x[a] >= Lw[a]) x[a] -= Lw[a]; }
            c[a] = (int)(x[a] / hleaf);
            if (c[a] >= (a < 2 ? nside : nsz)) c[a] = (a < 2 ? nside : nsz) - 1;
            if (c[a] < 0) c[a] = 0;
            ub[3 * i + a] = x[a];
        }
        f->pleaf[i] = (c[0] * nside + c[1]) * nsz + c[2];
        cnt[f->pleaf[i] + 1]++;
    }
    for (int c = 0; c < nleaf; c++) cnt[c + 1] += cnt[c];
    memcpy(f->leaf_start, cnt, sizeof(int) * (nleaf + 1));
    for (int i = 0; i < n; i++) {
        int k = cnt[f->pleaf[i]]++;
        f->order[k] = i;
        for (int a = 0; a < 3; a++) f->u[3 * k + a] = ub[3 * i + a];
    }
    free(cnt); free(ub);
    memset(f->M, 0, sizeof(fmm_c) * nc * f->nc_total);
    memset(f->Lc, 0, sizeof(fmm_c) * nc * f->nc_total);

    /* ---- upward: P2M, M2M ---- */
    #pragma omp parallel
    {
        fmm_c *W = malloc(sizeof(fmm_c) * FMM_NC(p + 1));
        #pragma omp for schedule(dynamic, 8)
        for (int c = 0; c < nleaf; c++) {
            int ix = c / (nside * nsz), iy = (c / nsz) % nside, iz = c % nsz;
            double cc[3] = { (ix + 0.5) * hleaf, (iy + 0.5) * hleaf, (iz + 0.5) * hleaf };
            fmm_c *M = f->M + (size_t)(f->lev_off[lev] + c) * nc;
            for (int k = f->leaf_start[c]; k < f->leaf_start[c + 1]; k++) {
                const double *x = f->u + 3 * k;
                fmm_p2m(ps->charge[f->order[k]], x[0] - cc[0], x[1] - cc[1], x[2] - cc[2], p, M, W);
            }
        }
        for (int l = lev - 1; l >= 0; l--) {
            int nl = 1 << l, nlz = K * nl;
            double hc = L / (2 * nl);          /* child side */
            #pragma omp for schedule(dynamic, 8)
            for (int c = 0; c < nl * nl * nlz; c++) {
                int ix = c / (nl * nlz), iy = (c / nlz) % nl, iz = c % nlz;
                fmm_c *Mp = f->M + (size_t)(f->lev_off[l] + c) * nc;
                for (int b = 0; b < 8; b++) {
                    int bx = (b >> 2) & 1, by = (b >> 1) & 1, bz = b & 1, n2 = 2 * nl, n2z = 2 * nlz;
                    int cc = ((2 * ix + bx) * n2 + (2 * iy + by)) * n2z + (2 * iz + bz);
                    fmm_m2m(f->M + (size_t)(f->lev_off[l + 1] + cc) * nc,
                            (bx - 0.5) * hc, (by - 0.5) * hc, (bz - 0.5) * hc, p, Mp, W);
                }
            }
        }
        free(W);
    }
    double t1 = now();

    /* ---- root: periodic far field ---- */
    if (f->periodic) {
        if (K == 1) fmm_m2l_table(f->M, f->T, p, f->Lc);
        else   /* md-sim-84: root s -> root t through T_{(t - s) mod K} */
            for (int t = 0; t < K; t++)
                for (int sr = 0; sr < K; sr++)
                    fmm_m2l_table(f->M + (size_t)sr * nc, f->T + (size_t)((t - sr + K) % K) * FMM_NC(2 * p), p,
                                  f->Lc + (size_t)t * nc);
    }

    /* ---- downward: L2L + M2L per level ---- */
    for (int l = 1; l <= lev; l++) {
        int nl = 1 << l, np = nl / 2, nlz = K * nl, npz = K * np;
        double h = L / nl;
        #pragma omp parallel
        {
            fmm_c *W = malloc(sizeof(fmm_c) * FMM_NC(2 * p));
            #pragma omp for schedule(dynamic, 8)
            for (int c = 0; c < nl * nl * nlz; c++) {
                int t[3] = { c / (nl * nlz), (c / nlz) % nl, c % nlz };
                fmm_c *Lt = f->Lc + (size_t)(f->lev_off[l] + c) * nc;
                int pc = ((t[0] / 2) * np + t[1] / 2) * npz + t[2] / 2;
                fmm_l2l(f->Lc + (size_t)(f->lev_off[l - 1] + pc) * nc,
                        ((t[0] & 1) - 0.5) * h, ((t[1] & 1) - 0.5) * h, ((t[2] & 1) - 0.5) * h, p, Lt, W);
                for (int px = -ws; px <= ws; px++) for (int py = -ws; py <= ws; py++) for (int pz = -ws; pz <= ws; pz++)
                    for (int b = 0; b < 8; b++) {
                        int o[3] = { 2 * px + ((b >> 2) & 1) - (t[0] & 1), 2 * py + ((b >> 1) & 1) - (t[1] & 1),
                                     2 * pz + (b & 1) - (t[2] & 1) };
                        if (abs(o[0]) <= ws && abs(o[1]) <= ws && abs(o[2]) <= ws) continue;
                        int s[3], out = 0;
                        for (int a = 0; a < 3; a++) {
                            const int na = a < 2 ? nl : nlz;
                            s[a] = t[a] + o[a];
                            if (f->periodic) s[a] = wrapi(s[a], na);
                            else if (s[a] < 0 || s[a] >= na) out = 1;
                        }
                        if (out) continue;
                        int sc = (s[0] * nl + s[1]) * nlz + s[2];
                        fmm_m2l(f->M + (size_t)(f->lev_off[l] + sc) * nc, -o[0] * h, -o[1] * h, -o[2] * h, p, Lt, W);
                    }
            }
            free(W);
        }
    }
    double t2 = now();

    /* ---- L2P (+ periodic background) ---- */
    /* md-sim-84: each particle is measured from the centre of its own root (z centre (r + 1/2) L,
     * r = leaf z index / nside); with K = 1 that is the box centre, as before */
    double V = L * L * Lz, Q = 0, D[3] = { 0, 0, 0 }, S2 = 0, half = 0.5 * L;
    if (f->periodic)
        for (int c = 0; c < nleaf; c++) {
            const double hz = ((c % nsz) / nside + 0.5) * L;
            for (int k = f->leaf_start[c]; k < f->leaf_start[c + 1]; k++) {
                double q = ps->charge[f->order[k]], x[3] = { f->u[3 * k] - half, f->u[3 * k + 1] - half, f->u[3 * k + 2] - hz };
                Q += q; S2 += q * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                for (int a = 0; a < 3; a++) D[a] += q * x[a];
            }
        }
    #pragma omp parallel
    {
        fmm_c *W = malloc(sizeof(fmm_c) * FMM_NC(p + 1));
        #pragma omp for schedule(dynamic, 8)
        for (int c = 0; c < nleaf; c++) {
            int ix = c / (nside * nsz), iy = (c / nsz) % nside, iz = c % nsz;
            double cc[3] = { (ix + 0.5) * hleaf, (iy + 0.5) * hleaf, (iz + 0.5) * hleaf };
            const fmm_c *Lt = f->Lc + (size_t)(f->lev_off[lev] + c) * nc;
            for (int k = f->leaf_start[c]; k < f->leaf_start[c + 1]; k++) {
                const double *x = f->u + 3 * k;
                fmm_l2p(Lt, x[0] - cc[0], x[1] - cc[1], x[2] - cc[2], p, &f->phi[k], &f->grad[3 * k], W);
                if (f->periodic) {
                    double y[3] = { x[0] - half, x[1] - half, x[2] - (iz / nside + 0.5) * L }, cb = 2.0 * M_PI / (3.0 * V);
                    f->phi[k] += cb * (Q * (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]) - 2.0 * (y[0] * D[0] + y[1] * D[1] + y[2] * D[2]) + S2);
                    for (int a = 0; a < 3; a++) f->grad[3 * k + a] += 2.0 * cb * (Q * y[a] - D[a]);
                }
            }
        }
        free(W);
    }
    double t3 = now();

    /* ---- P2P with the soft core, near block of each leaf ---- */
    double epair = 0.0;
    memset(f->fnear, 0, sizeof(double) * 3 * n);
    #pragma omp parallel for schedule(dynamic, 4) reduction(+:epair)
    for (int c = 0; c < nleaf; c++) {
        int t[3] = { c / (nside * nsz), (c / nsz) % nside, c % nsz };
        for (int ox = -ws; ox <= ws; ox++) for (int oy = -ws; oy <= ws; oy++) for (int oz = -ws; oz <= ws; oz++) {
            int o[3] = { ox, oy, oz }, s[3], out = 0;
            double sh[3];
            for (int a = 0; a < 3; a++) {
                const int na = a < 2 ? nside : nsz;
                s[a] = t[a] + o[a];
                if (f->periodic) s[a] = wrapi(s[a], na);
                else if (s[a] < 0 || s[a] >= na) out = 1;
                sh[a] = (t[a] + o[a] - s[a]) * hleaf;      /* image shift, multiple of L (z: of K L) */
            }
            if (out) continue;
            int sc = (s[0] * nside + s[1]) * nsz + s[2];
            int self = !ox && !oy && !oz;
            for (int i = f->leaf_start[c]; i < f->leaf_start[c + 1]; i++) {
                const double *xi = f->u + 3 * i;
                double qi = ps->charge[f->order[i]], fx = 0, fy = 0, fz = 0, ep = 0;
                for (int j = f->leaf_start[sc]; j < f->leaf_start[sc + 1]; j++) {
                    if (self && j == i) continue;
                    const double *xj = f->u + 3 * j;
                    double dx = xi[0] - xj[0] - sh[0], dy = xi[1] - xj[1] - sh[1], dz = xi[2] - xj[2] - sh[2];
                    double r2 = dx * dx + dy * dy + dz * dz, coeff = gamma * qi * ps->charge[f->order[j]];
                    double ff = md_softcore_factor(r2, rmin2, coeff);
                    fx += ff * dx; fy += ff * dy; fz += ff * dz;
                    if (pe) ep += md_softcore_potential(r2, rmin2, coeff, 0.0);
                }
                f->fnear[3 * i] += fx; f->fnear[3 * i + 1] += fy; f->fnear[3 * i + 2] += fz;
                epair += 0.5 * ep;
            }
        }
    }
    double t4 = now();
    double efar = 0.0;
    for (int k = 0; k < n; k++) {
        int i = f->order[k];
        double g = gamma * ps->charge[i];
        force[i].x = f->fnear[3 * k] - g * f->grad[3 * k];
        force[i].y = f->fnear[3 * k + 1] - g * f->grad[3 * k + 1];
        force[i].z = f->fnear[3 * k + 2] - g * f->grad[3 * k + 2];
        efar += 0.5 * g * f->phi[k];
    }
    if (pe) *pe = efar + epair;
    f->t_up = t1 - t0; f->t_m2l = t2 - t1; f->t_down = t3 - t2; f->t_p2p = t4 - t3; f->t_total = now() - t0;
}
