#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ewald.h"
#include "force_core.h"   /* md_ewald_real_factor/potential, shared with the GPU solver */

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ------------------------------------------------------------------ setup */

/* particles per real-space neighbourhood (27 cells, or everything) */
static double real_pairs_per_particle(int n, double L, double Lz, double rc)
{
    int nc = (int)floor(L / rc), ncz = (int)floor(Lz / rc);
    if (nc < 3) return n;
    double cell = L / nc, cz = Lz / ncz;
    return 27.0 * cell * cell * cz * n / (L * L * Lz);
}

/* md-sim-84: |k|^2 for indices (a, b, c); the cubic expression is kept as it was */
static inline double k2_of(int cubic, double u, double uz, int a, int b, int c)
{
    if (cubic) return u * u * (double)(a * a + b * b + c * c);
    return u * u * (double)(a * a + b * b) + uz * uz * (double)(c * c);
}

static int count_halfspace_k(int nmax, int nmaxz, int cubic, double L, double Lz, double kmax)
{
    int nk = 0;
    double k2max = kmax * kmax, u = 2.0 * M_PI / L, uz = 2.0 * M_PI / Lz;
    for (int a = 0; a <= nmax; a++)
        for (int b = -nmax; b <= nmax; b++)
            for (int c = -nmaxz; c <= nmaxz; c++) {
                if (a == 0 && (b < 0 || (b == 0 && c <= 0))) continue;
                double k2 = k2_of(cubic, u, uz, a, b, c);
                if (k2 <= k2max) nk++;
            }
    return nk;
}

int ewald_init(EwaldCtx *e, int n, double L, double tol,
               double alpha_in, double rc_in, int nmax_in, const double *charge)
{
    return ewald_init_box(e, n, L, md_box_lz(L), tol, alpha_in, rc_in, nmax_in, charge);
}

int ewald_init_box(EwaldCtx *e, int n, double L, double Lz, double tol,
                   double alpha_in, double rc_in, int nmax_in, const double *charge)
{
    memset(e, 0, sizeof(*e));
    const int cubic = (Lz == L);   /* md-sim-84: cubic runs take exactly the old arithmetic */
    e->n = n;
    e->L = L;
    e->Lz = Lz;
    e->V = cubic ? L * L * L : L * L * Lz;
    e->tol = (tol > 0.0) ? tol : 1e-6;
    double s = sqrt(-log(e->tol));          /* erfc(s) ~ exp(-s^2) ~ tol */

    /* real-space cutoff: given, or the cheapest one by a simple cost model
     * (pairs evaluated in real space + k vectors x particles, equal weight) */
    double rc = rc_in;
    if (rc <= 0.0 && alpha_in > 0.0) rc = s / alpha_in;
    if (rc <= 0.0) {
        double best = INFINITY;
        double lo = fmin(2.0, 0.5 * L), hi = 0.5 * L;
        for (int i = 0; i <= 200; i++) {
            double r = lo + (hi - lo) * i / 200.0;
            double a = s / r, km = 2.0 * s * a;
            double nkh = (2.0 * M_PI / 3.0) * pow(km * L / (2.0 * M_PI), 3) * (Lz / L);
            double cost = real_pairs_per_particle(n, L, Lz, r) + 2.0 * nkh;
            if (cost < best) { best = cost; rc = r; }
        }
    }
    if (rc > 0.5 * L) {
        fprintf(stderr, "Note: Ewald real-space cutoff %.4f > L/2, reduced to L/2 = %.4f\n", rc, 0.5 * L);
        rc = 0.5 * L;
    }
    e->rc = rc;
    e->rc2 = rc * rc;
    e->alpha = (alpha_in > 0.0) ? alpha_in : s / rc;
    e->kmax = 2.0 * s * e->alpha;
    e->nmax = (nmax_in > 0) ? nmax_in : (int)ceil(e->kmax * L / (2.0 * M_PI));
    if (nmax_in > 0) e->kmax = 2.0 * M_PI * nmax_in / L;
    e->nmaxz = cubic ? e->nmax : (int)ceil(e->kmax * Lz / (2.0 * M_PI));

    /* k vectors, half space */
    e->nk = count_halfspace_k(e->nmax, e->nmaxz, cubic, L, Lz, e->kmax);
    e->kx = malloc(sizeof(double) * e->nk);
    e->ky = malloc(sizeof(double) * e->nk);
    e->kz = malloc(sizeof(double) * e->nk);
    e->mx = malloc(sizeof(int) * e->nk);
    e->my = malloc(sizeof(int) * e->nk);
    e->mz = malloc(sizeof(int) * e->nk);
    e->kfac = malloc(sizeof(double) * e->nk);
    int nm = 2 * e->nmax + 1, nmz = 2 * e->nmaxz + 1;
    size_t tab = (size_t)n * nm, tabz = (size_t)n * nmz;
    e->cx = malloc(sizeof(double) * tab); e->sx = malloc(sizeof(double) * tab);
    e->cy = malloc(sizeof(double) * tab); e->sy = malloc(sizeof(double) * tab);
    e->cz = malloc(sizeof(double) * tabz); e->sz = malloc(sizeof(double) * tabz);
    e->ncell = (int)floor(L / rc);
    if (e->ncell < 3) e->ncell = 0;
    e->ncz = e->ncell ? (cubic ? e->ncell : (int)floor(Lz / rc)) : 0;
    e->head = malloc(sizeof(int) * (e->ncell ? (size_t)e->ncell * e->ncell * e->ncz : 1));
    e->next = malloc(sizeof(int) * n);
    if (!e->kx || !e->ky || !e->kz || !e->mx || !e->my || !e->mz || !e->kfac || !e->cx || !e->sx
        || !e->cy || !e->sy || !e->cz || !e->sz || !e->head || !e->next) {
        fprintf(stderr, "Error: Ewald allocation failed (nk=%d, nmax=%d, n=%d)\n", e->nk, e->nmax, n);
        ewald_free(e);
        return -1;
    }
    double u = 2.0 * M_PI / L, uz = cubic ? u : 2.0 * M_PI / Lz, k2max = e->kmax * e->kmax;
    int idx = 0;
    for (int a = 0; a <= e->nmax; a++)
        for (int b = -e->nmax; b <= e->nmax; b++)
            for (int c = -e->nmaxz; c <= e->nmaxz; c++) {
                if (a == 0 && (b < 0 || (b == 0 && c <= 0))) continue;
                double k2 = k2_of(cubic, u, uz, a, b, c);
                if (k2 > k2max) continue;
                e->mx[idx] = a; e->my[idx] = b; e->mz[idx] = c;
                e->kx[idx] = u * a; e->ky[idx] = u * b; e->kz[idx] = uz * c;
                /* 4 pi/V * exp(-k^2/4a^2)/k^2, times 2 for the -k partner */
                e->kfac[idx] = 2.0 * 4.0 * M_PI / e->V * exp(-k2 / (4.0 * e->alpha * e->alpha)) / k2;
                idx++;
            }

    /* error estimates (Kolafa & Perram 1992, as used by LAMMPS) */
    double q2 = 0.0;
    for (int i = 0; i < n; i++) q2 += charge ? charge[i] * charge[i] : 1.0;
    e->err_real = 2.0 * q2 * exp(-e->alpha * e->alpha * rc * rc) / sqrt((double)n * rc * e->V);
    e->err_k = 2.0 * q2 * e->alpha / L * sqrt(1.0 / (M_PI * e->nmax * (double)n))
             * exp(-M_PI * M_PI * e->nmax * e->nmax / (e->alpha * e->alpha * L * L));
    return 0;
}

void ewald_set_kappa(EwaldCtx *e, double kappa)
{
    e->kappa = kappa > 0.0 ? kappa : 0.0;
    const double a = e->alpha, k2y = e->kappa * e->kappa;
    for (int k = 0; k < e->nk; k++) {
        const double k2 = e->kx[k] * e->kx[k] + e->ky[k] * e->ky[k] + e->kz[k] * e->kz[k];
        e->kfac[k] = 2.0 * 4.0 * M_PI / e->V * exp(-(k2 + k2y) / (4.0 * a * a)) / (k2 + k2y);
    }
}

void ewald_free(EwaldCtx *e)
{
    free(e->kx); free(e->ky); free(e->kz);
    free(e->mx); free(e->my); free(e->mz); free(e->kfac);
    free(e->cx); free(e->sx); free(e->cy); free(e->sy); free(e->cz); free(e->sz);
    free(e->head); free(e->next);
    memset(e, 0, sizeof(*e));
}

void ewald_report(const EwaldCtx *e, FILE *fp, double gamma)
{
    if (e->kappa > 0.0)
        fprintf(fp, "Ewald for the Yukawa pair exp(-kappa r)/r, kappa = %.6g (Salin-Caillol split; error estimates of Coulomb, an upper bound)\n", e->kappa);
    fprintf(fp, "Ewald: alpha=%.6g  rc=%.6g (%s)  kmax=%.6g  nmax=%d  k-vectors(half)=%d  tol=%.1e\n",
            e->alpha, e->rc, e->ncell ? "cell list" : "all pairs, minimum image",
            e->kmax, e->nmax, e->nk, e->tol);
    if (e->Lz != e->L)   /* md-sim-84 */
        fprintf(fp, "       box %.6g x %.6g x %.6g (box_aspect %.0f): nmax_z=%d, %d real-space cells along z\n",
                e->L, e->L, e->Lz, e->Lz / e->L, e->nmaxz, e->ncz);
    fprintf(fp, "       estimated RMS force error (Kolafa-Perram%s): real %.2e, k-space %.2e\n",
            e->Lz != e->L ? ", cubic formula with L_x" : "", gamma * e->err_real, gamma * e->err_k);
}

/* ---------------------------------------------------------------- compute */

static double wrap01(double x, double L)
{
    double y = x - L * floor(x / L);
    return (y >= L) ? 0.0 : y;
}

/* md-sim-47: when non-NULL, ewald_compute also accumulates the virial tensor
 * W_ab = sum_pairs r_a F_b (xx, yy, zz, xy, xz, yz) of the real-space and
 * k-space parts here (ewald_virial adds the background term) */
static double *g_vir = NULL;

void ewald_compute(EwaldCtx *e, const ParticleSystem *ps, Vec3 *force,
                   double rmin2, double gamma, double *pe)
{
    const int n = ps->n;
    const double L = e->L, Lz = e->Lz, a = e->alpha, rc2 = e->rc2, ky = e->kappa;
    double e_real = 0.0, e_k = 0.0, e_sc = 0.0;

    for (int i = 0; i < n; i++) force[i].x = force[i].y = force[i].z = 0.0;

    /* ---- real space: erfc part + soft-core correction ---------------- */
    /* Cell-list branch: each particle loops over its full neighbourhood (no
     * Newton's third law) -- the structure a GPU version will use; every pair
     * is seen twice, so the energy carries a factor 1/2. Small boxes (fewer
     * than 3 cells per axis) use a plain i<j loop with Newton's third law. */
#define PAIR_BODY(i, j)                                                        \
    {                                                                          \
        double dx = ps->pos[i].x - ps->pos[j].x;                               \
        double dy = ps->pos[i].y - ps->pos[j].y;                               \
        double dz = ps->pos[i].z - ps->pos[j].z;                               \
        dx -= L * round(dx / L); dy -= L * round(dy / L); dz -= Lz * round(dz / Lz); \
        double r2 = dx * dx + dy * dy + dz * dz;                               \
        if (r2 < rc2 && r2 > 0.0) {                                            \
            double c = gamma * ps->charge[i] * ps->charge[j];                  \
            double f = ky > 0.0 ? md_yukawa_ewald_real_factor(r2, rmin2, a, ky, c) \
                                : md_ewald_real_factor(r2, rmin2, a, c);       \
            double u = ky > 0.0 ? md_yukawa_ewald_real_potential(r2, rmin2, a, ky, c) \
                                : md_ewald_real_potential(r2, rmin2, a, c);    \
            force[i].x += f * dx; force[i].y += f * dy; force[i].z += f * dz;  \
            if (NEWTON) {                                                      \
                force[j].x -= f * dx; force[j].y -= f * dy; force[j].z -= f * dz; \
                e_real += u;                                                   \
            } else {                                                           \
                e_real += 0.5 * u;                                             \
            }                                                                  \
            if (g_vir) {                                                       \
                double h = NEWTON ? f : 0.5 * f;                               \
                g_vir[0] += h * dx * dx; g_vir[1] += h * dy * dy; g_vir[2] += h * dz * dz; \
                g_vir[3] += h * dx * dy; g_vir[4] += h * dx * dz; g_vir[5] += h * dy * dz; \
            }                                                                  \
        }                                                                      \
    }

    if (e->ncell == 0) {
        /* small box: plain pair loop with Newton's third law */
#define NEWTON 1
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                PAIR_BODY(i, j)
#undef NEWTON
    } else {
#define NEWTON 0
        const int nc = e->ncell, ncz = e->ncz, nc3 = nc * nc * ncz;
        const double cs = L / nc, csz = Lz / ncz;
        for (int c = 0; c < nc3; c++) e->head[c] = -1;
        int *cell = malloc(sizeof(int) * n);
        for (int i = 0; i < n; i++) {
            int ix = (int)(wrap01(ps->pos[i].x, L) / cs); if (ix >= nc) ix = nc - 1;
            int iy = (int)(wrap01(ps->pos[i].y, L) / cs); if (iy >= nc) iy = nc - 1;
            int iz = (int)(wrap01(ps->pos[i].z, Lz) / csz); if (iz >= ncz) iz = ncz - 1;
            int c = (ix * nc + iy) * ncz + iz;
            cell[i] = c;
            e->next[i] = e->head[c];
            e->head[c] = i;
        }
        for (int i = 0; i < n; i++) {
            int c = cell[i];
            int ix = c / (nc * ncz), iy = (c / ncz) % nc, iz = c % ncz;
            for (int ddx = -1; ddx <= 1; ddx++)
                for (int ddy = -1; ddy <= 1; ddy++)
                    for (int ddz = -1; ddz <= 1; ddz++) {
                        int jx = (ix + ddx + nc) % nc, jy = (iy + ddy + nc) % nc, jz = (iz + ddz + ncz) % ncz;
                        for (int j = e->head[(jx * nc + jy) * ncz + jz]; j >= 0; j = e->next[j])
                            if (j != i) PAIR_BODY(i, j)
                    }
        }
        free(cell);
#undef NEWTON
    }
#undef PAIR_BODY

    /* ---- k space ------------------------------------------------------ */
    const int nmax = e->nmax, nm = 2 * nmax + 1, nmaxz = e->nmaxz, nmz = 2 * nmaxz + 1;   /* md-sim-84: z own size */
    const double u = 2.0 * M_PI / L, uz = (Lz == L) ? u : 2.0 * M_PI / Lz;
    for (int i = 0; i < n; i++) {
        const double p[3] = {ps->pos[i].x, ps->pos[i].y, ps->pos[i].z};
        double *C[3] = {e->cx + (size_t)i * nm, e->cy + (size_t)i * nm, e->cz + (size_t)i * nmz};
        double *S[3] = {e->sx + (size_t)i * nm, e->sy + (size_t)i * nm, e->sz + (size_t)i * nmz};
        for (int d = 0; d < 3; d++) {
            const int mm = d < 2 ? nmax : nmaxz;
            const double ud = d < 2 ? u : uz;
            double c1 = cos(ud * p[d]), s1 = sin(ud * p[d]);
            C[d][mm] = 1.0; S[d][mm] = 0.0;
            for (int m = 1; m <= mm; m++) {   /* e^{i m t} = e^{i(m-1)t} e^{i t} */
                double cp = C[d][mm + m - 1], sp = S[d][mm + m - 1];
                C[d][mm + m] = cp * c1 - sp * s1;
                S[d][mm + m] = sp * c1 + cp * s1;
                C[d][mm - m] = C[d][mm + m];
                S[d][mm - m] = -S[d][mm + m];
            }
        }
    }
    for (int k = 0; k < e->nk; k++) {
        const int ia = nmax + e->mx[k], ib = nmax + e->my[k], ic = nmaxz + e->mz[k];
        double Sre = 0.0, Sim = 0.0;
        for (int i = 0; i < n; i++) {
            size_t o = (size_t)i * nm, oz = (size_t)i * nmz;
            double xr = e->cx[o + ia], xi = e->sx[o + ia];
            double yr = e->cy[o + ib], yi = e->sy[o + ib];
            double zr = e->cz[oz + ic], zi = e->sz[oz + ic];
            double xyr = xr * yr - xi * yi, xyi = xr * yi + xi * yr;
            double cr = xyr * zr - xyi * zi, ci = xyr * zi + xyi * zr;
            Sre += ps->charge[i] * cr;
            Sim += ps->charge[i] * ci;
        }
        const double kf = gamma * e->kfac[k];
        e_k += 0.5 * kf * (Sre * Sre + Sim * Sim);
        if (g_vir) {   /* W_ab = E_k(k) [delta_ab - 2 k_a k_b (1/k^2 + 1/(4 alpha^2))] */
            double ek = 0.5 * kf * (Sre * Sre + Sim * Sim);
            double kx = e->kx[k], ky = e->ky[k], kz = e->kz[k], k2 = kx * kx + ky * ky + kz * kz;
            double c2 = 2.0 * (1.0 / k2 + 1.0 / (4.0 * a * a));
            g_vir[0] += ek * (1.0 - c2 * kx * kx); g_vir[1] += ek * (1.0 - c2 * ky * ky);
            g_vir[2] += ek * (1.0 - c2 * kz * kz); g_vir[3] -= ek * c2 * kx * ky;
            g_vir[4] -= ek * c2 * kx * kz;         g_vir[5] -= ek * c2 * ky * kz;
        }
        for (int i = 0; i < n; i++) {
            size_t o = (size_t)i * nm, oz = (size_t)i * nmz;
            double xr = e->cx[o + ia], xi = e->sx[o + ia];
            double yr = e->cy[o + ib], yi = e->sy[o + ib];
            double zr = e->cz[oz + ic], zi = e->sz[oz + ic];
            double xyr = xr * yr - xi * yi, xyi = xr * yi + xi * yr;
            double cr = xyr * zr - xyi * zi, ci = xyr * zi + xyi * zr;
            /* Im[e^{ik.r_i} S*] = ci*Sre - cr*Sim */
            double g = kf * ps->charge[i] * (ci * Sre - cr * Sim);
            force[i].x += g * e->kx[k];
            force[i].y += g * e->ky[k];
            force[i].z += g * e->kz[k];
        }
    }

    if (pe) {
        double q2 = 0.0, q = 0.0;
        for (int i = 0; i < n; i++) { q2 += ps->charge[i] * ps->charge[i]; q += ps->charge[i]; }
        double e_self = -gamma * a / sqrt(M_PI) * q2;
        double e_bg = -gamma * M_PI * q * q / (2.0 * e->V * a * a);
        if (ky > 0.0) {   /* md-sim-71: Yukawa self term, k = 0 term, neutralizing background */
            e_self = gamma * q2 * md_yukawa_self(a, ky);
            e_bg = gamma * q * q * md_yukawa_k0_background(a, ky, e->V);
        }
        *pe = e_real + e_k + e_self + e_bg + e_sc;
    }
}

/* md-sim-47: virial tensor of the periodic Coulomb system (docs/STRESS.txt).
 *   real space : sum over pairs of r_a F_b (soft core included, as in the force)
 *   k space    : sum_k E_k(k) [delta_ab - 2 k_a k_b (1/k^2 + 1/(4 alpha^2))]
 *   background : E_bg delta_ab   (E_bg = -gamma pi Q^2 / (2 V alpha^2) scales as 1/V)
 *   self       : 0               (independent of the box)
 * With bare Coulomb (no pair inside rmin) trace W = U exactly (degree -1), and
 * W does not depend on alpha: both are checked by tests/test_virial.c.
 * Also returns the potential energy in *pe if pe != NULL. */
void ewald_virial(EwaldCtx *e, const ParticleSystem *ps, double rmin2, double gamma, double W[6], double *pe)
{
    double vir[6] = {0, 0, 0, 0, 0, 0}, u = 0.0;
    Vec3 *tmp = malloc(sizeof(Vec3) * ps->n);
    g_vir = vir;
    ewald_compute(e, ps, tmp, rmin2, gamma, &u);
    g_vir = NULL;
    free(tmp);
    double q = 0.0;
    for (int i = 0; i < ps->n; i++) q += ps->charge[i];
    double e_bg = -gamma * M_PI * q * q / (2.0 * e->V * e->alpha * e->alpha);
    for (int c = 0; c < 3; c++) vir[c] += e_bg;
    for (int c = 0; c < 6; c++) W[c] = vir[c];
    if (pe) *pe = u;
}

/* ------------------------------------------------------------- adapters */

static EwaldCtx *g_active = NULL;

void ewald_set_active(EwaldCtx *e) { g_active = e; }

void compute_forces_ewald(ParticleSystem *ps, Vec3 *force, double box_length,
                          double rmin2, double rmax2, double gamma)
{
    (void)box_length; (void)rmax2;
    ewald_compute(g_active, ps, force, rmin2, gamma, NULL);
}

double compute_potential_energy_ewald(ParticleSystem *ps, double box_length,
                                      double rmin2, double rmax2, double gamma)
{
    (void)box_length; (void)rmax2;
    Vec3 *tmp = malloc(sizeof(Vec3) * ps->n);
    double pe = 0.0;
    ewald_compute(g_active, ps, tmp, rmin2, gamma, &pe);
    free(tmp);
    return pe;
}
