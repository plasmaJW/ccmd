#ifndef FMM_GPU_CORE_H
#define FMM_GPU_CORE_H
/* FMM on the GPU (milestone M3): the per-thread work of every kernel, written
 * once as FMM_HD functions. src/fmm_gpu.cu wraps each in a __global__ kernel;
 * tests/emulate_fmm_gpu.c calls the same functions in plain loops on the CPU,
 * in the same order, and compares with the CPU reference (src/fmm_cpu.c).
 * So the index arithmetic, table layouts and data flow are tested without a
 * GPU; only the launch geometry, the CUB sort and the copies are GPU-only.
 *
 * Determinism: every output element is written by exactly one thread with a
 * fixed summation order (no atomics), and the sort is a stable radix sort,
 * so a run is bitwise reproducible and chained runs equal straight runs.
 *
 * Kernel sequence (one force call):
 *   keys      (per particle)   box-frame position, leaf key, perm = i
 *   sort      (CUB)            stable sort of (key, perm) by key
 *   gather    (per particle)   sorted positions u and charges qs
 *   leafstart (per leaf + 1)   first sorted index of each leaf (lower bound)
 *   p2m       (leaf x coef)    M of the leaves
 *   m2m       (cell x coef)    levels lev-1 .. 0
 *   root      (coef)           periodic: L_root = lattice M2L of M_root; else 0
 *   m2l       (cell x coef)    levels 1 .. lev: L2L from the parent + interaction list
 *   bgleaf    (per leaf)       partial sums Q, D, S2 (periodic background)
 *   bgtotal   (1 thread)
 *   l2p       (per particle)   phi, grad of the far field (+ background)
 *   p2p       (per particle)   near field with the soft core, final force in the
 *                              original order, per-particle energy
 */
#include <stdint.h>
#include "fmm_core.h"
#include "force_core.h"
#include "force_mixed.h"

#define FMM_GPU_PMAX 16              /* local arrays in l2p are sized for this */
#define FMM_P2P_TILE 128             /* P2P: threads per block = source tile size */

typedef struct { float re, im; } fmm_cf;

/* Half storage of the work: every coefficient array keeps all (p+1)^2 entries,
 * but kernels compute only m >= 0 (th = n(n+1)/2 + m, (p+1)(p+2)/2 of them)
 * and write m < 0 from A_n^{-m} = (-1)^m conj(A_n^m), which holds for M and L
 * of a real potential. */
#define FMM_NH(p) (((p) + 1) * ((p) + 2) / 2)

typedef struct {
    int n, p, ws, periodic, lev, nside, nleaf, nc, nc2, ns_off, nc_total;
    double L, hleaf;
    /* inputs, original order */
    const double *x, *y, *z, *q;
    /* keys and permutation (before / after sort) */
    int *key, *perm, *key_s, *perm_s;
    double *ub;                      /* [3n] box-frame positions, original order */
    double *u, *qs;                  /* [3n], [n] sorted */
    int *leaf_start;                 /* [nleaf + 1] */
    const int *lev_off;              /* [lev + 2] */
    fmm_c *M, *Lc;                   /* [nc_total * nc] */
    const fmm_c *Rtab;               /* [8 * nc]   R((b - 1/2) unit), b = (bx<<2)|(by<<1)|bz */
    const fmm_c *Itab;               /* [ns_off^3 * nc2]  I(-o) unit, o in [-(2ws+1), 2ws+1]^3 */
    const fmm_c *T;                  /* [nc2] lattice tensor (periodic) */
    const double *rs, *is;           /* [(lev+1) * (2p+1)]  h_l^d,  h_l^{-(d+1)} */
    double *bg;                      /* [5 * (nleaf + 1)] Q, Dx, Dy, Dz, S2 per leaf; total at the end */
    double *phi, *grad;              /* [n], [3n] sorted */
    double *fx, *fy, *fz, *pe;       /* outputs, original order */
    /* mixed precision (pair_precision = mixed, periodic only):
     *   P2P   : 64-bit fixed-point positions X, FP32 pair math, FP32 sums per
     *           source tile added to FP64 (force_mixed.h); needs the near block
     *           to fit inside half a box: nside >= 2 (ws + 1), else FP64 P2P
     *   M2L   : FP32 dot product per source cell with normalized multipoles
     *           Mf = M_n^m h^-n and the unit table Itf, FP64 sum over sources,
     *           times h^-(k+1) in FP64
     * Energy (want_pe) always uses the FP64 path. */
    int mixed_p2p, mixed_m2l;        /* mixed_p2p: 0 fp64, 1 fixed point, 2 fixed point + image index (md-sim-39) */
    uint64_t *X;                     /* [3n] sorted fixed-point positions */
    float scale64;                   /* (float)(L 2^-64) */
    float Lf, invLf, scale40;        /* (float)L, 1/L, L 2^-24 (small-box mixed P2P) */
    /* P2P split (md-sim-39): with few leaves each target leaf's near block is
     * divided over p2p_split blocks (contiguous ranges of the (2ws+1)^3 offsets);
     * partial sums go to p2p_part [split][n][4] and are added in split order by
     * fmmg_p2p_reduce. p2p_split depends only on n, the level and ws
     * (fmmg_p2p_split_count), so results do not depend on the GPU model. */
    int p2p_split;
    double *p2p_part;
    fmm_cf *Mf;                      /* [nc_total * nc] */
    const fmm_cf *Itf;               /* float copy of Itab */
    /* md-sim-58, multi-GPU (docs/MULTI_GPU.txt stage B1): when set, fmmg_p2p_final writes the result of
     * sorted particle k to fsort[4k .. 4k+3] (fx, fy, fz, pe) instead of fx[perm_s[k]] ...; the GPU that
     * owns the whole state gathers the slices and scatters them (same values). NULL: one GPU, CPU code. */
    double *fsort;
    /* md-sim-85 (docs/BOX_ASPECT.txt): box L x L x K L made of K cubic roots along z. Level l has
     * 2^l x 2^l x K 2^l cells, index (ix 2^l + iy) K 2^l + iz; the far field between roots goes through
     * T + delta nc2, delta = (t - s) mod K. Positions along z are fractions of Lz = K L (fixed point too).
     * K = 0 or 1: the cubic code, operation for operation. */
    int K;
    double Lz;
    float scale64z, Lzf, invLzf, scale40z;    /* z versions of scale64, Lf, invLf, scale40 */
} FmmDev;

FMM_HD int fmmg_K(const FmmDev *d) { return d->K > 1 ? d->K : 1; }
FMM_HD double fmmg_Lz(const FmmDev *d) { return d->K > 1 ? d->Lz : d->L; }

FMM_HD int fmmg_wrap(int i, int n) { i %= n; return i < 0 ? i + n : i; }

/* ---- keys: box frame and leaf of particle i ---- */
FMM_HD void fmmg_keys(const FmmDev *d, int i)
{
    double x[3] = { d->x[i], d->y[i], d->z[i] };
    int c[3];
    const int nsz = d->nside * fmmg_K(d);
    for (int a = 0; a < 3; a++) {
        const double Lw = a < 2 ? d->L : fmmg_Lz(d);
        const int na = a < 2 ? d->nside : nsz;
        if (d->periodic) { x[a] -= Lw * floor(x[a] / Lw); if (x[a] >= Lw) x[a] -= Lw; }
        else x[a] -= d->ub[3 * d->n + a];          /* free space: origin stored after the n positions */
        c[a] = (int)(x[a] / d->hleaf);
        if (c[a] >= na) c[a] = na - 1;
        if (c[a] < 0) c[a] = 0;
        d->ub[3 * i + a] = x[a];
    }
    d->key[i] = (c[0] * d->nside + c[1]) * nsz + c[2];
    d->perm[i] = i;
}

FMM_HD void fmmg_gather(const FmmDev *d, int k)
{
    int i = d->perm_s[k];
    d->u[3 * k] = d->ub[3 * i]; d->u[3 * k + 1] = d->ub[3 * i + 1]; d->u[3 * k + 2] = d->ub[3 * i + 2];
    d->qs[k] = d->q[i];
    if (d->periodic) {
        double inv = 1.0 / d->L, invz = 1.0 / fmmg_Lz(d);
        for (int a = 0; a < 3; a++) d->X[3 * k + a] = md_fix64(d->u[3 * k + a], a < 2 ? inv : invz);
    }
}

/* first k with key_s[k] >= c (c = 0 .. nleaf) */
FMM_HD void fmmg_leafstart(const FmmDev *d, int c)
{
    int lo = 0, hi = d->n;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (d->key_s[mid] < c) lo = mid + 1; else hi = mid; }
    d->leaf_start[c] = lo;
}

/* one regular solid harmonic R_n^m, O(n) work (Cartesian recurrence of fmm_regular) */
FMM_HD fmm_c fmmg_regular_one(double x, double y, double z, int n, int m)
{
    int am = m < 0 ? -m : m;
    double r2 = x * x + y * y + z * z;
    fmm_c a = { 1.0, 0.0 };
    for (int j = 1; j <= am; j++) {
        double s = -0.5 / j, re = s * (x * a.re - y * a.im), im = s * (x * a.im + y * a.re);
        a.re = re; a.im = im;
    }
    fmm_c b = { 0.0, 0.0 };                       /* R_{j-2}^m, R_{j-1}^m = a */
    for (int j = am + 1; j <= n; j++) {
        double dd = 1.0 / ((double)j * j - (double)am * am);
        fmm_c c = { ((2 * j - 1) * z * a.re - r2 * b.re) * dd, ((2 * j - 1) * z * a.im - r2 * b.im) * dd };
        b = a; a = c;
    }
    if (m < 0) { double s = (am & 1) ? -1.0 : 1.0; a.re *= s; a.im *= -s; }
    return a;
}

FMM_HD void fmmg_coef_nm(int t, int *n, int *m)
{
    int nn = (int)sqrt((double)t);
    while (nn * nn > t) nn--;
    while ((nn + 1) * (nn + 1) <= t) nn++;
    *n = nn; *m = t - nn * nn - nn;
}

FMM_HD void fmmg_half_nm(int th, int *n, int *m)
{
    int nn = (int)((sqrt(8.0 * th + 1.0) - 1.0) * 0.5);
    while (nn * (nn + 1) / 2 > th) nn--;
    while ((nn + 1) * (nn + 2) / 2 <= th) nn++;
    *n = nn; *m = th - nn * (nn + 1) / 2;
}

/* A_n^m = v and, for m > 0, A_n^{-m} = (-1)^m conj(v) */
FMM_HD void fmmg_store(fmm_c *A, int n, int m, double re, double im)
{
    A[FMM_IDX(n, m)].re = re; A[FMM_IDX(n, m)].im = im;
    if (m > 0) { double s = (m & 1) ? -1.0 : 1.0; A[FMM_IDX(n, -m)].re = s * re; A[FMM_IDX(n, -m)].im = -s * im; }
}

/* md-sim-85: nlz cells along z (K nl) */
FMM_HD void fmmg_cell_xyz(int c, int nl, int nlz, int *t)
{
    t[0] = c / (nl * nlz); t[1] = (c / nlz) % nl; t[2] = c % nlz;
}

/* ---- P2M: coefficient th (m >= 0) of leaf c ---- */
FMM_HD void fmmg_p2m(const FmmDev *d, int c, int th)
{
    int n, m, ix[3];
    fmmg_half_nm(th, &n, &m);
    fmmg_cell_xyz(c, d->nside, d->nside * fmmg_K(d), ix);
    double cc[3] = { (ix[0] + 0.5) * d->hleaf, (ix[1] + 0.5) * d->hleaf, (ix[2] + 0.5) * d->hleaf };
    double sr = 0.0, si = 0.0;
    for (int k = d->leaf_start[c]; k < d->leaf_start[c + 1]; k++) {
        fmm_c r = fmmg_regular_one(d->u[3 * k] - cc[0], d->u[3 * k + 1] - cc[1], d->u[3 * k + 2] - cc[2], n, m);
        sr += d->qs[k] * r.re; si -= d->qs[k] * r.im;
    }
    fmmg_store(d->M + (size_t)(d->lev_off[d->lev] + c) * d->nc, n, m, sr, si);
}

/* ---- M2M: coefficient th (m >= 0) of parent cell c at level l (children at l + 1) ---- */
FMM_HD void fmmg_m2m(const FmmDev *d, int l, int c, int th)
{
    int n, m, ix[3], nl = 1 << l, n2 = 2 * nl, P2 = 2 * d->p + 1, nlz = nl * fmmg_K(d), n2z = 2 * nlz;
    fmmg_half_nm(th, &n, &m);
    fmmg_cell_xyz(c, nl, nlz, ix);
    const double *rs = d->rs + (size_t)(l + 1) * P2;          /* child side ^ degree */
    double sr = 0.0, si = 0.0;
    for (int b = 0; b < 8; b++) {
        int bx = (b >> 2) & 1, by = (b >> 1) & 1, bz = b & 1;
        int cc = ((2 * ix[0] + bx) * n2 + (2 * ix[1] + by)) * n2z + (2 * ix[2] + bz);
        const fmm_c *Mc = d->M + (size_t)(d->lev_off[l + 1] + cc) * d->nc;
        const fmm_c *R = d->Rtab + (size_t)b * d->nc;
        for (int k = 0; k <= n; k++)
            for (int ll = -k; ll <= k; ll++) {
                int j = n - k, ml = m - ll;
                if (ml > j || ml < -j) continue;
                fmm_c a = Mc[FMM_IDX(k, ll)], r = R[FMM_IDX(j, ml)];
                double s = rs[j];                              /* a * conj(r) * s */
                sr += s * (a.re * r.re + a.im * r.im);
                si += s * (a.im * r.re - a.re * r.im);
            }
    }
    fmmg_store(d->M + (size_t)(d->lev_off[l] + c) * d->nc, n, m, sr, si);
}

/* ---- root local expansion: coefficient th (l >= 0) of root rt (md-sim-85: K roots; sources s = 0..K-1
 * through T_{(rt - s) mod K}; K = 1 is the single sum of before) ---- */
FMM_HD void fmmg_root(const FmmDev *d, int rt, int th)
{
    fmm_c out = { 0.0, 0.0 };
    int k, l;
    fmmg_half_nm(th, &k, &l);
    if (d->periodic) {
        const int K = fmmg_K(d);
        double sr = 0.0, si = 0.0;
        for (int sroot = 0; sroot < K; sroot++) {
            const fmm_c *Ms = d->M + (size_t)sroot * d->nc, *T = d->T + (size_t)((rt - sroot + K) % K) * d->nc2;
            for (int n = 0; n <= d->p; n++)
                for (int m = -n; m <= n; m++) {
                    fmm_c a = Ms[FMM_IDX(n, m)], b = T[FMM_IDX(n + k, m - l)];
                    sr += a.re * b.re - a.im * b.im;
                    si += a.re * b.im + a.im * b.re;
                }
        }
        double s = ((k + l) & 1) ? -1.0 : 1.0;
        out.re = s * sr; out.im = s * si;
    }
    fmmg_store(d->Lc + (size_t)rt * d->nc, k, l, out.re, out.im);
}

/* ---- M2L + L2L, coefficient th (l >= 0) of target cell c at level l >= 1 ----
 * Split over G groups for parallelism (one warp per group on the GPU): group g
 * sums the candidate list positions q = g, g + G, g + 2G, ... of the
 * interaction list (fmmg_m2l_part); the G partial sums are then added in the
 * fixed order g = 0 .. G-1 and the L2L term of the parent is added
 * (fmmg_m2l_finish). Deterministic for a fixed G. On GH200 the one-thread-per-
 * coefficient version (md-sim-35) ran M2L at ~2% of FP64 peak with only
 * 512 x 81 threads at level 3 -- latency bound, not FLOP bound. */
#define FMM_M2L_GROUPS 8

FMM_HD void fmmg_m2l_part(const FmmDev *d, int l, int c, int th, int g, int G, double *outr, double *outi)
{
    int k, ll, tc[3], nl = 1 << l, P2 = 2 * d->p + 1, ws = d->ws, R = 2 * ws + 1, S = d->ns_off, nlz = nl * fmmg_K(d);
    fmmg_half_nm(th, &k, &ll);
    fmmg_cell_xyz(c, nl, nlz, tc);
    const double *is = d->is + (size_t)l * P2;
    double br = 0.0, bi = 0.0;
    int q = -1;
    for (int px = -ws; px <= ws; px++) for (int py = -ws; py <= ws; py++) for (int pz = -ws; pz <= ws; pz++)
        for (int b = 0; b < 8; b++) {
            q++;
            if (q % G != g) continue;
            int o[3] = { 2 * px + ((b >> 2) & 1) - (tc[0] & 1), 2 * py + ((b >> 1) & 1) - (tc[1] & 1),
                         2 * pz + (b & 1) - (tc[2] & 1) };
            if (o[0] <= ws && o[0] >= -ws && o[1] <= ws && o[1] >= -ws && o[2] <= ws && o[2] >= -ws) continue;
            int s[3], out = 0;
            for (int a = 0; a < 3; a++) {
                const int na = a < 2 ? nl : nlz;
                s[a] = tc[a] + o[a];
                if (d->periodic) s[a] = fmmg_wrap(s[a], na);
                else if (s[a] < 0 || s[a] >= na) out = 1;
            }
            if (out) continue;
            size_t cell = (size_t)(d->lev_off[l] + (s[0] * nl + s[1]) * nlz + s[2]) * d->nc;
            size_t ioff = (size_t)(((o[0] + R) * S + (o[1] + R)) * S + (o[2] + R)) * d->nc2;
            if (d->mixed_m2l) {
                /* FP32: normalized multipoles (h^-n folded in), unit table, h^-(k+1) applied in finish.
                 * Compensated (Kahan) FP32 sum: plain FP32 accumulation of the 81 (p = 8)
                 * strongly cancelling terms gave 4.6e-7 relative force error on an N = 40960
                 * dump; compensated 7e-8 (the FP32 rounding of Mf and Itf). */
                const fmm_cf *Ms = d->Mf + cell, *I = d->Itf + ioff;
                float fr = 0.0f, fi = 0.0f, cr = 0.0f, ci = 0.0f;
                for (int n = 0; n <= d->p; n++)
                    for (int m = -n; m <= n; m++) {
                        fmm_cf a = Ms[FMM_IDX(n, m)], r = I[FMM_IDX(n + k, m - ll)];
                        float tr = (a.re * r.re - a.im * r.im) - cr, ti = (a.re * r.im + a.im * r.re) - ci;
                        float ur = fr + tr, ui = fi + ti;
                        cr = (ur - fr) - tr; ci = (ui - fi) - ti;
                        fr = ur; fi = ui;
                    }
                br += fr; bi += fi;
            } else {
                const fmm_c *Ms = d->M + cell, *I = d->Itab + ioff;
                for (int n = 0; n <= d->p; n++) {
                    double sc = is[n + k];
                    for (int m = -n; m <= n; m++) {
                        fmm_c a = Ms[FMM_IDX(n, m)], r = I[FMM_IDX(n + k, m - ll)];
                        br += sc * (a.re * r.re - a.im * r.im);
                        bi += sc * (a.re * r.im + a.im * r.re);
                    }
                }
            }
        }
    *outr = br; *outi = bi;
}

/* br, bi: the interaction-list sum (all groups); adds L2L from the parent and stores */
FMM_HD void fmmg_m2l_finish(const FmmDev *d, int l, int c, int th, double br, double bi)
{
    int k, ll, tc[3], nl = 1 << l, np = nl / 2, P2 = 2 * d->p + 1, nlz = nl * fmmg_K(d), npz = np * fmmg_K(d);
    fmmg_half_nm(th, &k, &ll);
    fmmg_cell_xyz(c, nl, nlz, tc);
    int pb = ((tc[0] & 1) << 2) | ((tc[1] & 1) << 1) | (tc[2] & 1);
    /* L2L: L'_k^l = sum_{n>=k,m} L_n^m R_{n-k}^{m-l}(c' - c), c' - c = (b - 1/2) h_l */
    const double *rs = d->rs + (size_t)l * P2, *is = d->is + (size_t)l * P2;
    int pc = ((tc[0] / 2) * np + tc[1] / 2) * npz + tc[2] / 2;
    const fmm_c *Lp = d->Lc + (size_t)(d->lev_off[l - 1] + pc) * d->nc;
    const fmm_c *Rb = d->Rtab + (size_t)pb * d->nc;
    double ar = 0.0, ai = 0.0;
    for (int n = k; n <= d->p; n++)
        for (int m = -n; m <= n; m++) {
            int j = n - k, ml = m - ll;
            if (ml > j || ml < -j) continue;
            fmm_c a = Lp[FMM_IDX(n, m)], r = Rb[FMM_IDX(j, ml)];
            double s = rs[j];
            ar += s * (a.re * r.re - a.im * r.im);
            ai += s * (a.re * r.im + a.im * r.re);
        }
    double sg = ((k + ll) & 1) ? -1.0 : 1.0;
    if (d->mixed_m2l) sg *= is[k];                     /* h^-(k+1) */
    fmmg_store(d->Lc + (size_t)(d->lev_off[l] + c) * d->nc, k, ll, ar + sg * br, ai + sg * bi);
}

/* ---- mixed M2L input: Mf = M_n^m h_l^-n in FP32, cell c at level l, coefficient t ---- */
FMM_HD void fmmg_mf(const FmmDev *d, int l, int c, int t)
{
    int n, m;
    fmmg_coef_nm(t, &n, &m);
    size_t off = (size_t)(d->lev_off[l] + c) * d->nc + t;
    double inv = 1.0 / d->rs[(size_t)l * (2 * d->p + 1) + n];
    d->Mf[off].re = (float)(d->M[off].re * inv);
    d->Mf[off].im = (float)(d->M[off].im * inv);
}

/* ---- periodic background: per-leaf partial sums, then the total ---- */
/* md-sim-85: every particle is measured from the centre of its own root, z centre (r + 1/2) L,
 * r = leaf z index / nside (K = 1: the box centre, as before) */
FMM_HD double fmmg_root_zc(const FmmDev *d, int c)
{
    return ((c % (d->nside * fmmg_K(d))) / d->nside + 0.5) * d->L;
}
FMM_HD void fmmg_bgleaf(const FmmDev *d, int c)
{
    double s[5] = { 0, 0, 0, 0, 0 }, h = 0.5 * d->L, hz = fmmg_root_zc(d, c);
    for (int k = d->leaf_start[c]; k < d->leaf_start[c + 1]; k++) {
        double q = d->qs[k], x = d->u[3 * k] - h, y = d->u[3 * k + 1] - h, z = d->u[3 * k + 2] - hz;
        s[0] += q; s[1] += q * x; s[2] += q * y; s[3] += q * z; s[4] += q * (x * x + y * y + z * z);
    }
    for (int a = 0; a < 5; a++) d->bg[5 * c + a] = s[a];
}

FMM_HD void fmmg_bgtotal(const FmmDev *d)
{
    double s[5] = { 0, 0, 0, 0, 0 };
    for (int c = 0; c < d->nleaf; c++) for (int a = 0; a < 5; a++) s[a] += d->bg[5 * c + a];
    for (int a = 0; a < 5; a++) d->bg[5 * d->nleaf + a] = s[a];
}

/* ---- L2P (+ background): sorted particle k; W = scratch of FMM_NC(p) ---- */
FMM_HD void fmmg_l2p(const FmmDev *d, int k, fmm_c *W)
{
    int c = d->key_s[k], ix[3];
    fmmg_cell_xyz(c, d->nside, d->nside * fmmg_K(d), ix);
    const double *x = d->u + 3 * k;
    const fmm_c *Lt = d->Lc + (size_t)(d->lev_off[d->lev] + c) * d->nc;
    double ph, g[3];
    fmm_l2p(Lt, x[0] - (ix[0] + 0.5) * d->hleaf, x[1] - (ix[1] + 0.5) * d->hleaf, x[2] - (ix[2] + 0.5) * d->hleaf,
            d->p, &ph, g, W);
    if (d->periodic) {
        const double *B = d->bg + 5 * d->nleaf;
        double h = 0.5 * d->L, y[3] = { x[0] - h, x[1] - h, x[2] - fmmg_root_zc(d, c) };
        double cb = 2.0 * M_PI / (3.0 * d->L * d->L * fmmg_Lz(d));
        ph += cb * (B[0] * (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]) - 2.0 * (y[0] * B[1] + y[1] * B[2] + y[2] * B[3]) + B[4]);
        for (int a = 0; a < 3; a++) g[a] += 2.0 * cb * (B[0] * y[a] - B[1 + a]);
    }
    d->phi[k] = ph;
    d->grad[3 * k] = g[0]; d->grad[3 * k + 1] = g[1]; d->grad[3 * k + 2] = g[2];
}

/* ---- P2P with the soft core, tiled ----
 * One block per target leaf (threads = targets, in rounds of FMM_P2P_TILE),
 * source leaves of the near block in a fixed order, each in tiles of up to
 * FMM_P2P_TILE particles staged in shared memory. These two functions are the
 * work of one thread on one tile; the GPU passes shared-memory arrays
 * (stride 1), the CPU emulation the global sorted arrays (stride 3).
 * fp64: accumulates straight into the FP64 sums, same order as before.
 * mixed: FP32 partial sum over the tile, added to FP64 by the caller. */
FMM_HD void fmmg_p2p_tile64(const double *sx, const double *sy, const double *sz, int stride, const double *sq,
                            int m, int j0, int k, int self, const double *xi, const double *sh, double qi,
                            double rmin2, double gamma, int want_pe, double *f)
{
    for (int jj = 0; jj < m; jj++) {
        if (self && j0 + jj == k) continue;
        double dx = xi[0] - sx[jj * stride] - sh[0], dy = xi[1] - sy[jj * stride] - sh[1], dz = xi[2] - sz[jj * stride] - sh[2];
        double r2 = dx * dx + dy * dy + dz * dz, coeff = gamma * qi * sq[jj];
        double ff = md_softcore_factor(r2, rmin2, coeff);
        f[0] += ff * dx; f[1] += ff * dy; f[2] += ff * dz;
        if (want_pe) f[3] += md_softcore_potential(r2, rmin2, coeff, 0.0);
    }
}

FMM_HD void fmmg_p2p_tile32(const uint64_t *sX, const uint64_t *sY, const uint64_t *sZ, int stride, const double *sq,
                            int m, int j0, int k, int self, const uint64_t *Xi, float qg, float scale, float scalez,
                            float rmin2f, float inv_rmin2f, float *pf)
{
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    for (int jj = 0; jj < m; jj++) {
        if (self && j0 + jj == k) continue;
        float dx = md_fixdiff_f(Xi[0], sX[jj * stride], scale), dy = md_fixdiff_f(Xi[1], sY[jj * stride], scale),
              dz = md_fixdiff_f(Xi[2], sZ[jj * stride], scalez);   /* md-sim-85: fraction of Lz */
        float r2 = dx * dx + dy * dy + dz * dz;
        float ff = md_softcore_factor_f(r2, rmin2f, inv_rmin2f, qg * (float)sq[jj]);
        fx += ff * dx; fy += ff * dy; fz += ff * dz;
    }
    pf[0] = fx; pf[1] = fy; pf[2] = fz;
}

/* Mixed P2P when the near block does not fit in half a box (nside < 2 (ws + 1),
 * md-sim-39). The fixed-point difference gives the MINIMUM image of x_i - x_j,
 * but the near block then holds the same source leaf at several image shifts
 * sh = m L (and a particle's own images). The wanted displacement is
 *     dx = x_i - x_j - sh = dmin + kk L,   kk integer,
 * and kk is found from a coarse estimate of dx (24-bit positions, error ~1e-7 L),
 * which is far from the rounding boundary because dx - dmin is an exact multiple
 * of L. kk = 0 for every pair closer than L/2, so the close pairs keep the exact
 * fixed-point displacement; pairs with kk != 0 are at least L/2 apart, where the
 * FP32 relative error of dmin + kk L is ~1e-7 like the rest of the mixed path.
 * shL = sh as float (multiples of L). */
FMM_HD float fmmg_imgdiff_f(uint64_t a, uint64_t b, float shL, float scale, float scale40, float Lf, float invLf)
{
    float dmin = md_fixdiff_f(a, b, scale);
    float est = ((float)(a >> 40) - (float)(b >> 40)) * scale40 - shL;
    float kk = rintf((est - dmin) * invLf);
    return dmin + kk * Lf;
}

FMM_HD void fmmg_p2p_tile32s(const uint64_t *sX, const uint64_t *sY, const uint64_t *sZ, int stride, const double *sq,
                             int m, int j0, int k, int self, const uint64_t *Xi, float qg, const FmmDev *d,
                             const float *shL, float rmin2f, float inv_rmin2f, float *pf)
{
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    for (int jj = 0; jj < m; jj++) {
        if (self && j0 + jj == k) continue;
        float dx = fmmg_imgdiff_f(Xi[0], sX[jj * stride], shL[0], d->scale64, d->scale40, d->Lf, d->invLf);
        float dy = fmmg_imgdiff_f(Xi[1], sY[jj * stride], shL[1], d->scale64, d->scale40, d->Lf, d->invLf);
        float dz = d->K > 1 ? fmmg_imgdiff_f(Xi[2], sZ[jj * stride], shL[2], d->scale64z, d->scale40z, d->Lzf, d->invLzf)
                            : fmmg_imgdiff_f(Xi[2], sZ[jj * stride], shL[2], d->scale64, d->scale40, d->Lf, d->invLf);
        float r2 = dx * dx + dy * dy + dz * dz;
        float ff = md_softcore_factor_f(r2, rmin2f, inv_rmin2f, qg * (float)sq[jj]);
        fx += ff * dx; fy += ff * dy; fz += ff * dz;
    }
    pf[0] = fx; pf[1] = fy; pf[2] = fz;
}

/* number of blocks per target leaf in P2P: aim at >= 512 blocks in total, at most
 * one block per near-block offset, scratch at most 8M doubles (64 MB) */
FMM_HD int fmmg_p2p_split_count(int n, int nleaf, int ws)
{
    int noff = (2 * ws + 1) * (2 * ws + 1) * (2 * ws + 1);
    if (nleaf >= 512) return 1;
    int s = (512 + nleaf - 1) / nleaf;
    if (s > noff) s = noff;
    while (s > 1 && (double)s * n * 4.0 > 8388608.0) s--;
    return s;
}

/* offsets q of the near block (q = ((ox+ws) (2ws+1) + oy+ws) (2ws+1) + oz+ws, the
 * order of the triple loop) handled by part s of p2p_split */
FMM_HD void fmmg_p2p_range(int ws, int split, int s, int *q0, int *q1)
{
    int noff = (2 * ws + 1) * (2 * ws + 1) * (2 * ws + 1);
    *q0 = (int)((long)s * noff / split);
    *q1 = (int)((long)(s + 1) * noff / split);
}

/* near-block neighbour o (ox,oy,oz) of leaf c: source leaf, image shift; 0 if outside (free space) */
FMM_HD int fmmg_neighbour(const FmmDev *d, int c, int ox, int oy, int oz, int *sc, double *sh)
{
    int t[3], o[3] = { ox, oy, oz }, s[3], ns = d->nside, nsz = d->nside * fmmg_K(d);
    fmmg_cell_xyz(c, ns, nsz, t);
    for (int a = 0; a < 3; a++) {
        const int na = a < 2 ? ns : nsz;
        s[a] = t[a] + o[a];
        if (d->periodic) s[a] = fmmg_wrap(s[a], na);
        else if (s[a] < 0 || s[a] >= na) return 0;
        sh[a] = (t[a] + o[a] - s[a]) * d->hleaf;
    }
    *sc = (s[0] * ns + s[1]) * nsz + s[2];
    return 1;
}

/* final force (original order) and energy of sorted particle k */
FMM_HD void fmmg_p2p_final(const FmmDev *d, int k, const double *f, double gamma, int want_pe)
{
    double g = gamma * d->qs[k];
    if (d->fsort) {
        double *o = d->fsort + 4 * (size_t)k;
        o[0] = f[0] - g * d->grad[3 * k];
        o[1] = f[1] - g * d->grad[3 * k + 1];
        o[2] = f[2] - g * d->grad[3 * k + 2];
        o[3] = want_pe ? 0.5 * (f[3] + g * d->phi[k]) : 0.0;
        return;
    }
    int i = d->perm_s[k];
    d->fx[i] = f[0] - g * d->grad[3 * k];
    d->fy[i] = f[1] - g * d->grad[3 * k + 1];
    d->fz[i] = f[2] - g * d->grad[3 * k + 2];
    if (want_pe) d->pe[i] = 0.5 * (f[3] + g * d->phi[k]);
}

/* split P2P: add the parts of sorted particle k in split order, then finish */
FMM_HD void fmmg_p2p_reduce(const FmmDev *d, int k, double gamma, int want_pe)
{
    double f[4] = { 0, 0, 0, 0 };
    for (int s = 0; s < d->p2p_split; s++) {
        const double *p = d->p2p_part + ((size_t)s * d->n + k) * 4;
        f[0] += p[0]; f[1] += p[1]; f[2] += p[2]; f[3] += p[3];
    }
    fmmg_p2p_final(d, k, f, gamma, want_pe);
}

#endif /* FMM_GPU_CORE_H */
