/* Host-side tables for the GPU FMM (fmm_gpu_core.h): built once per run on
 * the host, uploaded by src/fmm_gpu.cu, used directly by the CPU emulation
 * test. See fmm_gpu_core.h for the layouts. */
#include <stdlib.h>
#include <math.h>
#include "fmm_gpu_tables.h"

int fmmg_auto_level(int n, int leaf_target)
{
    if (leaf_target <= 0) leaf_target = 64;
    int lev = 0;
    while (lev < 8 && (double)n / pow(8.0, lev + 1) >= leaf_target / sqrt(8.0)) lev++;
    return lev;
}

int fmmg_build_tables(FmmTables *t, int p, int ws, int periodic, double L, int lev)
{
    return fmmg_build_tables_box(t, p, ws, periodic, L, 1, lev);
}

/* md-sim-85: K cubic roots along z (box L x L x K L); K lattice tensors, K x 8^l cells at level l */
int fmmg_build_tables_box(FmmTables *t, int p, int ws, int periodic, double L, int K, int lev)
{
    if (K < 1 || (K > 1 && !periodic)) return -1;
    t->p = p; t->ws = ws; t->lev = lev; t->K = K;
    t->nc = FMM_NC(p); t->nc2 = FMM_NC(2 * p);
    t->ns_off = 4 * ws + 3;
    t->lev_off = malloc(sizeof(int) * (lev + 2));
    int tot = 0;
    for (int l = 0; l <= lev; l++) { t->lev_off[l] = tot; tot += K * (1 << (3 * l)); }
    t->lev_off[lev + 1] = tot;
    t->nc_total = tot;
    t->Rtab = malloc(sizeof(fmm_c) * 8 * t->nc);
    size_t noff = (size_t)t->ns_off * t->ns_off * t->ns_off;
    t->Itab = calloc(noff * t->nc2, sizeof(fmm_c));
    t->T = calloc((size_t)t->nc2 * K, sizeof(fmm_c));
    t->rs = malloc(sizeof(double) * (lev + 1) * (2 * p + 1));
    t->is = malloc(sizeof(double) * (lev + 1) * (2 * p + 1));
    if (!t->lev_off || !t->Rtab || !t->Itab || !t->T || !t->rs || !t->is) return -1;
    for (int b = 0; b < 8; b++)
        fmm_regular(((b >> 2) & 1) - 0.5, ((b >> 1) & 1) - 0.5, (b & 1) - 0.5, p, t->Rtab + (size_t)b * t->nc);
    int R = 2 * ws + 1, S = t->ns_off;
    for (int i = -R; i <= R; i++) for (int j = -R; j <= R; j++) for (int k = -R; k <= R; k++) {
        if (abs(i) <= ws && abs(j) <= ws && abs(k) <= ws) continue;   /* never an M2L offset */
        fmm_irregular(-i, -j, -k, 2 * p, t->Itab + (size_t)(((i + R) * S + (j + R)) * S + (k + R)) * t->nc2);
    }
    t->Itf = malloc(sizeof(fmm_cf) * noff * t->nc2);
    if (!t->Itf) return -1;
    for (size_t i = 0; i < noff * (size_t)t->nc2; i++) { t->Itf[i].re = (float)t->Itab[i].re; t->Itf[i].im = (float)t->Itab[i].im; }
    if (periodic && K == 1 && fmm_lattice_tensor(2 * p, ws, L, 0.0, t->T, NULL)) return -1;
    if (periodic && K > 1) {
        int bad = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:bad)
        for (int dl = 0; dl < K; dl++)
            bad += fmm_lattice_tensor_box(2 * p, ws, L, K, dl, 0.0, t->T + (size_t)dl * t->nc2, NULL) != 0;
        if (bad) return -1;
    }
    fmmg_level_scales(t, L);
    return 0;
}

void fmmg_level_scales(FmmTables *t, double L)
{
    int P2 = 2 * t->p + 1;
    for (int l = 0; l <= t->lev; l++) {
        double h = L / (1 << l), a = 1.0, ih = 1.0 / h, b = ih;
        for (int d = 0; d < P2; d++) {
            t->rs[l * P2 + d] = a; a *= h;
            t->is[l * P2 + d] = b; b *= ih;
        }
    }
}

void fmmg_free_tables(FmmTables *t)
{
    free(t->lev_off); free(t->Rtab); free(t->Itab); free(t->Itf); free(t->T); free(t->rs); free(t->is);
}
