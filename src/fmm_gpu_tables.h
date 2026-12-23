#ifndef FMM_GPU_TABLES_H
#define FMM_GPU_TABLES_H
#include "fmm.h"
#include "fmm_gpu_core.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    int p, ws, lev, nc, nc2, ns_off, nc_total;
    int K;                          /* md-sim-85: roots along z; T holds K tensors */
    int *lev_off;
    fmm_c *Rtab, *Itab, *T;
    fmm_cf *Itf;                    /* float copy of Itab (mixed M2L) */
    double *rs, *is;
} FmmTables;
int  fmmg_auto_level(int n, int leaf_target);
int  fmmg_build_tables(FmmTables *t, int p, int ws, int periodic, double L, int lev);
int  fmmg_build_tables_box(FmmTables *t, int p, int ws, int periodic, double L, int K, int lev);   /* md-sim-85 */
void fmmg_level_scales(FmmTables *t, double L);   /* free space: L changes per call */
void fmmg_free_tables(FmmTables *t);
#ifdef __cplusplus
}
#endif
#endif
