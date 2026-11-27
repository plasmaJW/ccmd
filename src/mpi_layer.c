/* md-sim-64: thin MPI layer (include/mpi_layer.h). Stubs without -DMD_HAVE_MPI. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "mpi_layer.h"

#ifdef MD_HAVE_MPI
#include <mpi.h>

static int g_rank = 0, g_size = 1, g_lrank = 0, g_lsize = 1, g_on = 0;

int md_mpi_init(int *argc, char ***argv)
{
    int prov = 0;
    if (MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &prov) != MPI_SUCCESS) return -1;
    g_on = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, g_rank, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &g_lrank);
    MPI_Comm_size(node, &g_lsize);
    MPI_Comm_free(&node);
    return 0;
}
void md_mpi_finalize(void) { if (g_on) MPI_Finalize(); g_on = 0; }
int  md_mpi_rank(void) { return g_rank; }
int  md_mpi_size(void) { return g_size; }
int  md_mpi_local_rank(void) { return g_lrank; }
int  md_mpi_local_size(void) { return g_lsize; }
int  md_mpi_compiled(void) { return 1; }
int  md_mpi_bcast_int(int v) { if (g_size > 1) MPI_Bcast(&v, 1, MPI_INT, 0, MPI_COMM_WORLD); return v; }
int  md_mpi_max_int(int v) { int m = v; if (g_size > 1) MPI_Allreduce(&v, &m, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD); return m; }
double md_mpi_bcast_double(double v) { if (g_size > 1) MPI_Bcast(&v, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD); return v; }
int md_mpi_bcast_bytes(void *buf, size_t bytes)
{
    if (g_size <= 1 || bytes == 0) return 0;
    const size_t chunk = (size_t)1 << 30;
    for (size_t o = 0; o < bytes; o += chunk) {
        size_t m = bytes - o < chunk ? bytes - o : chunk;
        if (MPI_Bcast((char *)buf + o, (int)m, MPI_BYTE, 0, MPI_COMM_WORLD) != MPI_SUCCESS) return -1;
    }
    return 0;
}
int md_mpi_allgatherv_d(double *buf, const long long *off, const long long *cnt)
{
    if (g_size <= 1) return 0;
    int *rc = (int *)malloc(sizeof(int) * g_size), *dp = (int *)malloc(sizeof(int) * g_size);
    for (int r = 0; r < g_size; r++) {
        if (off[r] + cnt[r] > 2147483647LL) {
            fprintf(stderr, "Error: md_mpi_allgatherv_d: %lld doubles exceed the int counts of MPI "
                            "(N > ~5e8 particles)\n", off[r] + cnt[r]);
            free(rc); free(dp);
            return -1;
        }
        rc[r] = (int)cnt[r]; dp[r] = (int)off[r];
    }
    int e = MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, buf, rc, dp, MPI_DOUBLE, MPI_COMM_WORLD);
    free(rc); free(dp);
    return e == MPI_SUCCESS ? 0 : -1;
}
int md_mpi_exchange_p2p_d(double *buf, const long long *off, const long long *cnt, long long chunk)
{
    if (g_size <= 1) return 0;
    const long long cmax = 1LL << 30;
    if (chunk <= 0 || chunk > cmax) chunk = cmax;
    long long nmsg = 0;
    for (int r = 0; r < g_size; r++) nmsg += (cnt[r] + chunk - 1) / chunk;
    nmsg *= 2;                              /* upper bound: all receives + own part to each peer */
    nmsg += (long long)g_size * ((cnt[g_rank] + chunk - 1) / chunk);
    MPI_Request *rq = (MPI_Request *)malloc(sizeof(MPI_Request) * (size_t)(nmsg > 0 ? nmsg : 1));
    if (!rq) return -1;
    int nr = 0, e = MPI_SUCCESS;
    for (int r = 0; r < g_size && e == MPI_SUCCESS; r++) {
        if (r == g_rank) continue;
        for (long long o = 0; o < cnt[r] && e == MPI_SUCCESS; o += chunk) {
            long long m = cnt[r] - o < chunk ? cnt[r] - o : chunk;
            e = MPI_Irecv(buf + off[r] + o, (int)m, MPI_DOUBLE, r, (int)(o / chunk) & 0x7fff, MPI_COMM_WORLD, &rq[nr++]);
        }
    }
    for (int k = 1; k < g_size && e == MPI_SUCCESS; k++) {   /* peers in a rotated order: not all to rank 0 first */
        int r = (g_rank + k) % g_size;
        for (long long o = 0; o < cnt[g_rank] && e == MPI_SUCCESS; o += chunk) {
            long long m = cnt[g_rank] - o < chunk ? cnt[g_rank] - o : chunk;
            e = MPI_Isend(buf + off[g_rank] + o, (int)m, MPI_DOUBLE, r, (int)(o / chunk) & 0x7fff, MPI_COMM_WORLD, &rq[nr++]);
        }
    }
    if (e == MPI_SUCCESS) e = MPI_Waitall(nr, rq, MPI_STATUSES_IGNORE);
    free(rq);
    return e == MPI_SUCCESS ? 0 : -1;
}

int md_mpi_same_double(double v)
{
    if (g_size <= 1) return 1;
    uint64_t b, lo, hi;
    memcpy(&b, &v, sizeof(b));
    MPI_Allreduce(&b, &lo, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&b, &hi, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
    return lo == hi;
}
void md_mpi_barrier(void) { if (g_size > 1) MPI_Barrier(MPI_COMM_WORLD); }
void md_mpi_abort(int code) { if (g_on && g_size > 1) MPI_Abort(MPI_COMM_WORLD, code); exit(code); }

#else   /* one process */

int  md_mpi_init(int *argc, char ***argv) { (void)argc; (void)argv; return 0; }
void md_mpi_finalize(void) {}
int  md_mpi_rank(void) { return 0; }
int  md_mpi_size(void) { return 1; }
int  md_mpi_local_rank(void) { return 0; }
int  md_mpi_local_size(void) { return 1; }
int  md_mpi_compiled(void) { return 0; }
int  md_mpi_bcast_int(int v) { return v; }
int  md_mpi_max_int(int v) { return v; }
double md_mpi_bcast_double(double v) { return v; }
int  md_mpi_bcast_bytes(void *buf, size_t bytes) { (void)buf; (void)bytes; return 0; }
int  md_mpi_allgatherv_d(double *buf, const long long *off, const long long *cnt) { (void)buf; (void)off; (void)cnt; return 0; }
int  md_mpi_exchange_p2p_d(double *buf, const long long *off, const long long *cnt, long long chunk) { (void)buf; (void)off; (void)cnt; (void)chunk; return 0; }
int  md_mpi_same_double(double v) { (void)v; return 1; }
void md_mpi_barrier(void) {}
void md_mpi_abort(int code) { exit(code); }

#endif
