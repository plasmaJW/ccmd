#ifndef MPI_LAYER_H
#define MPI_LAYER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* md-sim-64: one run over several processes (normally one per node), docs/MULTI_GPU.txt stage C.
 *
 * Replicated data: every rank holds the whole state, integrates it and computes the diagnostics in
 * exactly the same way, so all ranks stay bit-identical; only rank 0 writes the real run folder (the
 * other ranks write into a private scratch folder that is removed at the end). The GPU FMM splits the
 * target leaves over (ranks x gpu_count) GPUs and gathers the results with md_mpi_allgatherv_d.
 * Decisions that depend on the clock (wall_limit, signals, periodic checkpoints, the FMM level tune)
 * are taken by rank 0 and broadcast.
 *
 * Built with -DMD_HAVE_MPI (make md_sim_mpi / md_sim_gpu_mpi) these call MPI; otherwise they are stubs
 * for one process (rank 0 of 1) and the binaries behave exactly as before. */

int    md_mpi_init(int *argc, char ***argv);
void   md_mpi_finalize(void);
int    md_mpi_rank(void);
int    md_mpi_size(void);
int    md_mpi_local_rank(void);      /* rank among the processes of the same node */
int    md_mpi_local_size(void);
int    md_mpi_bcast_int(int v);      /* returns rank 0's v on every rank */
int    md_mpi_max_int(int v);        /* maximum of v over the ranks */
double md_mpi_bcast_double(double v);
int    md_mpi_bcast_bytes(void *buf, size_t bytes);         /* from rank 0, in chunks of 1 GB */
/* buf[4n] doubles on the host: rank r owns doubles [off[r], off[r] + cnt[r]); afterwards every rank has
 * every part (MPI_Allgatherv in place). off/cnt for all ranks, in doubles. */
int    md_mpi_allgatherv_d(double *buf, const long long *off, const long long *cnt);
/* md-sim-67: the same result as md_mpi_allgatherv_d, by point-to-point messages: every rank posts receives
 * of every other rank's part and sends its own part to all at once (MPI_Irecv/MPI_Isend, MPI_Waitall),
 * each part in messages of at most chunk doubles (chunk <= 0: one message per part, < 2^31 doubles). */
int    md_mpi_exchange_p2p_d(double *buf, const long long *off, const long long *cnt, long long chunk);
/* 1 if v (bit pattern) is the same on every rank; collective */
int    md_mpi_same_double(double v);
void   md_mpi_barrier(void);
void   md_mpi_abort(int code);
int    md_mpi_compiled(void);        /* 1 if built with MPI */

#ifdef __cplusplus
}
#endif

#endif /* MPI_LAYER_H */
