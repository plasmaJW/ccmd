/* md-sim-67: md_mpi_exchange_p2p_d (chunked point-to-point) == md_mpi_allgatherv_d, ragged parts, an empty
 * part, chunks that do not divide the parts. Build: make tests/test_mpi_exchange (mpicc); run with 2-4 ranks. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mpi_layer.h"

int main(int argc, char **argv)
{
    if (md_mpi_init(&argc, &argv) != 0) return 1;
    const int P = md_mpi_size(), me = md_mpi_rank();
    long long *off = malloc(sizeof(long long) * P), *cnt = malloc(sizeof(long long) * P), n = 0;
    for (int r = 0; r < P; r++) { cnt[r] = (r == 1) ? 0 : 4 * (1000 + 777 * r); off[r] = n; n += cnt[r]; }
    double *a = malloc(sizeof(double) * n), *b = malloc(sizeof(double) * n);
    int bad = 0;
    long long chunks[] = { 0, 1, 7, 1000, 100000 };
    for (int t = 0; t < 5; t++) {
        for (long long i = 0; i < n; i++) a[i] = b[i] = -1.0;
        for (long long i = off[me]; i < off[me] + cnt[me]; i++) a[i] = b[i] = 1e6 * me + (double)i + 0.25;
        if (md_mpi_allgatherv_d(a, off, cnt) || md_mpi_exchange_p2p_d(b, off, cnt, chunks[t])) bad = 1;
        if (memcmp(a, b, sizeof(double) * n)) bad = 1;
        for (int r = 0; r < P; r++)
            for (long long i = off[r]; i < off[r] + cnt[r]; i++)
                if (a[i] != 1e6 * r + (double)i + 0.25) bad = 1;
    }
    bad = md_mpi_max_int(bad);
    if (me == 0) printf("%s: point-to-point exchange (chunks 0, 1, 7, 1000, 1e5 doubles) == MPI_Allgatherv on %d ranks\n",
                        bad ? "FAIL" : "PASS", P);
    md_mpi_finalize();
    return bad;
}
