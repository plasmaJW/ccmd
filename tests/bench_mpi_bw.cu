/* md-sim-67: MPI bandwidth between the ranks (normally one per node) for the exchange of the GPU FMM
 * results (docs/MULTI_GPU.txt, stage C). For every buffer kind and total size S (the whole result array,
 * split evenly over the ranks) it times
 *   allgatherv   MPI_Allgatherv in place (what md-sim-64..66 use)
 *   p2p          MPI_Irecv/MPI_Isend of the whole parts to all peers at once (MD_MPI_EXCHANGE=p2p)
 *   p2p chunk    the same in messages of BW_CHUNK_MB (default 8) MB
 *   pair         2 ranks only: rank 0 -> rank 1 one way, and both ways at once (S / 2 each)
 * Buffer kinds: malloc (host), pinned (cudaMallocHost), and device (cudaMalloc; only with BW_DEVICE=1
 * and a CUDA-aware MPI, e.g. Cray MPICH + GTL + MPICH_GPU_SUPPORT_ENABLED=1).
 * Prints the median of BW_REPS (default 5) and the received bandwidth per rank, S (P - 1) / P / t.
 * usage: srun -N 2 --ntasks-per-node=1 ./tests/bench_mpi_bw [S_MB ...]    (default 64 256 512)
 * Build: make tests/bench_mpi_bw (same MPI settings as md_sim_gpu_mpi). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <cuda_runtime.h>

static int P, me;

static double median(double *v, int n)
{
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && v[j] < v[j - 1]; j--) { double t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
    return v[n / 2];
}

static void p2p(double *buf, const int *off, const int *cnt, long long chunk)
{
    int maxreq = 0;
    for (int r = 0; r < P; r++) maxreq += (int)((cnt[r] + chunk - 1) / chunk) * (r == me ? P : 1);
    MPI_Request *rq = (MPI_Request *)malloc(sizeof(MPI_Request) * (maxreq + 1));
    int nr = 0;
    for (int r = 0; r < P; r++) {
        if (r == me) continue;
        for (long long o = 0; o < cnt[r]; o += chunk) {
            int m = (int)(cnt[r] - o < chunk ? cnt[r] - o : chunk);
            MPI_Irecv(buf + off[r] + o, m, MPI_DOUBLE, r, (int)(o / chunk) & 0x7fff, MPI_COMM_WORLD, &rq[nr++]);
        }
    }
    for (int k = 1; k < P; k++) {
        int r = (me + k) % P;
        for (long long o = 0; o < cnt[me]; o += chunk) {
            int m = (int)(cnt[me] - o < chunk ? cnt[me] - o : chunk);
            MPI_Isend(buf + off[me] + o, m, MPI_DOUBLE, r, (int)(o / chunk) & 0x7fff, MPI_COMM_WORLD, &rq[nr++]);
        }
    }
    MPI_Waitall(nr, rq, MPI_STATUSES_IGNORE);
    free(rq);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &me);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    char host[MPI_MAX_PROCESSOR_NAME]; int hl;
    MPI_Get_processor_name(host, &hl);
    if (P < 2) { if (me == 0) fprintf(stderr, "bench_mpi_bw needs >= 2 ranks\n"); MPI_Finalize(); return 1; }
    int ndev = 0; cudaGetDeviceCount(&ndev);
    if (ndev > 0) cudaSetDevice(0);
    const int reps = getenv("BW_REPS") ? atoi(getenv("BW_REPS")) : 5;
    const double chunk_mb = getenv("BW_CHUNK_MB") ? atof(getenv("BW_CHUNK_MB")) : 8.0;
    const int use_dev = getenv("BW_DEVICE") && atoi(getenv("BW_DEVICE")) > 0 && ndev > 0;
    double sizes[16]; int ns = 0;
    for (int i = 1; i < argc && ns < 16; i++) sizes[ns++] = atof(argv[i]);
    if (ns == 0) { sizes[0] = 64; sizes[1] = 256; sizes[2] = 512; ns = 3; }
    if (me == 0) {
        printf("MPI bandwidth, %d ranks (rank 0 on %s), median of %d; GB/s = bytes received per rank / time\n", P, host, reps);
        const char *v[] = { "MPICH_GPU_SUPPORT_ENABLED", "FI_PROVIDER", "FI_CXI_RDZV_THRESHOLD", "MPICH_OFI_NIC_POLICY", "SLURM_CPUS_PER_TASK", NULL };
        for (int i = 0; v[i]; i++) if (getenv(v[i])) printf("  %s=%s\n", v[i], getenv(v[i]));
    }
    for (int kind = 0; kind < 3; kind++) {
        if (kind == 2 && !use_dev) continue;
        const char *kn = kind == 0 ? "malloc" : kind == 1 ? "pinned" : "device";
        for (int si = 0; si < ns; si++) {
            const long long S = (long long)(sizes[si] * 1048576.0);
            const long long nd = S / 8;
            int *off = (int *)malloc(sizeof(int) * P), *cnt = (int *)malloc(sizeof(int) * P);
            for (int r = 0; r < P; r++) { off[r] = (int)(nd * r / P); cnt[r] = (int)(nd * (r + 1) / P) - off[r]; }
            double *buf = NULL;
            if (kind == 0) buf = (double *)malloc(sizeof(double) * nd);
            else if (kind == 1) { if (cudaMallocHost(&buf, sizeof(double) * nd) != cudaSuccess) buf = NULL; }
            else if (cudaMalloc(&buf, sizeof(double) * nd) != cudaSuccess) buf = NULL;
            int ok = buf != NULL, all_ok;
            MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            if (!all_ok) { if (me == 0) printf("  %s %.0f MB: allocation failed\n", kn, sizes[si]); continue; }
            if (kind < 2) memset(buf, 0, sizeof(double) * nd); else cudaMemset(buf, 0, sizeof(double) * nd);
            const double recv = (double)(nd - cnt[me]) * 8.0;
            double t[64];
            const int nrep = reps < 64 ? reps : 64;
            const long long chunk = (long long)(chunk_mb * 1048576.0 / 8.0);
            for (int test = 0; test < 5; test++) {
                if (test >= 3 && P != 2) continue;
                for (int k = -1; k < nrep; k++) {   /* k = -1: warm-up (registration) */
                    MPI_Barrier(MPI_COMM_WORLD);
                    double t0 = MPI_Wtime();
                    if (test == 0) MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, buf, cnt, off, MPI_DOUBLE, MPI_COMM_WORLD);
                    else if (test == 1) p2p(buf, off, cnt, 1LL << 30);
                    else if (test == 2) p2p(buf, off, cnt, chunk > 0 ? chunk : (1LL << 30));
                    else if (test == 3) {    /* one way, S/2 */
                        if (me == 0) MPI_Send(buf, cnt[0], MPI_DOUBLE, 1, 7, MPI_COMM_WORLD);
                        else MPI_Recv(buf, cnt[0], MPI_DOUBLE, 0, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    } else {                 /* both ways at once */
                        MPI_Request q[2];
                        int o = 1 - me;
                        MPI_Irecv(buf + off[o], cnt[o], MPI_DOUBLE, o, 8, MPI_COMM_WORLD, &q[0]);
                        MPI_Isend(buf + off[me], cnt[me], MPI_DOUBLE, o, 8, MPI_COMM_WORLD, &q[1]);
                        MPI_Waitall(2, q, MPI_STATUSES_IGNORE);
                    }
                    double dt = MPI_Wtime() - t0, mx;
                    MPI_Allreduce(&dt, &mx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                    if (k >= 0) t[k] = mx;
                }
                double tm = median(t, nrep);
                double by = (test == 3) ? (double)cnt[0] * 8.0 : recv;
                const char *tn[] = { "allgatherv", "p2p", "p2p chunk", "pair 1-way", "pair 2-way" };
                if (me == 0) {
                    char lab[48];
                    if (test == 2) snprintf(lab, sizeof(lab), "p2p %.0f MB chunks", chunk_mb); else snprintf(lab, sizeof(lab), "%s", tn[test]);
                    printf("  %-6s S %5.0f MB  %-18s %8.2f ms  %6.2f GB/s\n", kn, sizes[si], lab, 1e3 * tm, by / tm / 1e9);
                }
            }
            if (kind == 0) free(buf); else if (kind == 1) cudaFreeHost(buf); else cudaFree(buf);
            free(off); free(cnt);
        }
    }
    MPI_Finalize();
    return 0;
}
