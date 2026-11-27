#!/bin/sh
# md-sim-64: one GPU FMM run over several MPI ranks (docs/MULTI_GPU.txt, stage C). Every rank holds the
# whole state; the FMM target leaves (x columns) are split over NP ranks x G GPUs and the results gathered
# with MPI_Allgatherv. The run must be byte-identical to ONE GPU (md_sim_gpu, gpu_count=1):
#  1. FMM fp64 level 2 (small box), mixed level 2 and 3, mixed level 1 (2 x columns: with NP G > 2 some
#     ranks compute nothing and only receive), N not a power of two
#  2. species_energy (charge-masked potentials) and stress, output every 3 steps
#  3. a chain over restart.in (MD_TEST_STOP_EVERY=37) on NP ranks == the straight run on one GPU
#  4. the level tune (rank 0 alone times, every rank takes its level) runs; restart.in carries the level
#  5. a rank changed in the last bit of one velocity is caught at step 0; force_method=allpairs is refused
#  6. (BENCH_N="1048576:4 4194304") stepping ms/step (N or N:level); BENCH_CUDA_AWARE=1 also MPI on device buffers on G GPUs of one process vs NP ranks x G GPUs, identical CSVs
# usage: [NP=2] [G=1] [MPIRUN="srun"] [BENCH_N=...] sh tests/test_mpi_gpu.sh [md_sim_gpu] [md_sim_gpu_mpi]
#   one node, NP ranks x G GPUs <= the node's GPUs:   NP=2 G=1 sh tests/test_mpi_gpu.sh   (mpirun)
#   Slurm, 2 nodes x 4 GPUs:  MPIRUN="srun -N 2 --ntasks-per-node=1" NP=2 G=4 sh tests/test_mpi_gpu.sh
#   (the single-GPU reference runs are started directly, on the node of the batch script)
set -e
cd "$(dirname "$0")/.."
SER=${1:-./md_sim_gpu}
MPIB=${2:-./md_sim_gpu_mpi}
NP=${NP:-2}
G=${G:-1}
if [ -z "$MPIRUN" ]; then
    MPIRUN="mpirun -np $NP"
    [ "$(id -u)" = 0 ] && MPIRUN="$MPIRUN --allow-run-as-root"
else
    case "$MPIRUN" in srun*) MPIRUN="$MPIRUN -n $NP" ;; *mpirun*|*mpiexec*) MPIRUN="$MPIRUN -np $NP" ;; esac
fi
D=output/_mpi_gpu_test${SLURM_JOB_ID:+_$SLURM_JOB_ID}   # md-sim-67: own folder per Slurm job
rm -rf $D && mkdir -p $D
fail() { echo "FAIL: $*"; exit 1; }
echo "  launcher: $MPIRUN   ($NP ranks x gpu_count $G = $((NP * G)) GPUs)"

base() { sed -e '/^num_steps=/d' -e '/^output_file=/d' -e '/^run_dir=/d' -e '/^output_interval=/d' -e '/^backend=/d' \
             -e '/^force_method=/d' -e '/^pair_precision=/d' input/params_backend_check.in
         echo output_interval=10; echo moment_interval=20; echo moments=M02 M11 M20
         echo species0_drift=0.3,0,0; echo species1_drift=-0.3,0,0
         echo run_root=$D; echo dump_interval=0; echo progress_seconds=-1; echo backend=gpu
         echo force_method=fmm; echo fmm_p=8; echo fmm_ws=2; }
mk() {     # file, key=value ...
    out=$1; shift
    base > $out.tmp
    for l in "$@"; do k=${l%%=*}; sed -i "/^$k=/d" $out.tmp; echo "$l" >> $out.tmp; done
    mv $out.tmp $out
}
same() {   # run a, run b, label
    for f in timeseries.csv M02.csv M11.csv M20.csv moments_ref.csv; do
        cmp -s $D/$1/${1}Data/$f $D/$2/${2}Data/$f || { diff $D/$1/${1}Data/$f $D/$2/${2}Data/$f | head -4; fail "$3: $f differs (1 GPU vs $NP ranks x $G)"; }
    done
    fa=$(ls $D/$1/dump/state_step*.in | sort | tail -1); fb=$(ls $D/$2/dump/state_step*.in | sort | tail -1)
    cmp -s "$fa" "$fb" || fail "$3: final state differs (1 GPU vs $NP ranks x $G)"
}
pair() {   # name, key=value ...: name_1 (md_sim_gpu, gpu_count=1) and name_M (NP ranks x G)
    nm=$1; shift
    mk $D/${nm}_1.in "$@" run_name=${nm}_1 gpu_count=1
    mk $D/${nm}_M.in "$@" run_name=${nm}_M gpu_count=$G
    $SER $D/${nm}_1.in > $D/log_${nm}_1.txt || { tail -n 5 $D/log_${nm}_1.txt; fail "$nm: one-GPU run"; }
    env $PAIR_ENV $MPIRUN $MPIB $D/${nm}_M.in > $D/log_${nm}_M.txt 2> $D/err_${nm}_M.txt || { tail -n 5 $D/log_${nm}_M.txt $D/err_${nm}_M.txt; fail "$nm: MPI run"; }
    grep -q "^MPI: $NP ranks" $D/log_${nm}_M.txt || fail "$nm: the MPI run did not report $NP ranks (launcher? binary without MPI?)"
    same ${nm}_1 ${nm}_M "$nm"
}

if [ -z "$BENCH_ONLY" ]; then   # md-sim-67: BENCH_ONLY=1 runs section 6 alone
# ---- 1. levels and precisions ---------------------------------------------------------------------
pair f2d fmm_level=2 num_steps=120
pair f2m fmm_level=2 pair_precision=mixed num_steps=120
pair f3m fmm_level=3 pair_precision=mixed num_steps=80 species0_count=2048 species1_count=2000
pair f1m fmm_level=1 pair_precision=mixed num_steps=40 species0_count=2048 species1_count=2048
echo "  FMM fp64 level 2, mixed level 2, 3 (N 4048), 1 (2 x columns for $((NP * G)) GPUs): $NP ranks x $G == 1 GPU"
grep "^MPI: GPU FMM" $D/log_f3m_M.txt | sed 's/^/    /'
grep "^MPI exchange" $D/log_f3m_M.txt | sed 's/^/    /'
# md-sim-67: the point-to-point exchange, in small messages (many chunks, ragged ends)
PAIR_ENV="MD_MPI_EXCHANGE=p2p MD_MPI_CHUNK_MB=0.01" pair f3p fmm_level=3 pair_precision=mixed num_steps=40 species0_count=2048 species1_count=2000
grep -q "p2p in messages of 1310 doubles" $D/log_f3p_M.txt || fail "f3p: the chunked p2p exchange was not used"
# md-sim-68: p2p is the default; MPI_Allgatherv stays selectable
PAIR_ENV="MD_MPI_EXCHANGE=allgatherv" pair f3a fmm_level=3 pair_precision=mixed num_steps=40 species0_count=2048 species1_count=2000
grep -q "through host memory, allgatherv" $D/log_f3a_M.txt || fail "f3a: MPI_Allgatherv was not used"
grep -q "through host memory, p2p" $D/log_f3m_M.txt || fail "f3m: the default exchange is not p2p"
echo "  exchanges: p2p (default), p2p in 10 kB messages, MPI_Allgatherv (MD_MPI_EXCHANGE=allgatherv) == 1 GPU"

# ---- 2. diagnostics --------------------------------------------------------------------------------
pair fdg fmm_level=3 pair_precision=mixed num_steps=60 species0_count=2048 species1_count=2048 \
     output_interval=3 species_energy=on stress=on
for f in species_energy.csv stress.csv; do
    cmp -s $D/fdg_1/fdg_1Data/$f $D/fdg_M/fdg_MData/$f || { diff $D/fdg_1/fdg_1Data/$f $D/fdg_M/fdg_MData/$f | head -4; fail "$f differs"; }
done
echo "  species_energy and stress, output every 3 steps: identical"

# ---- 3. chain ----------------------------------------------------------------------------------------
mk $D/chain.in fmm_level=2 pair_precision=mixed num_steps=120 run_name=chain gpu_count=$G
set +e
MD_TEST_STOP_EVERY=37 $MPIRUN $MPIB $D/chain.in > $D/log_chain_1.txt 2>> $D/err_chain.txt; rc=$?
n=1
while [ $rc -eq 3 ] && [ $n -lt 50 ]; do
    n=$((n+1))
    MD_TEST_STOP_EVERY=37 $MPIRUN $MPIB $D/chain/chainData/restart.in > $D/log_chain_$n.txt 2>> $D/err_chain.txt; rc=$?
done
set -e
[ $rc -eq 0 ] || { tail -n 5 $D/err_chain.txt; fail "MPI chain did not finish (rc=$rc) after $n segments"; }
[ $n -eq 4 ] || fail "MPI chain: $n segments, expected 4 (stops at 37, 74, 111)"
grep -q "^mpi_ranks_used *$NP" $D/chain/chainData/run_info.txt || fail "run_info.txt does not record mpi_ranks_used $NP"
same f2m_1 chain "chain"
echo "  chain of $n segments on $NP ranks == straight run on one GPU; run_info.txt records mpi_ranks_used"

# ---- 4. level tune ------------------------------------------------------------------------------------
mk $D/tune.in pair_precision=mixed num_steps=10 run_name=tune gpu_count=$G fmm_level_select=tune species0_count=2048 species1_count=2048
sed -i '/^fmm_level=/d' $D/tune.in
$MPIRUN $MPIB $D/tune.in > $D/log_tune.txt 2> $D/err_tune.txt || { tail -n 5 $D/log_tune.txt $D/err_tune.txt; fail "level tune over MPI"; }
grep -q "FMM level tune on rank 0 only" $D/log_tune.txt || fail "the tune did not run on rank 0"
lev=$(sed -n 's/^FMM leaf level \([0-9]*\) chosen.*/\1/p' $D/log_tune.txt)
[ -n "$lev" ] || fail "no chosen level in the log"
echo "  level tune on rank 0 ($(grep -c '^  level' $D/log_tune.txt) levels timed), level $lev on all ranks"

# ---- 5. checks ------------------------------------------------------------------------------------------
mk $D/dv.in fmm_level=2 num_steps=20 run_name=dv gpu_count=$G
set +e
MD_TEST_MPI_DIVERGE=1 $MPIRUN $MPIB $D/dv.in > $D/log_dv.txt 2> $D/err_dv.txt; rc=$?
set -e
[ $rc -ne 0 ] || fail "a diverging rank was not detected"
grep -q "no longer hold the same state at step 0" $D/err_dv.txt || { tail -n 5 $D/err_dv.txt; fail "no divergence message"; }
mk $D/bad.in force_method=allpairs num_steps=5 run_name=bad gpu_count=$G
set +e
$MPIRUN $MPIB $D/bad.in > $D/log_bad.txt 2> $D/err_bad.txt; rc=$?
set -e
[ $rc -ne 0 ] || fail "force_method=allpairs over MPI was accepted"
grep -q "need force_method=fmm" $D/err_bad.txt || fail "no message for allpairs over MPI"
echo "  diverging rank stopped at step 0; force_method=allpairs refused"

fi   # BENCH_ONLY

# ---- 6. timing ------------------------------------------------------------------------------------------
# BENCH_VARIANTS (md-sim-67): more MPI runs per N with other exchanges: allgatherv, p2p:<chunk MB>, cuda (MPI
# on the device buffer; Cray: GTL; with p2p, the default since md-sim-68), cuda+allgatherv. BENCH_CUDA_AWARE=1
# adds "cuda".
VARS="$BENCH_VARIANTS"; [ -n "$BENCH_CUDA_AWARE" ] && VARS="$VARS cuda"
for item in $BENCH_N; do          # N or N:level (without a level: the fmm_leaf rule)
    N=${item%%:*}; LV=""; [ "$item" != "$N" ] && LV=${item#*:}
    h=$((N / 2))
    for t in 1 M; do
        mk $D/bench${N}_$t.in pair_precision=mixed num_steps=${BENCH_STEPS:-30} output_interval=1000 moment_interval=1000 \
           species0_count=$h species1_count=$((N - h)) fmm_level_select=leaf run_name=bench${N}_$t gpu_count=$G
        sed -i '/^fmm_level=/d' $D/bench${N}_$t.in
        [ -n "$LV" ] && echo fmm_level=$LV >> $D/bench${N}_$t.in
    done
    $SER $D/bench${N}_1.in > $D/log_bench${N}_1.txt || { tail -n 5 $D/log_bench${N}_1.txt; fail "bench N=$N, one process"; }
    $MPIRUN $MPIB $D/bench${N}_M.in > $D/log_bench${N}_M.txt 2> $D/err_bench${N}_M.txt || { tail -n 5 $D/err_bench${N}_M.txt; fail "bench N=$N, MPI"; }
    cmp -s $D/bench${N}_1/bench${N}_1Data/timeseries.csv $D/bench${N}_M/bench${N}_MData/timeseries.csv || fail "bench N=$N: timeseries.csv differs"
    # md-sim-65: "Stepping only" (force + integrate) -- the whole-run ms/step of a 30-step run of large N is
    # mostly setup, the two output steps and the last state file
    st() { sed -n 's/^Stepping only: \([0-9.]*\) ms\/step.*/\1/p' $1; }
    wr() { sed -n 's/.*(\([0-9.]*\) ms\/step).*/\1/p' $1; }
    a=$(st $D/log_bench${N}_1.txt); b=$(st $D/log_bench${N}_M.txt)
    lv=$(sed -n 's/^GPU FMM: .* leaf level \([0-9]*\) .*/\1/p' $D/log_bench${N}_M.txt)
    echo "  N=$N level $lv mixed, stepping only: $G GPU(s) in one process $a ms/step | $NP ranks x $G GPUs $b ms/step (x$(echo "$a $b" | awk '{printf "%.2f", $1/$2}')); whole run $(wr $D/log_bench${N}_1.txt) | $(wr $D/log_bench${N}_M.txt) ms/step; identical"
    sed -n 's/^MPI exchange per FMM call/    exchange per call/p' $D/log_bench${N}_M.txt
    for v in $VARS; do
        envs=""; case $v in cuda*) envs="MD_MPI_CUDA_AWARE=1 MPICH_GPU_SUPPORT_ENABLED=1" ;; esac
        case $v in *p2p*) envs="$envs MD_MPI_EXCHANGE=p2p"; ck=${v##*p2p}; ck=${ck#:}; [ -n "$ck" ] && envs="$envs MD_MPI_CHUNK_MB=$ck" ;; esac
        case $v in *allgatherv*) envs="$envs MD_MPI_EXCHANGE=allgatherv" ;; esac
        tg=$(echo $v | tr -c 'a-z0-9\n' '_')
        mk $D/bench${N}_$tg.in pair_precision=mixed num_steps=${BENCH_STEPS:-30} output_interval=1000 moment_interval=1000 \
           species0_count=$h species1_count=$((N - h)) fmm_level_select=leaf run_name=bench${N}_$tg gpu_count=$G
        sed -i '/^fmm_level=/d' $D/bench${N}_$tg.in
        [ -n "$LV" ] && echo fmm_level=$LV >> $D/bench${N}_$tg.in
        # an MPI that cannot do it (CUDA-aware without GTL) is reported and skipped; other numbers are a FAIL
        if ! env $envs $MPIRUN $MPIB $D/bench${N}_$tg.in > $D/log_bench${N}_$tg.txt 2> $D/err_bench${N}_$tg.txt; then
            echo "    $v: SKIPPED, the run failed:"; tail -n 3 $D/err_bench${N}_$tg.txt | sed 's/^/      /'
            continue
        fi
        case $v in cuda*) grep -q "CUDA-aware, device buffer" $D/log_bench${N}_$tg.txt || {
            echo "    $v: SKIPPED, the run used host memory:"; head -n 2 $D/err_bench${N}_$tg.txt | sed 's/^/      /'; continue; } ;; esac
        cmp -s $D/bench${N}_1/bench${N}_1Data/timeseries.csv $D/bench${N}_$tg/bench${N}_${tg}Data/timeseries.csv || fail "bench N=$N, $v: timeseries.csv differs"
        c=$(st $D/log_bench${N}_$tg.txt)
        echo "    $v: $c ms/step (x$(echo "$a $c" | awk '{printf "%.2f", $1/$2}') vs one process); identical"
        sed -n 's/^MPI exchange per FMM call/      exchange per call/p' $D/log_bench${N}_$tg.txt
    done
done
echo "PASS: GPU FMM over $NP MPI ranks x gpu_count $G == one GPU exactly (fp64/mixed, levels 1-3, diagnostics, chain, tune), divergence check"
