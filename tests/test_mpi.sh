#!/bin/sh
# md-sim-64: the MPI layer (docs/MULTI_GPU.txt, stage C) on the CPU backend. Every rank computes all
# forces (redundant), so the run must be byte-identical to the serial binary for any number of ranks;
# this checks what MPI adds around the physics:
#   - rank 0 alone writes the run folder; the other ranks' scratch folders are removed
#   - parameters and the initial state come from rank 0
#   - stops (test hook, rank 0's wall_limit) and periodic checkpoints happen at the same step on all
#     ranks, and the chain through restart.in reproduces the straight run
#   - a rank that drifts away is caught at the next output step
# usage: sh tests/test_mpi.sh [serial binary] [MPI binary]      (defaults ./md_sim ./md_sim_mpi)
#        MPIRUN="mpirun ..." or "srun ..." to change the launcher (default: mpirun --oversubscribe, as root
#        also --allow-run-as-root; -np / -n is added); NPS="2 3" the rank counts compared with the serial
#        run; the chains use 2 and 3 ranks (WL_NP=2 for an allocation with 2 tasks)
set -e
cd "$(dirname "$0")/.."
SER=${1:-./md_sim}
MPIB=${2:-./md_sim_mpi}
if [ -z "$MPIRUN" ]; then
    MPIRUN="mpirun --oversubscribe"
    [ "$(id -u)" = 0 ] && MPIRUN="$MPIRUN --allow-run-as-root"
fi
L() {   # L NP: the launcher for NP ranks (srun -n, mpirun/mpiexec -np)
    case "$MPIRUN" in srun*) echo "$MPIRUN -n $1" ;; *) echo "$MPIRUN -np $1" ;; esac
}
NPS=${NPS:-"2 3"}
D=output/_mpi_test${SLURM_JOB_ID:+_$SLURM_JOB_ID}   # md-sim-67: own folder per Slurm job
rm -rf $D && mkdir -p $D/tmp
export MD_MPI_RANK_TMP=$PWD/$D/tmp

mk() {   # mk NAME BASE_INPUT [extra lines...]
    name=$1; base=$2; shift 2
    { sed -e '/^num_steps=/d' -e '/^output_file=/d' -e '/^run_dir=/d' -e '/^output_interval=/d' -e '/^backend=/d' $base
      echo output_interval=10; echo moment_interval=20; echo moments=M02 M11 M20
      echo species0_drift=0.3,0,0; echo species1_drift=-0.3,0,0
      echo num_steps=${NSTEPS:-300}; echo run_root=$D; echo run_name=$name; echo dump_interval=100
      echo progress_seconds=-1; echo backend=cpu
      for x in "$@"; do echo "$x"; done; } > $D/$name.in
}
same_run() {   # same_run REF_NAME NAME: every CSV and every state file identical
    for f in timeseries.csv M02.csv M11.csv M20.csv moments_ref.csv; do
        cmp -s $D/$1/$1Data/$f $D/$2/$2Data/$f || { echo "FAIL: $f differs between $1 and $2"; diff $D/$1/$1Data/$f $D/$2/$2Data/$f | head -4; exit 1; }
    done
    for f in $(cd $D/$1/dump && ls state_step*.in); do
        cmp -s $D/$1/dump/$f $D/$2/dump/$f || { echo "FAIL: $f differs between $1 and $2"; exit 1; }
    done
    grep -q '^done' $D/$2/$2Data/status || { echo "FAIL: $2: status is not done"; exit 1; }
}
no_scratch() {
    left=$(ls $D/tmp | wc -l)
    [ "$left" -eq 0 ] || { echo "FAIL: $left scratch folder(s) of ranks > 0 left in $D/tmp: $(ls $D/tmp)"; exit 1; }
}

for base in input/params_backend_check.in input/params_backend_check_fmm.in; do
    tag=$(basename $base .in | sed 's/params_backend_check/b/')
    case $tag in *fmm*) NSTEPS=100 ;; *) NSTEPS=300 ;; esac    # the CPU FMM reference is slow
    mk ${tag}_ser $base
    $SER $D/${tag}_ser.in > $D/${tag}_ser.log
    mk ${tag}_np1 $base
    $(L 1) $MPIB $D/${tag}_np1.in > $D/${tag}_np1.log
    same_run ${tag}_ser ${tag}_np1
    for np in $NPS; do
        mk ${tag}_np$np $base
        $(L $np) $MPIB $D/${tag}_np$np.in > $D/${tag}_np$np.log
        grep -q "^MPI: $np ranks" $D/${tag}_np$np.log || { echo "FAIL: ${tag}_np$np: no 'MPI: $np ranks' line (binary without MPI?)"; exit 1; }
        same_run ${tag}_ser ${tag}_np$np
        n=$(find $D -maxdepth 1 -type d -name "${tag}_np$np*" | wc -l)
        [ "$n" -eq 1 ] || { echo "FAIL: ranks > 0 wrote run folders next to rank 0's: $(find $D -maxdepth 1 -type d -name "${tag}_np$np*")"; exit 1; }
        no_scratch
    done
    echo "  $tag: serial == MPI binary on 1 and $NPS ranks (all CSVs, state files), one run folder, scratch removed"
done

# chain by the test hook (the same on every rank), 2 ranks, against the straight serial run
NSTEPS=420
mk ch_ser input/params_backend_check.in
$SER $D/ch_ser.in > $D/ch_ser.log
mk ch input/params_backend_check.in
set +e
MD_TEST_STOP_EVERY=70 $(L 2) $MPIB $D/ch.in > $D/ch_1.log 2>> $D/ch.err; rc=$?
k=1
while [ $rc -eq 3 ] && [ $k -lt 40 ]; do
    k=$((k+1)); MD_TEST_STOP_EVERY=70 $(L 2) $MPIB $D/ch/chData/restart.in > $D/ch_$k.log 2>> $D/ch.err; rc=$?
done
set -e
[ $rc -eq 0 ] || { echo "FAIL: MPI chain (test stops) did not finish: rc=$rc after $k segments"; tail -n 5 $D/ch.err; exit 1; }
[ $k -eq 6 ] || { echo "FAIL: MPI chain: $k segments, expected 6 (stops at 70, 140, ..., 350)"; exit 1; }
same_run ch_ser ch
no_scratch
echo "  chain of $k segments (MD_TEST_STOP_EVERY=70) on 2 ranks == straight serial run"

# chain by rank 0's wall_limit with periodic checkpoints, 3 ranks: all ranks must stop at rank 0's step
NSTEPS=600
mk wl_ser input/params_backend_check.in
$SER $D/wl_ser.in > $D/wl_ser.log
mk wl input/params_backend_check.in wall_limit=${WL:-1.0} checkpoint_seconds=0.3
set +e
$(L ${WL_NP:-3}) $MPIB $D/wl.in > $D/wl_1.log 2>> $D/wl.err; rc=$?
k=1
while [ $rc -eq 3 ] && [ $k -lt 200 ]; do
    k=$((k+1)); $(L ${WL_NP:-3}) $MPIB $D/wl/wlData/restart.in > $D/wl_$k.log 2>> $D/wl.err; rc=$?
done
set -e
[ $rc -eq 0 ] || { echo "FAIL: MPI chain (wall_limit) did not finish: rc=$rc after $k segments"; tail -n 5 $D/wl.err; exit 1; }
[ $k -ge 2 ] || { echo "FAIL: wall_limit never stopped the 3-rank run (too fast; set WL smaller)"; exit 1; }
np=$(cat $D/wl_*.log | grep -c "periodic checkpoint at step" || true)
for f in timeseries.csv M02.csv M11.csv M20.csv moments_ref.csv; do
    cmp -s $D/wl_ser/wl_serData/$f $D/wl/wlData/$f || { echo "FAIL: wall_limit chain on 3 ranks: $f differs"; exit 1; }
done
no_scratch
echo "  chain of $k segments (rank 0's wall_limit, $np periodic checkpoints) on ${WL_NP:-3} ranks == straight serial run"

# a rank that drifts (last bit of one velocity) must be caught at the first output step
NSTEPS=50
mk dv input/params_backend_check.in
set +e
MD_TEST_MPI_DIVERGE=1 $(L 2) $MPIB $D/dv.in > $D/dv.log 2> $D/dv.err; rc=$?
set -e
[ $rc -ne 0 ] || { echo "FAIL: a diverging rank was not detected"; exit 1; }
grep -q "no longer hold the same state at step 0" $D/dv.err || { echo "FAIL: no divergence message at step 0"; cat $D/dv.err | head -5; exit 1; }
echo "  a rank changed in the last bit of one velocity: stopped at step 0 (rc=$rc)"
rm -rf $D/tmp/*
# md-sim-67: the point-to-point exchange of the GPU FMM (chunked) == MPI_Allgatherv, on 2 ranks
if [ -x tests/test_mpi_exchange ]; then
    $(L 2) tests/test_mpi_exchange | sed 's/^/  /'
    $(L 2) tests/test_mpi_exchange > /dev/null || { echo "FAIL: point-to-point exchange"; exit 1; }
fi
echo "PASS: MPI layer (CPU backend): byte-identical to the serial binary on 1-3 ranks, chains (test stops, rank 0's wall_limit, periodic checkpoints), divergence check"
