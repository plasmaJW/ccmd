#!/bin/sh
# Node failure (md-sim-39): a run with checkpoint_seconds is killed with SIGKILL
# (no signal handler runs, as when a node dies). Its status must then say
# "incomplete", and the
# continuation must give CSVs IDENTICAL to a straight run: the rows the dead run
# wrote after its last periodic checkpoint are dropped and recomputed.
# Also checks that a run with dump_interval=0 leaves its final state.
# usage: [BASE_IN=input.in] [KILL_AFTER=s] sh tests/test_node_fail.sh [binary]
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim}
case "$BIN" in *gpu*) BACKEND="backend=gpu" ;; *) BACKEND="backend=cpu" ;; esac
D=output/_nodefail_test
rm -rf $D && mkdir -p $D
base() { sed -e '/^num_steps=/d' -e '/^output_file=/d' -e '/^run_dir=/d' -e '/^output_interval=/d' -e '/^backend=/d' \
             ${BASE_IN:-input/params_backend_check.in}
         echo output_interval=10; echo moment_interval=20; echo moments=M02 M11 M20
         echo species0_drift=0.3,0,0; echo species1_drift=-0.3,0,0
         echo num_steps=${NSTEPS:-600}; echo run_root=$D; echo dump_interval=0; echo progress_seconds=-1; echo $BACKEND; }
{ base; echo run_name=straight; } > $D/straight.in
{ base; echo run_name=dead; echo checkpoint_seconds=${CKPT:-0.3}; } > $D/dead.in
$BIN $D/straight.in > $D/log_straight.txt
ls $D/straight/dump/state_step*.in > /dev/null 2>&1 || { echo "FAIL: dump_interval=0 run left no final state"; exit 1; }

# start the run, kill it hard once it has written at least two periodic checkpoints
$BIN $D/dead.in > $D/log_dead.txt 2>&1 &
pid=$!
data=$D/dead/deadData
t=0     # wait for the first periodic checkpoint (status file), then a little longer
while kill -0 $pid 2>/dev/null && [ ! -f $data/status ]; do
    sleep 0.1; t=$((t+1)); [ $t -gt 600 ] && break
done
sleep ${KILL_AFTER:-1.0}
if ! kill -9 $pid 2>/dev/null; then
    echo "FAIL: the run finished before it could be killed (raise NSTEPS)"; exit 1
fi
wait $pid 2>/dev/null || true
grep -q '^incomplete' $data/status || { echo "FAIL: status after the kill is not incomplete: $(cat $data/status)"; exit 1; }
# A periodic checkpoint is made in this order (src/main.c write_periodic_checkpoint):
#   (1) write the new state file and fsync it, fsync the CSVs
#   (2) rewrite restart.in (temporary file + rename) and status
#   (3) delete the previous state file
# so that a crash at any moment leaves restart.in pointing at a complete state. A kill between (1) and
# (2) leaves two files with restart.in still on the OLDER one; between (2) and (3) two files with
# restart.in on the newer one (md-sim-52 allowed only this case; 4090, 11/13: the other one happened).
# Both are by design. Required: 1 or 2 state files, and restart.in points at one that exists. A state
# file newer than restart.in is an orphan: the continuation recomputes those steps.
nck=$(ls $D/dead/dump/state_step*.in | wc -l)
[ "$nck" -ge 1 ] && [ "$nck" -le 2 ] || { echo "FAIL: $nck periodic checkpoints left (expected 1, or 2 if killed while writing)"; exit 1; }
ckstep=$(sed -n 's/^start_step=//p' $data/restart.in)
newest=$(ls $D/dead/dump/state_step*.in | sort | tail -1)
init=$(sed -n 's/^init_file=//p' $data/restart.in)
[ -f "$D/dead/dump/$(basename "$init")" ] || { echo "FAIL: restart.in points at $init, which does not exist"; exit 1; }
[ "$(basename "$init")" = "$(printf 'state_step%010d.in' $ckstep)" ] || { echo "FAIL: restart.in: init_file $init does not match start_step $ckstep"; exit 1; }
if [ "$nck" -eq 2 ]; then
    if [ "$(basename "$init")" = "$(basename "$newest")" ]; then echo "  (killed after restart.in was rewritten, before the previous checkpoint was deleted: 2 files)"
    else echo "  (killed after checkpoint $(basename $newest) was written, before restart.in was rewritten: restart.in -> step $ckstep)"; fi
fi
last=$(tail -1 $data/timeseries.csv | cut -d, -f1)
echo "  killed: last periodic checkpoint at step $ckstep, timeseries.csv had reached step $last"

$BIN $data/restart.in > $D/log_cont.txt
grep -q "dropped .* CSV row" $D/log_cont.txt || [ "$last" -le "$ckstep" ] || {
    echo "FAIL: continuation did not drop the rows after the checkpoint"; exit 1; }
grep -q '^done' $data/status || { echo "FAIL: status is not done after the continuation"; exit 1; }
for f in timeseries.csv M02.csv M11.csv M20.csv moments_ref.csv; do
    if ! cmp -s $D/straight/straightData/$f $data/$f; then
        echo "FAIL: $f differs between the straight run and kill + continue"
        diff $D/straight/straightData/$f $data/$f | head -5; exit 1
    fi
done
echo "PASS: run killed with SIGKILL after periodic checkpoints (step $ckstep, rows to $last) continues from restart.in to the straight result exactly; dump_interval=0 leaves the final state"
