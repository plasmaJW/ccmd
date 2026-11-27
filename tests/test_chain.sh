#!/bin/sh
# Chained run (wall_limit -> checkpoint -> restart.in -> continue_run) must
# reproduce a straight run EXACTLY: every CSV row of timeseries.csv (including
# energy_health, carried by energy_ref) and of the moment files, with species
# drift applied only once.
# usage: [BASE_IN=input.in] [WL=s] [OI=n MI=m] [STOP_OFFGRID=1] sh tests/test_chain.sh [binary]
#        (default ./md_sim; ./md_sim_gpu runs backend=gpu; OI/MI = output/moment interval, default 10/20)
# md-sim-49: STOP_OFFGRID=1 also requires that some stop fell OFF the lcm(OI, MI) grid (stops at any step).
# md-sim-51: STOP_EVERY=k stops the chain at every multiple of k steps (MD_TEST_STOP_EVERY) instead of by
#            wall_limit, so the number of segments does not depend on the machine (GPU tests use it).
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim}
case "$BIN" in *gpu*) BACKEND="backend=gpu" ;; *) BACKEND="backend=cpu" ;; esac
D=output/_chain_test
rm -rf $D && mkdir -p $D
base() { sed -e '/^num_steps=/d' -e '/^output_file=/d' -e '/^run_dir=/d' -e '/^output_interval=/d' -e '/^backend=/d' \
             ${BASE_IN:-input/params_backend_check.in}
         echo output_interval=${OI:-10}; echo moment_interval=${MI:-20}; echo moments=M02 M11 M20
         echo species0_drift=0.3,0,0; echo species1_drift=-0.3,0,0
         echo num_steps=600; echo run_root=$D; echo dump_interval=0; echo progress_seconds=-1; echo $BACKEND; }
{ base; echo run_name=chain; [ -z "$STOP_EVERY" ] && echo wall_limit=${WL:-0.4}; [ -n "$FMM_TUNE" ] && echo fmm_level_select=tune; } > $D/chain.in
set +e
MD_TEST_STOP_EVERY=${STOP_EVERY:-0} $BIN $D/chain.in > $D/log_1.txt; rc=$?
set -e
{ base; echo run_name=straight
  if [ -n "$FMM_TUNE" ]; then     # md-sim-39: the level the chain tuned, from its log; later segments read it from restart.in
      lev=$(sed -n 's/^FMM leaf level \([0-9]*\) chosen.*/\1/p' $D/log_1.txt)
      [ -n "$lev" ] || { echo "FAIL: FMM_TUNE: no tuned level in the first segment's log"; exit 1; }
      grep -q "^fmm_level=$lev\$" $D/chain/chainData/restart.in 2>/dev/null || [ $rc -ne 3 ] || {
          echo "FAIL: restart.in does not carry fmm_level=$lev"; exit 1; }
      echo fmm_level=$lev
      sb=$(sed -n 's/^FMM leaf level .* small-box near field \([a-z0-9]*\);.*/\1/p' $D/log_1.txt)   # md-sim-40
      if [ -n "$sb" ]; then
          grep -q "^fmm_smallbox=$sb\$" $D/chain/chainData/restart.in 2>/dev/null || [ $rc -ne 3 ] || {
              echo "FAIL: restart.in does not carry fmm_smallbox=$sb"; exit 1; }
          echo fmm_smallbox=$sb
          echo "  tuned: fmm_level=$lev fmm_smallbox=$sb" >&2
      fi
  fi; } > $D/straight.in
MD_TEST_STOP_EVERY=0 $BIN $D/straight.in > /dev/null
set +e
n=1
while [ $rc -eq 3 ]; do
    n=$((n+1))
    MD_TEST_STOP_EVERY=${STOP_EVERY:-0} $BIN $D/chain/chainData/restart.in > $D/log_$n.txt; rc=$?
    [ $n -gt 200 ] && break
done
set -e
[ $rc -eq 0 ] || { echo "FAIL: chain did not finish (rc=$rc) after $n segments"; exit 1; }
grep -q '^done' $D/chain/chainData/status || { echo "FAIL: status is not done"; exit 1; }
[ $n -ge 2 ] || { echo "FAIL: wall_limit never stopped the run (n=$n); test too fast to exercise the chain"; exit 1; }
for f in timeseries.csv M02.csv M11.csv M20.csv moments_ref.csv; do
    if ! cmp -s $D/straight/straightData/$f $D/chain/chainData/$f; then
        echo "FAIL: $f differs between straight and chained run ($n segments)"
        diff $D/straight/straightData/$f $D/chain/chainData/$f | head -5; exit 1
    fi
done
if [ -n "$STOP_OFFGRID" ]; then   # md-sim-49
    oi=${OI:-10}; mi=${MI:-20}; x=$oi; y=$mi; while [ $y -ne 0 ]; do t=$((x % y)); x=$y; y=$t; done; l=$((oi / x * mi))
    steps=$(cat $D/log_*.txt | sed -n 's/.*stop requested ([a-z_]*) at step \([0-9]*\).*/\1/p' | tr '\n' ' ')
    off=0; for st in $steps; do [ $((st % l)) -ne 0 ] && off=$((off + 1)); done
    [ $off -gt 0 ] || { echo "FAIL: STOP_OFFGRID: all stops ($steps) on the lcm grid $l"; exit 1; }
    echo "  stops at steps: $steps ($off off the lcm($oi,$mi) = $l grid)"
fi
echo "PASS: chained run ($n segments via wall_limit/restart.in) reproduces the straight run exactly"
