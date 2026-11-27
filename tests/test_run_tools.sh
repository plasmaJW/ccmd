#!/bin/bash
# md-sim-46: run-management tools for batch runs (docs/RUN_TOOLS.txt).
#  1. tools/runs/extend_runs.py --inplace: a FINISHED run extended twice (300 -> 600 -> 900 steps) and
#     continued from restart.in gives byte-identical CSVs to straight 600- and 900-step runs
#     (drifts applied once, energy_health carried by energy_ref, moment files appended)
#  2. extend_runs.py on an FMM run: the leaf level recorded in run_info.txt ("fmm_level_used",
#     md-sim-46) goes into restart.in, and the continuation equals the straight run
#  3. tools/runs/rebalance_list.py --write: done/failed cases dropped, the list index i goes to the
#     worker i % G that the balance planned for, and the planned GPU hours are balanced
#  4. every new tool parses (python3 -m py_compile, bash -n)
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim}
D=output/_run_tools_test
rm -rf $D && mkdir -p $D/cases
PY=python3
fail() { echo "FAIL: $*"; exit 1; }

# ---- 1. extend_runs on an Ewald/all-pairs run ----------------------------------------------------
base() { sed -e '/^num_steps=/d' -e '/^output_file=/d' -e '/^run_dir=/d' -e '/^output_interval=/d' -e '/^backend=/d' \
             -e '/^dump_interval=/d' ${BASE_IN:-input/params_backend_check.in}
         echo output_interval=10; echo moment_interval=20; echo moments=M02 M11 M20
         echo species0_drift=0.3,0,0; echo species1_drift=-0.3,0,0
         echo run_root=$D; echo dump_interval=0; echo progress_seconds=-1; echo backend=cpu; }
dt=$(sed -n 's/^dt=\([0-9.eE+-]*\).*/\1/p' ${BASE_IN:-input/params_backend_check.in} | head -1)
{ base; echo num_steps=300; echo run_name=ext; } > $D/cases/ext.in
{ base; echo num_steps=600; echo run_name=s600; } > $D/cases/s600.in
{ base; echo num_steps=900; echo run_name=s900; } > $D/cases/s900.in
for c in ext s600 s900; do $BIN $D/cases/$c.in > $D/log_$c.txt || fail "$c run failed"; done
grep -q '^done' $D/ext/extData/status || fail "short run not done"
t600=$($PY -c "print(600*$dt)"); t900=$($PY -c "print(900*$dt)")
$PY tools/runs/extend_runs.py --inplace --t-end $t600 --out $D/list1.txt $D/cases/ext.in > $D/ext1.txt || fail "extend_runs (1st)"
grep -q '^incomplete 300 600' $D/ext/extData/status || fail "status after extend: $(cat $D/ext/extData/status)"
[ -f $D/ext/extData/status_done_300 ] || fail "old status not kept"
$BIN $D/ext/extData/restart.in > $D/log_ext2.txt || fail "continuation 300->600 failed"
for f in timeseries.csv M02.csv M11.csv M20.csv; do
    cmp -s $D/s600/s600Data/$f $D/ext/extData/$f || { diff $D/s600/s600Data/$f $D/ext/extData/$f | head -4; fail "$f: extended run differs from the straight 600-step run"; }
done
$PY tools/runs/extend_runs.py --inplace --t-end $t900 --out $D/list2.txt $D/cases/ext.in > $D/ext2.txt || fail "extend_runs (2nd)"
$BIN $D/ext/extData/restart.in > $D/log_ext3.txt || fail "continuation 600->900 failed"
for f in timeseries.csv M02.csv M11.csv M20.csv; do
    cmp -s $D/s900/s900Data/$f $D/ext/extData/$f || fail "$f: twice-extended run differs from the straight 900-step run"
done
echo "  extend_runs: 300 -> 600 -> 900 steps == straight runs (timeseries, M02, M11, M20)"

# ---- 2. FMM: the recorded leaf level is carried ----------------------------------------------------
fbase() { sed -e '/^num_steps=/d' -e '/^output_file=/d' -e '/^run_dir=/d' -e '/^output_interval=/d' -e '/^backend=/d' \
              -e '/^fmm_level_select=/d' -e '/^species0_count=/d' -e '/^species1_count=/d' input/params_backend_check_fmm.in
          echo species0_count=128; echo species1_count=128
          echo output_interval=2; echo run_root=$D; echo dump_interval=0; echo progress_seconds=-1; echo backend=cpu; }
{ fbase; echo num_steps=6; echo run_name=fext; } > $D/cases/fext.in
{ fbase; echo num_steps=12; echo fmm_level=1; echo run_name=f12; } > $D/cases/f12.in
$BIN $D/cases/fext.in > $D/log_fext.txt || fail "FMM short run failed"
$BIN $D/cases/f12.in > $D/log_f12.txt || fail "FMM straight run failed"
# a GPU run with fmm_level_select=tune writes these two lines (md-sim-46); the CPU uses the fmm_leaf rule
printf 'fmm_level_used   1\nfmm_smallbox_used image\n' >> $D/fext/fextData/run_info.txt
$PY tools/runs/extend_runs.py --inplace --t-end $($PY -c "print(12*$dt)") --out $D/list3.txt $D/cases/fext.in > $D/ext3.txt \
    || fail "extend_runs (FMM)"
grep -q '^fmm_level=1$' $D/fext/fextData/restart.in || fail "fmm_level not carried into restart.in"
grep -q 'FMM level 1' $D/ext3.txt || fail "extend_runs did not report the FMM level"
$BIN $D/fext/fextData/restart.in > $D/log_fext2.txt || fail "FMM continuation failed"
cmp -s $D/f12/f12Data/timeseries.csv $D/fext/fextData/timeseries.csv || fail "FMM: extended run differs from the straight run"
echo "  extend_runs: FMM leaf level from run_info.txt carried; continuation == straight run"

# ---- 3. rebalance_list ------------------------------------------------------------------------------
R=$D/rb; mkdir -p $R/in
: > $R/list.txt
i=0
for steps in 900 100 800 50 700 300 600 200 500 400 1000 150 0 0; do
    i=$((i+1)); n=c$(printf %02d $i)
    printf 'run_root=%s\nrun_name=%s\nnum_steps=%d\n' $R/out $n $(( steps > 0 ? steps : 10 )) > $R/in/$n.in
    mkdir -p $R/out/$n/${n}Data
    if [ $steps -eq 0 ]; then echo done > $R/out/$n/${n}Data/status; fi
    echo $R/in/$n.in >> $R/list.txt
done
echo failed > $R/out/c05/c05Data/status                                   # dropped as well
printf 'num_steps=250\n' > $R/out/c01/c01Data/restart.in                  # incomplete: 250 left, not 900
echo "incomplete 650 900" > $R/out/c01/c01Data/status
$PY tools/runs/rebalance_list.py $R/list.txt --gpus 4 --write > $R/out.txt || { cat $R/out.txt; fail "rebalance_list"; }
[ -f $R/list.txt.before_rebalance ] || fail "rebalance_list: old list not kept"
$PY - "$R" <<'PYEOF' || fail "rebalance_list: layout"
import sys, os
R = sys.argv[1]
cases = [l.strip() for l in open(os.path.join(R, "list.txt")) if l.strip()]
rem = {}
for c in cases:
    d = dict(l.strip().split("=", 1) for l in open(c) if "=" in l)
    data = os.path.join(d["run_root"], d["run_name"], d["run_name"] + "Data")
    r = os.path.join(data, "restart.in")
    rem[c] = int(open(r).read().split("=")[1]) if os.path.exists(r) else int(d["num_steps"])
assert len(cases) == 11, len(cases)                                  # 14 - 2 done - 1 failed
assert not any(("c05" in c or "c13" in c or "c14" in c) for c in cases)
load = [sum(rem[c] for c in cases[w::4]) for w in range(4)]
assert rem[[c for c in cases if "c01" in c][0]] == 250
assert max(load) - min(load) <= 300, load                            # longest-first, one per worker per row
print("  rebalance_list: 11 cases kept, worker loads (steps)", load)
PYEOF

# ---- 5. every new tool parses -----------------------------------------------------------------------
for f in tools/runs/extend_runs.py tools/runs/make_long_inputs.py tools/runs/rebalance_list.py \
         tools/seeds/resample_velocities.py tools/seeds/make_eq_state.py; do
    $PY -m py_compile "$f" || fail "$f does not compile"
done
rm -rf tools/runs/__pycache__ tools/seeds/__pycache__
echo "PASS: run tools (extend_runs Ewald/FMM, rebalance_list, syntax of the new tools)"
