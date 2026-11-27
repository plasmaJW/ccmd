#!/bin/bash
# md-sim-47: stress.csv (docs/STRESS.txt). CPU by default, BACKEND=gpu for md_sim_gpu; the virial formulas themselves are checked by
# tests/test_ewald (alpha independence, trace W = U, soft core, rotation, bcc lattice).
#  1. Ewald run: every row satisfies  E = trace K / 2 + |P|^2 / 2M + trace W   (E = energy column of
#     timeseries.csv, P = total momentum; bare Coulomb is homogeneous of degree -1, so trace W = U)
#  2. FMM run (virial from a separate Ewald context): the same identity within the FMM energy error
#  3. a run extended with tools/runs/extend_runs.py gives the same stress.csv as a straight run
#  4. stress=on with force_method=allpairs is an input error (md_sim does not start)
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim}
BACKEND=${BACKEND:-cpu}          # make gpu-chain-test: BACKEND=gpu sh tests/test_stress.sh ./md_sim_gpu
D=output/_stress_test
rm -rf $D && mkdir -p $D/cases
fail() { echo "FAIL: $*"; exit 1; }
base() { sed -e '/^num_steps=/d' -e '/^output_file=/d' -e '/^run_dir=/d' -e '/^output_interval=/d' -e '/^backend=/d' \
             -e '/^species0_count=/d' -e '/^species1_count=/d' input/params_backend_check.in
         echo species0_count=256; echo species1_count=256
         echo output_interval=10; echo run_root=$D; echo dump_interval=0; echo progress_seconds=-1; echo backend=$BACKEND
         echo stress=on; echo species_energy=on; }
{ base; echo force_method=ewald; echo ewald_tol=1e-9; echo num_steps=60; echo run_name=ew; } > $D/cases/ew.in
{ base; echo force_method=fmm; echo ewald_tol=1e-9; echo num_steps=20; echo run_name=fm; } > $D/cases/fm.in
{ base; echo force_method=ewald; echo num_steps=30; echo run_name=ext; } > $D/cases/ext.in
{ base; echo force_method=ewald; echo num_steps=60; echo run_name=s60; } > $D/cases/s60.in
for c in ew fm ext s60; do $BIN $D/cases/$c.in > $D/log_$c.txt || { tail -5 $D/log_$c.txt; fail "$c run"; }; done

check_identity() {   # data dir, tolerance, label
python3 - "$1" "$2" "$3" <<'PYEOF'
import sys, csv, os
d, tol, label = sys.argv[1], float(sys.argv[2]), sys.argv[3]
ts = {int(r["step"]): r for r in csv.DictReader(open(os.path.join(d, "timeseries.csv")))}
se = {int(r["step"]): r for r in csv.DictReader(open(os.path.join(d, "species_energy.csv")))}
rows = list(csv.DictReader(open(os.path.join(d, "stress.csv"))))
assert rows, "stress.csv is empty"
M = 512.0                                   # all masses 1
worst = 0.0
for r in rows:
    s = int(r["step"])
    E = float(ts[s]["energy"])
    P = [sum(float(se[s]["P%d_%s" % (k, c)]) for k in (0, 1)) for c in "xyz"]
    trK = float(r["Kxx"]) + float(r["Kyy"]) + float(r["Kzz"])
    trW = float(r["Wxx"]) + float(r["Wyy"]) + float(r["Wzz"])
    rhs = 0.5 * trK + sum(p * p for p in P) / (2 * M) + trW
    worst = max(worst, abs(E - rhs) / abs(E))
    assert abs(float(r["Kxy"])) < trK and abs(float(r["Wxy"])) < 10 * abs(trW)
print("  %-6s E = trK/2 + P^2/2M + trW over %d rows: max rel diff %.2e (limit %.0e)" % (label, len(rows), worst, tol))
sys.exit(0 if worst <= tol else 1)
PYEOF
}
check_identity $D/ew/ewData 1e-8 ewald || fail "Ewald: energy identity"
check_identity $D/fm/fmData 2e-6 fmm || fail "FMM: energy identity (Ewald virial vs FMM energy)"
grep -q "stress=on: virial .*from a separate" $D/log_fm.txt || fail "FMM run did not report the separate Ewald context"

python3 tools/runs/extend_runs.py --inplace --t-end 0.06 --out $D/list.txt $D/cases/ext.in > $D/ext.txt || fail "extend_runs"
$BIN $D/ext/extData/restart.in > $D/log_ext2.txt || fail "continuation"
cmp -s $D/s60/s60Data/stress.csv $D/ext/extData/stress.csv || { diff $D/s60/s60Data/stress.csv $D/ext/extData/stress.csv | head -4; fail "stress.csv of the extended run differs from the straight run"; }
echo "  extended run (30 -> 60 steps): stress.csv == straight run"

{ base; echo num_steps=5; echo run_name=bad; } > $D/cases/bad.in       # allpairs
if $BIN $D/cases/bad.in > $D/log_bad.txt 2>&1; then fail "stress=on with allpairs was accepted"; fi
grep -q "stress=on needs force_method=ewald or fmm" $D/log_bad.txt || fail "no message for stress=on with allpairs"
echo "  stress=on with force_method=allpairs: input error"
echo "PASS: stress.csv (energy identity Ewald/FMM, continuation, input check)"
