#!/bin/sh
# md-sim-72: position optimization (posopt, docs/POSOPT.txt). 512 particles, two species (m 1 and 4,
# T 1 and 0.5), Gamma 2.5, all-pairs, short optimization settings.
#   1. posopt=two_temp: posopt.csv has both stages and the release row with species M02-M04 (md-sim-73), dump/posopt_release.in exists (N lines), row 0 of
#      timeseries.csv has the species temperatures exactly and the species drifts exactly
#   2. the optimized start holds the temperature: max |T(t)/T(0) - 1| over t <= 4 is < 0.1, while the
#      random start of the same input heats by > 50 %
#   3. a chain (stops every 700 steps, restart.in with posopt=off) == the straight run, and the first
#      segment repeats the optimization bit for bit (deterministic)
#   4. posopt=one_temp holds 0.75 and releases at 1 and 0.5; md-sim-74: no stage 2 (cycles 0), the stage 1 guard
#   5. input errors: posopt=foo, with thermostat_steps, with continue_run=on, posopt_cycles_min=1
# usage: sh tests/test_posopt.sh [./md_sim | ./md_sim_gpu (backend=gpu)]
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim}
BACKEND=cpu
case "$BIN" in *gpu*) BACKEND=gpu ;; esac
D=output/_posopt_test${SLURM_JOB_ID:+_$SLURM_JOB_ID}
rm -rf $D && mkdir -p $D
fail() { echo "FAIL: $*"; exit 1; }
mk() {   # name, key=value ...
    nm=$1; shift
    { echo backend=$BACKEND; echo run_mode=gamma; echo coupling_gamma=2.5; echo rmin2=0.0001; echo dt=0.002
      echo num_steps=2000; echo output_interval=50; echo force_method=allpairs; echo moments=none
      echo progress_seconds=-1; echo run_root=$D; echo run_name=$nm; echo init_mode=random; echo random_seed=7
      echo num_species=2; echo species0_count=256; echo species0_temperature=1.0
      echo species1_count=256; echo species1_mass=4.0; echo species1_temperature=0.5
      echo species0_drift=0.2,0,0; echo species1_drift=-0.05,0,0
      echo posopt_scale_min=10; echo posopt_window=5; echo posopt_cycles_min=5
      for x in "$@"; do echo "$x"; done; } > $D/$nm.in
}
mk a posopt=two_temp
$BIN $D/a.in > $D/log_a.txt 2>&1 || { tail -n 5 $D/log_a.txt; fail "posopt run"; }
[ -f $D/a/dump/posopt_release.in ] || fail "no dump/posopt_release.in"
[ "$(head -n 1 $D/a/dump/posopt_release.in)" = "512" ] || fail "posopt_release.in: wrong particle count"
mk r posopt=off
$BIN $D/r.in > $D/log_r.txt 2>&1 || fail "random-start run"
python3 - $D <<'PY' || fail "checks 1-2"
import csv, sys
d = sys.argv[1]
p = list(csv.DictReader(open(d + "/a/aData/posopt.csv")))
st = set(r["stage"] for r in p)
assert st == {"1", "2", "3"}, "posopt.csv stages %s" % st
assert all(("M0%d_s%d" % (k, sp)) in p[0] for k in (2, 3, 4) for sp in (0, 1)), "posopt.csv: no species M02-M04 columns"
r3 = [r for r in p if r["stage"] == "3"]
assert len(r3) == 1 and abs(float(r3[0]["T_species0"]) - 1.0) < 1e-9 and abs(float(r3[0]["T_species1"]) - 0.5) < 1e-9, "release row"
m02 = max(abs(float(r3[0]["M02_s%d" % sp])) for sp in (0, 1))
assert m02 < 0.4, "release M02 = %.3f (256 particles per species: noise ~0.09)" % m02
a = list(csv.DictReader(open(d + "/a/aData/timeseries.csv")))
r0 = a[0]
for k, v in (("T_species0", 1.0), ("T_species1", 0.5), ("U0_x", 0.2), ("U1_x", -0.05), ("U0_y", 0.0), ("U1_z", 0.0)):
    assert abs(float(r0[k]) - v) < 1e-9, "row 0 %s = %s, expected %g" % (k, r0[k], v)
def heat(rows):
    T0 = float(rows[0]["temperature"])
    return max(abs(float(x["temperature"]) / T0 - 1.0) for x in rows if float(x["time"]) <= 4.0 + 1e-9)
ha = heat(a); hr = heat(list(csv.DictReader(open(d + "/r/rData/timeseries.csv"))))
assert ha < 0.1, "optimized start: max |T/T0 - 1| = %.3f" % ha
assert hr > 0.5, "random start heats only %.3f" % hr
print("    stages 1, 2 and the release row in posopt.csv (species M02-M04; release |M02| %.3f); release at T = 1, 0.5 and drifts 0.2, -0.05 exactly" % m02)
print("    max |T(t)/T(0) - 1|, t <= 4: optimized %.3f, random start %.3f" % (ha, hr))
PY
mk c posopt=two_temp
set +e
MD_TEST_STOP_EVERY=700 $BIN $D/c.in > $D/log_c1.txt 2>&1; rc=$?; k=1
while [ $rc -eq 3 ] && [ $k -lt 10 ]; do
    k=$((k+1))
    if grep -q -e "^posopt=two_temp" -e "^posopt=one_temp" $D/c/cData/restart.in; then echo "FAIL: restart.in repeats posopt"; exit 1; fi
    MD_TEST_STOP_EVERY=700 $BIN $D/c/cData/restart.in > $D/log_c$k.txt 2>&1; rc=$?
done
set -e
[ $rc -eq 0 ] || fail "chain rc=$rc"
grep -q "Position optimization" $D/log_c2.txt && fail "the continuation repeated the optimization"
cmp -s $D/a/aData/timeseries.csv $D/c/cData/timeseries.csv || fail "chain != straight run (timeseries.csv)"
cmp -s $D/a/aData/posopt.csv $D/c/cData/posopt.csv || fail "optimization not deterministic (posopt.csv)"
echo "  chain of $k segments == straight run; optimization repeated bit for bit; restart.in does not repeat it"
mk o posopt=one_temp posopt_scale_min=3 posopt_window=2 posopt_cycles_min=3 num_steps=50
$BIN $D/o.in > $D/log_o.txt 2>&1 || fail "one_temp run"
grep -q "hold T = 0.75 0.75 ; release T = 1 0.5" $D/log_o.txt || fail "one_temp hold/release temperatures"
python3 - $D/o/oData/timeseries.csv <<'PY' || fail "one_temp release"
import csv, sys
r0 = list(csv.DictReader(open(sys.argv[1])))[0]
assert abs(float(r0["T_species0"]) - 1.0) < 1e-9 and abs(float(r0["T_species1"]) - 0.5) < 1e-9
PY
echo "  one_temp: held at 0.75, released at 1 and 0.5"
# md-sim-74: no stage 2 (posopt_cycles_min=posopt_cycles_max=0) and the flying-ice-cube guard (ratio 1 trips it at once)
mk n posopt=two_temp posopt_scale_min=3 posopt_window=2 posopt_cycles_min=0 posopt_cycles_max=0 num_steps=50
$BIN $D/n.in > $D/log_n.txt 2>&1 || fail "run without stage 2"
grep -q "stage 2 skipped" $D/log_n.txt || fail "stage 2 not skipped"
python3 - $D/n/nData/posopt.csv $D/n/nData/timeseries.csv <<'PY' || fail "run without stage 2: posopt.csv / release"
import csv, sys
p = list(csv.DictReader(open(sys.argv[1])))
assert set(r["stage"] for r in p) == {"1", "3"}
assert all(k in p[0] for k in ("Kmax_ratio_s0", "Skmin_s0", "Kmax_ratio_s1", "Skmin_s1"))
r0 = list(csv.DictReader(open(sys.argv[2])))[0]
assert abs(float(r0["T_species0"]) - 1.0) < 1e-9 and abs(float(r0["T_species1"]) - 0.5) < 1e-9
PY
mk g posopt=two_temp posopt_scale_min=3 posopt_window=2 posopt_kmax_ratio=1 posopt_cycles_min=2 posopt_cycles_max=2 num_steps=0
$BIN $D/g.in > $D/log_g.txt 2>&1 || fail "guard run"
grep -q "flying ice cube" $D/log_g.txt || fail "posopt_kmax_ratio=1 did not end stage 1"
echo "  posopt_cycles_max=0: released right after stage 1; posopt_kmax_ratio guard ends stage 1"
for bad in "posopt=foo" "posopt=two_temp thermostat_steps=100" "posopt=two_temp continue_run=on" \
           "posopt=two_temp posopt_cycles_min=1"; do
    mk bad $bad
    if $BIN $D/bad.in > $D/log_bad.txt 2>&1; then fail "accepted: $bad"; fi
done
echo "  refused: posopt=foo, with thermostat_steps, with continue_run=on, posopt_cycles_min=1"
echo "PASS: position optimization (backend=$BACKEND): release at the targets, no heating, chain == straight, deterministic, one_temp, input checks"
