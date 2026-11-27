#!/bin/sh
# md-sim-76: per-species Andersen, Langevin and Nose-Hoover chain thermostats (docs/THERMOSTAT.txt).
# 512 particles, two species (m 1 and 4), Gamma 1, all-pairs, dt 0.005, random start.
#   1. equal targets (T 1, 1), tau 0.2 t_p: each type holds both species at 1 (mean over the second
#      half of the thermostat window within 4 standard errors (block means), floor 1 %), keeps the total momentum (frame=species), and the
#      velocity shape is Maxwellian (<M02>, <M04> = 0 within 4 standard errors, floor 0.02)
#   2. nhc (chain 1, md-sim-78) with unequal targets (1, 0.5) reaches both (within 4 standard errors, floor 1 %); the extended energy
#      E + E_thermostat is conserved (its range < 2e-3 of the range of E over the window)
#   3. frame=lab (langevin): the species flows are damped away
#   4. a chain (stops every 700 steps; thermostat off at step 1000) == the straight run, for every
#      type (timeseries.csv and thermostat.csv bit for bit): counter-based random numbers, NHC state
#      in restart.in
#   5. input errors: thermostat_type=foo, thermostat_tau=0, thermostat_nhc_chain=9,
#      (md-sim-78: the chain warning appears only for chain >= 2 with two different temperatures)
#      thermostat_nhc_state with langevin, with legacy_rescale
#   GPU (second argument, md_sim_gpu): every type, backend=gpu fp64 against the CPU run of the same input,
#      timeseries rows over 60 steps within 1e-9 (relative)
# usage: sh tests/test_thermostat.sh [./md_sim] [./md_sim_gpu]
set -e
cd "$(dirname "$0")/.."
CPU=${1:-./md_sim}
GPU=$2
D=output/_thermostat_test${SLURM_JOB_ID:+_$SLURM_JOB_ID}
rm -rf $D && mkdir -p $D
fail() { echo "FAIL: $*"; exit 1; }
mk() {   # name, key=value ...
    nm=$1; shift
    { echo run_mode=gamma; echo coupling_gamma=1.0; echo rmin2=0.0001; echo dt=0.005
      echo num_steps=4000; echo output_interval=50; echo force_method=allpairs; echo moments=none
      echo progress_seconds=-1; echo run_root=$D; echo run_name=$nm; echo init_mode=random; echo random_seed=7
      echo num_species=2; echo species0_count=256; echo species0_temperature=1.0
      echo species1_count=256; echo species1_mass=4.0; echo species1_temperature=1.0
      echo species0_drift=0.2,0,0; echo species1_drift=-0.05,0,0
      echo thermostat_steps=4000; echo thermostat_tau=0.5
      for x in "$@"; do echo "$x"; done; } > $D/$nm.in
}

# 1. equal targets
for t in andersen langevin nhc; do
    mk e_$t thermostat_type=$t thermostat_tau=0.2 num_steps=6000 thermostat_steps=6000 "moments=M02 M04" moment_frame=random
    $CPU $D/e_$t.in > $D/log_e_$t.txt 2>&1 || { tail -n 5 $D/log_e_$t.txt; fail "run e_$t"; }
done
python3 - $D <<'PY' || fail "check 1"
import csv, sys
d = sys.argv[1]
def mean(rows, k): return sum(float(r[k]) for r in rows) / len(rows)
def mse(rows, k, nb=8):   # mean and standard error from nb block means
    x = [float(r[k]) for r in rows]; b = len(x) // nb
    bm = [sum(x[i * b:(i + 1) * b]) / b for i in range(nb)]
    m = sum(bm) / nb
    return m, (sum((v - m) ** 2 for v in bm) / (nb - 1) / nb) ** 0.5
def ok(m, se, target, floor): return abs(m - target) < max(4.0 * se, floor)
for t in ("andersen", "langevin", "nhc"):
    dd = "%s/e_%s/e_%sData/" % (d, t, t)
    r = list(csv.DictReader(open(dd + "timeseries.csv")))
    w = [x for x in r if 2000 < int(x["step"]) <= 6000]
    T = [mse(w, "T_species0"), mse(w, "T_species1")]
    assert all(ok(m, se, 1.0, 0.01) for m, se in T), "%s: T (mean, s.e.) %s" % (t, T)
    f0 = [float(r[0]["flux_" + c]) for c in "xyz"]
    df = max(abs(float(x["flux_" + c]) - f0[i]) for x in r for i, c in enumerate("xyz"))
    assert df < 1e-8, "%s: total momentum changed by %g" % (t, df)
    ms = []
    for m in ("M02", "M04"):
        for s in (0, 1):
            q = [x for x in csv.DictReader(open(dd + m + ".csv")) if 2000 < int(x["step"]) <= 6000]
            v, se = mse(q, "s%d" % s)
            assert ok(v, se, 0.0, 0.02), "%s: <%s> species %d = %g +- %g" % (t, m, s, v, se)
            ms.append(v)
    print("    %-8s T %.3f+-%.3f %.3f+-%.3f, total momentum kept (%.1e), <M02> %+.3f %+.3f, <M04> %+.3f %+.3f"
          % (t, T[0][0], T[0][1], T[1][0], T[1][1], df, ms[0], ms[1], ms[2], ms[3]))
PY

# 2. nhc with unequal targets, extended energy
mk n thermostat_type=nhc thermostat_nhc_chain=1 species1_temperature=0.5
$CPU $D/n.in > $D/log_n.txt 2>&1 || fail "run n"
python3 - $D/n/nData <<'PY' || fail "check 2"
import csv, sys
d = sys.argv[1]
r = {int(x["step"]): x for x in csv.DictReader(open(d + "/timeseries.csv"))}
t = [x for x in csv.DictReader(open(d + "/thermostat.csv")) if int(x["step"]) in r]
w = [r[int(x["step"])] for x in t if int(x["step"]) > 2000]
def mse(x, nb=8):
    b = len(x) // nb; bm = [sum(x[i * b:(i + 1) * b]) / b for i in range(nb)]; m = sum(bm) / nb
    return m, (sum((v - m) ** 2 for v in bm) / (nb - 1) / nb) ** 0.5
T = [mse([float(x["T_species%d" % s]) for x in w]) for s in (0, 1)]
for (m, se), tg in zip(T, (1.0, 0.5)):
    assert abs(m - tg) < max(4 * se, 0.01 * tg), "nhc T (mean, s.e.) %s" % T
T = [T[0][0], T[1][0]]
E = [float(r[int(x["step"])]["energy"]) for x in t]
H = [e + float(x["E_thermostat"]) for e, x in zip(E, t)]
ratio = (max(H) - min(H)) / (max(E) - min(E))
assert ratio < 2e-3, "extended energy range / energy range = %g" % ratio
print("    nhc (1, 0.5): T %.3f %.3f; range of E + E_thermostat / range of E = %.1e" % (T[0], T[1], ratio))
PY

# 3. lab frame damps the flows
mk l thermostat_type=langevin thermostat_frame=lab species0_drift=1.0,0,0 species1_drift=-0.5,0,0
$CPU $D/l.in > $D/log_l.txt 2>&1 || fail "run l"
python3 - $D/l/lData/timeseries.csv <<'PY' || fail "check 3"
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
w = [x for x in r if int(x["step"]) > 2000]
u0 = sum(float(x["U0_x"]) for x in w) / len(w); u1 = sum(float(x["U1_x"]) for x in w) / len(w)
# the noise alone moves a species mean by about sqrt(T/(m N_s)): 0.044 (m 1), 0.022 (m 4)
assert float(r[0]["U0_x"]) > 0.8 and float(r[0]["U1_x"]) < -0.4 and abs(u0) < 0.1 and abs(u1) < 0.05, "flows %g %g" % (u0, u1)
print("    frame=lab: species flows %.2f, %.2f -> mean over the second half %+.3f, %+.3f" % (float(r[0]["U0_x"]), float(r[0]["U1_x"]), u0, u1))
PY

# 4. chain == straight
for t in andersen langevin nhc; do
    mk s_$t thermostat_type=$t species1_temperature=0.5 num_steps=2000 thermostat_steps=1000
    $CPU $D/s_$t.in > $D/log_s_$t.txt 2>&1 || fail "run s_$t"
    mk c_$t thermostat_type=$t species1_temperature=0.5 num_steps=2000 thermostat_steps=1000
    set +e
    MD_TEST_STOP_EVERY=700 $CPU $D/c_$t.in > $D/log_c_${t}1.txt 2>&1; rc=$?; k=1
    while [ $rc -eq 3 ] && [ $k -lt 10 ]; do
        k=$((k+1))
        MD_TEST_STOP_EVERY=700 $CPU $D/c_$t/c_${t}Data/restart.in > $D/log_c_$t$k.txt 2>&1; rc=$?
    done
    set -e
    [ $rc -eq 0 ] || fail "chain $t rc=$rc"
    [ $k -ge 3 ] || fail "chain $t: only $k segments"
    if [ $t = nhc ]; then
        grep -q "state from restart.in" $D/log_c_${t}2.txt || fail "nhc: the second segment did not read the state"
    fi
    for f in timeseries.csv thermostat.csv; do
        cmp -s $D/s_$t/s_${t}Data/$f $D/c_$t/c_${t}Data/$f || fail "chain != straight ($t, $f)"
    done
done
echo "  chain of 3 segments (thermostat off inside the second) == straight run: andersen, langevin, nhc"

# 5. input errors
for bad in "thermostat_type=foo" "thermostat_type=langevin thermostat_tau=0" \
           "thermostat_type=nhc thermostat_nhc_chain=9" "thermostat_type=langevin thermostat_nhc_state=0,0" \
           "thermostat_type=andersen legacy_rescale=sum"; do
    mk bad $bad
    if $CPU $D/bad.in > $D/log_bad.txt 2>&1; then fail "accepted: $bad"; fi
done
echo "  refused: thermostat_type=foo, tau 0, chain 9, nhc state with langevin, with legacy_rescale"
# md-sim-78: warning for a chain with different species temperatures; none for chain 1 or equal temperatures
mk w3 thermostat_type=nhc thermostat_nhc_chain=3 species1_temperature=0.5 num_steps=2 thermostat_steps=2
$CPU $D/w3.in > $D/log_w3.txt 2>&1 || fail "run w3"
grep -q "Warning: thermostat_nhc_chain=3 with different species temperatures" $D/log_w3.txt || fail "no chain warning"
mk w1 thermostat_type=nhc thermostat_nhc_chain=1 species1_temperature=0.5 num_steps=2 thermostat_steps=2
$CPU $D/w1.in > $D/log_w1.txt 2>&1 || fail "run w1"
grep -q "Warning: thermostat_nhc_chain" $D/log_w1.txt && fail "chain warning with chain 1"
mk we thermostat_type=nhc thermostat_nhc_chain=3 num_steps=2 thermostat_steps=2
$CPU $D/we.in > $D/log_we.txt 2>&1 || fail "run we"
grep -q "Warning: thermostat_nhc_chain" $D/log_we.txt && fail "chain warning with equal temperatures"
echo "  nhc: warning for chain 3 with two temperatures; none for chain 1 or for equal temperatures"

# GPU against CPU
if [ -n "$GPU" ]; then
    for t in andersen langevin nhc; do
        mk gc_$t thermostat_type=$t species1_temperature=0.5 num_steps=60 output_interval=5
        mk gg_$t thermostat_type=$t species1_temperature=0.5 num_steps=60 output_interval=5 backend=gpu pair_precision=fp64
        $CPU $D/gc_$t.in > $D/log_gc_$t.txt 2>&1 || fail "cpu gc_$t"
        $GPU $D/gg_$t.in > $D/log_gg_$t.txt 2>&1 || { tail -n 5 $D/log_gg_$t.txt; fail "gpu gg_$t"; }
        python3 - $D/gc_$t/gc_${t}Data $D/gg_$t/gg_${t}Data $t <<'PY' || fail "gpu $t"
import csv, sys
a = list(csv.DictReader(open(sys.argv[1] + "/timeseries.csv")))
b = list(csv.DictReader(open(sys.argv[2] + "/timeseries.csv")))
assert len(a) == len(b) and len(a) > 5
m = 0.0
for x, y in zip(a, b):
    for k in ("T_species0", "T_species1", "energy", "U0_x", "U1_x"):
        u, v = float(x[k]), float(y[k])
        m = max(m, abs(u - v) / max(abs(u), 1e-3))
assert m < 1e-9, "max relative difference %g" % m
print("    %s: gpu == cpu over 60 steps (max rel %.1e)" % (sys.argv[3], m))
PY
    done
    echo "PASS: thermostats (gpu): andersen, langevin, nhc agree with the cpu run"
fi
echo "PASS: thermostats (andersen, langevin, nhc): targets, total momentum, Maxwell shape, NHC extended energy, lab frame, chain == straight, input checks"
