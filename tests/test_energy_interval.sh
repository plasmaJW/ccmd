#!/bin/sh
# md-sim-69: energy_interval -- the potential energy (energy, energy_health, species_energy) only every
# energy_interval steps, the other output rows as before with nan in energy and energy_health.
#   run b: output_interval=3, species_energy=on (3 species)            [+ stress=on for ewald/fmm]
#   run c: the same with energy_interval=24
#   - the trajectory does not change: final state files byte-identical
#   - every row of c == the row of b at the same step; on steps that are not multiples of 24 (and not the
#     last step) all columns but energy, energy_health are equal and those two are nan
#   - species_energy.csv of c == the rows of b at the multiples of 24 (and the last step); stress.csv equal
#   - energy_interval not a multiple of output_interval is an input error
# usage: [NSTEPS=n] sh tests/test_energy_interval.sh [binary] [base input]
#        (make test: ./md_sim, allpairs; make gpu-fmm-chain-test: ./md_sim_gpu, FMM mixed)
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim}
BASE=${2:-input/params_backend_check.in}
case "$BIN" in *gpu*) BACKEND="backend=gpu" ;; *) BACKEND="backend=cpu" ;; esac
D=output/_energy_interval_test${SLURM_JOB_ID:+_$SLURM_JOB_ID}
rm -rf $D && mkdir -p $D
fail() { echo "FAIL: $*"; exit 1; }
STRESS=""; grep -q "^force_method=\(ewald\|fmm\)" $BASE && STRESS="stress=on"
base() { sed -e '/^num_steps=/d' -e '/^output_file=/d' -e '/^run_dir=/d' -e '/^output_interval=/d' -e '/^backend=/d' \
             -e '/^num_species=/d' -e '/^species1_count=/d' -e '/^energy_interval=/d' $BASE
         echo num_species=3; echo species1_count=256
         echo species2_count=256; echo species2_mass=1.0; echo species2_charge=1.0; echo species2_temperature=2.0
         echo num_steps=${NSTEPS:-122}; echo run_root=$D; echo dump_interval=0; echo progress_seconds=-1; echo $BACKEND
         echo output_interval=3; echo species_energy=on; [ -n "$STRESS" ] && echo $STRESS; true; }
{ base; echo run_name=b; } > $D/b.in
{ base; echo energy_interval=24; echo run_name=c; } > $D/c.in
{ base; echo energy_interval=10; echo run_name=x; } > $D/x.in
$BIN $D/b.in > $D/log_b.txt || { tail -n 5 $D/log_b.txt; fail "run b"; }
$BIN $D/c.in > $D/log_c.txt || { tail -n 5 $D/log_c.txt; fail "run c"; }
if $BIN $D/x.in > $D/log_x.txt 2>&1; then fail "energy_interval=10 with output_interval=3 was accepted"; fi
grep -q "energy_interval=10 must be 0" $D/log_x.txt || fail "no message for energy_interval=10"
python3 - $D/b/bData $D/c/cData ${NSTEPS:-122} <<'PY' || fail "energy_interval changes the rows"
import sys, math
b, c, last = sys.argv[1], sys.argv[2], int(sys.argv[3])
def rows(path):
    with open(path) as f:
        h = f.readline().rstrip("\n").split(",")
        return h, {l.split(",", 1)[0]: l.rstrip("\n").split(",") for l in f}
hb, rb = rows(b + "/timeseries.csv"); hc, rc = rows(c + "/timeseries.csv")
assert hb == hc, "headers differ"
ie, ih = hb.index("energy"), hb.index("energy_health")
assert sorted(rb, key=int) == sorted(rc, key=int), "different output steps"
n_e = n_nan = 0
for s, vb in rb.items():
    vc = rc[s]; g = int(s)
    if g % 24 == 0 or g == last:
        assert vb == vc, "step %s: energy row differs\n b %s\n c %s" % (s, vb, vc); n_e += 1
    else:
        assert [x for i, x in enumerate(vb) if i not in (ie, ih)] == [x for i, x in enumerate(vc) if i not in (ie, ih)], "step %s differs" % s
        assert math.isnan(float(vc[ie])) and math.isnan(float(vc[ih])), "step %s: energy not nan: %s" % (s, vc[ie])
        n_nan += 1
hb2, sb = rows(b + "/species_energy.csv"); hc2, sc = rows(c + "/species_energy.csv")
want = {s: v for s, v in sb.items() if int(s) % 24 == 0 or int(s) == last}
assert sc == want, "species_energy.csv of c != rows of b at the energy steps"
import os
if os.path.exists(b + "/stress.csv"):
    assert open(b + "/stress.csv").read() == open(c + "/stress.csv").read(), "stress.csv differs"
print("  %d energy rows equal, %d rows between with nan energy, species_energy %d rows%s" %
      (n_e, n_nan, len(sc), ", stress.csv equal" if os.path.exists(b + "/stress.csv") else ""))
PY
fb=$(ls $D/b/dump/state_step*.in | tail -1); fc=$(ls $D/c/dump/state_step*.in | tail -1)
cmp -s "$fb" "$fc" || fail "final state files differ"
grep -q "^energy  *potential energy" $D/c/cData/run_info.txt || fail "run_info.txt does not record energy_interval"
echo "  final state byte-identical; energy_interval=10 with output_interval=3 refused"
echo "PASS: energy_interval=24 leaves the trajectory and the energy rows unchanged ($BACKEND, $(basename $BASE))"
