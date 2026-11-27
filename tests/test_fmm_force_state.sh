#!/bin/sh
# md-sim-53: the trajectory must not depend on how often diagnostics run. A GPU FMM potential call
# (output rows, species_energy masks, start-up) is FP64 and also produces forces; up to md-sim-52 it
# wrote them over the forces of the next kick, so with pair_precision=mixed a run with
# output_interval=3 followed another trajectory than one with output_interval=24, and with three
# species the masked potentials left the forces of a sub-system for the next kick.
#   run a: output_interval=24
#   run b: output_interval=3, species_energy=on (3 species), stress=on
#   every row of a == the row of b at the same step, and the final state files are byte-identical
# usage: [NSTEPS=n] sh tests/test_fmm_force_state.sh [binary] [base input]   (make gpu-fmm-chain-test: ./md_sim_gpu)
#        NSTEPS (default 120) a multiple of 24; the CPU binary passes too but is slow (NSTEPS=24 for a check)
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim_gpu}
BASE=${2:-input/params_backend_check_fmm_mixed.in}
case "$BIN" in *gpu*) BACKEND="backend=gpu" ;; *) BACKEND="backend=cpu" ;; esac
D=output/_fmm_force_state_test
rm -rf $D && mkdir -p $D
fail() { echo "FAIL: $*"; exit 1; }
base() { sed -e '/^num_steps=/d' -e '/^output_file=/d' -e '/^run_dir=/d' -e '/^output_interval=/d' -e '/^backend=/d' \
             -e '/^num_species=/d' -e '/^species1_count=/d' $BASE
         echo num_species=3; echo species1_count=256
         echo species2_count=256; echo species2_mass=1.0; echo species2_charge=1.0; echo species2_temperature=2.0
         echo num_steps=${NSTEPS:-120}; echo run_root=$D; echo dump_interval=0; echo progress_seconds=-1; echo $BACKEND; }
{ base; echo output_interval=24; echo run_name=a; } > $D/a.in
{ base; echo output_interval=3; echo species_energy=on; echo stress=on; echo run_name=b; } > $D/b.in
$BIN $D/a.in > $D/log_a.txt || { tail -5 $D/log_a.txt; fail "run a"; }
$BIN $D/b.in > $D/log_b.txt || { tail -5 $D/log_b.txt; fail "run b"; }
python3 - $D/a/aData/timeseries.csv $D/b/bData/timeseries.csv <<'PY' || fail "timeseries.csv: the trajectory depends on output_interval / diagnostics"
import sys
a = [l.rstrip("\n") for l in open(sys.argv[1])]
b = {l.split(",", 1)[0]: l.rstrip("\n") for l in open(sys.argv[2])}
bad = [r for r in a[1:] if b.get(r.split(",", 1)[0]) != r]
if bad:
    s = bad[0].split(",", 1)[0]
    print("  first differing step %s\n  a: %s\n  b: %s" % (s, bad[0], b.get(s)))
    sys.exit(1)
print("  %d rows of run a (output_interval 24) == run b (output_interval 3, species_energy, stress)" % (len(a) - 1))
PY
fa=$(ls $D/a/dump/state_step*.in 2>/dev/null | tail -1); fb=$(ls $D/b/dump/state_step*.in 2>/dev/null | tail -1)
[ -n "$fa" ] && [ -n "$fb" ] || fail "no final state file"
cmp -s "$fa" "$fb" || fail "final state files differ ($fa, $fb)"
echo "  final state: byte-identical ($(basename $fa))"
echo "PASS: trajectory independent of output_interval and of the diagnostics ($BACKEND, $(basename $BASE))"
