#!/bin/sh
# md-sim-84: box_aspect and kmodes run test.  sh tests/test_box_aspect_run.sh <md_sim binary> [gpu [cpu md_sim binary]]
#  1. box_aspect=3, two species, gamma mode: Ewald and FMM (cpu) runs conserve energy (|energy_health - 1| < 1e-6)
#     and agree with each other (species temperatures at the last row, relative 1e-6); allpairs runs
#     ("gpu": the GPU Ewald and FMM, fp64 and mixed, instead (md-sim-85: FMM), mixed within 1e-4 and energy 1e-5; with a cpu binary also
#      the CPU Ewald run, which the GPU fp64 run must match to 1e-6 in the last row and kmodes.csv to 1e-6)
#  2. the box printed by the run is L_x = (N/3)^(1/3), L_z = 3 L_x
#  3. continuation through restart.in (MD_TEST_STOP_EVERY) gives the same kmodes.csv and timeseries.csv
#  4. inputs that do not work with box_aspect > 1 stop before the run
set -e
BIN=${1:?md_sim binary}; MODE=${2:-cpu}
BIN=$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN")
CPUBIN=${3:-}
[ -n "$CPUBIN" ] && CPUBIN=$(cd "$(dirname "$CPUBIN")" && pwd)/$(basename "$CPUBIN")
W=$(mktemp -d); cd "$W"
BACK="backend=cpu"
[ "$MODE" = gpu ] && BACK="backend=gpu"
base() {
cat <<EOF
$BACK
num_steps=200
dt=0.0005
rmin2=0.0001
output_interval=10
species_energy=on
init_mode=random
random_seed=5
run_mode=gamma
coupling_gamma=0.2
num_species=2
species0_count=150
species0_mass=1
species0_charge=1
species0_temperature=1
species1_count=150
species1_mass=4
species1_charge=1
species1_temperature=0.5
box_aspect=3
kmodes=on
kmodes_m=3
kmodes_interval=20
run_root=out
progress_seconds=-1
EOF
}
FAIL=0
if [ "$MODE" = gpu ]; then LIST="ewald ewmix fmm fmmmix"; else LIST="ewald fmm allpairs"; fi   # md-sim-85: GPU FMM
for c in $LIST; do
  fm=$c; extra=""
  [ $c = ewmix ] && { fm=ewald; extra="pair_precision=mixed"; }
  [ $c = fmmmix ] && { fm=fmm; extra="pair_precision=mixed"; }
  { base; echo "force_method=$fm"; echo "$extra"; echo "run_name=$c"; } > $c.in
  "$BIN" $c.in > $c.log 2>&1 || { echo "FAIL $c: run failed"; tail -5 $c.log; FAIL=1; continue; }
done
if [ -n "$CPUBIN" ]; then
  { base | sed 's/^backend=gpu/backend=cpu/'; echo "force_method=ewald"; echo "run_name=cpuref"; } > cpuref.in
  "$CPUBIN" cpuref.in > cpuref.log 2>&1 || { echo "FAIL cpuref: run failed"; FAIL=1; }
  LIST="$LIST cpuref"
fi
python3 - $LIST <<'EOF' || FAIL=1
import sys, csv, glob
def last(c):
    r = list(csv.DictReader(open(glob.glob('out/%s/*Data/timeseries.csv' % c)[0]))); return r
bad = 0
for c in sys.argv[1:]:
    r = last(c); h = max(abs(float(x['energy_health']) - 1) for x in r)
    if c != 'allpairs':
        ok = h < (1e-5 if c in ('ewmix', 'fmmmix') else 1e-6); bad |= not ok
        print('%s %s: max |energy_health - 1| = %.1e' % ('PASS' if ok else 'FAIL', c, h))
    else:
        print('PASS allpairs: ran, max |energy_health - 1| = %.1e (minimum image)' % h)
    log = open('%s.log' % c).read()
    ok = 'L_x = L_y = 4.641588834' in log and 'L_z = 3 L_x = 13.9247665' in log   # (300/3)^(1/3), 3 L_x
    bad |= not ok; print('%s %s: box line %s' % ('PASS' if ok else 'FAIL', c, [l for l in log.split('\n') if l.startswith('Box:')]))
ref = 'ewald'
for c in sys.argv[1:]:
    if c in ('ewald', 'allpairs'): continue
    a, b = last(ref)[-1], last(c)[-1]
    d = max(abs(float(a[k]) / float(b[k]) - 1) for k in ('T_species0', 'T_species1'))
    tol = 1e-4 if c in ('ewmix', 'fmmmix') else 1e-6
    ok = d < tol; bad |= not ok
    print('%s %s vs ewald: last-row species temperatures differ by %.1e (< %.0e)' % ('PASS' if ok else 'FAIL', c, d, tol))
    if c == 'cpuref':   # GPU fp64 Ewald against the CPU Ewald, kmodes.csv value by value
        ka = list(csv.reader(open(glob.glob('out/ewald/*Data/kmodes.csv')[0])))[1:]
        kb = list(csv.reader(open(glob.glob('out/cpuref/*Data/kmodes.csv')[0])))[1:]
        dev = max(abs(float(x) - float(y)) / (1.0 + abs(float(y))) for ra, rb in zip(ka, kb) for x, y in zip(ra[4:], rb[4:]))
        ok = len(ka) == len(kb) and dev < 1e-6; bad |= not ok
        print('%s gpu ewald vs cpu ewald: kmodes.csv %d rows, largest deviation %.1e (< 1e-6)' % ('PASS' if ok else 'FAIL', len(ka), dev))
sys.exit(1 if bad else 0)
EOF
# 3. continuation
{ base; echo "force_method=ewald"; echo "run_name=rs"; } > rs.in
"$BIN" rs.in > rsfull.log 2>&1; mv out/rs out/rsfull
MD_TEST_STOP_EVERY=70 "$BIN" rs.in > rs0.log 2>&1 || true
n=1; while [ -f out/rs/rsData/restart.in ] && [ $n -lt 6 ]; do cp out/rs/rsData/restart.in r.in; MD_TEST_STOP_EVERY=70 "$BIN" r.in > rs$n.log 2>&1 || true; n=$((n+1)); grep -q "Simulation complete" rs$((n-1)).log && break; done
for f in kmodes.csv timeseries.csv; do
  if cmp -s out/rsfull/rsData/$f out/rs/rsData/$f; then echo "PASS continuation: $f identical to the uninterrupted run ($n segments)"; else echo "FAIL continuation: $f"; FAIL=1; fi
done
# 4. refusals
for bad in "gr_steps=0" "entropy=on" "box_aspect=0" "box_aspect=5000" "kmodes_interval=0"; do
  { base | grep -v "^${bad%%=*}="; echo "force_method=ewald"; echo "$bad"; echo "run_name=bad"; } > bad.in
  if "$BIN" bad.in > bad.log 2>&1; then echo "FAIL refusal: $bad was accepted"; FAIL=1; else echo "PASS refusal: $bad ($(grep -m1 Error bad.log | cut -c1-90))"; fi
done
cd /; rm -rf "$W"
[ $FAIL = 0 ] && echo "test_box_aspect_run: all PASS" || { echo "test_box_aspect_run: FAIL"; exit 1; }
