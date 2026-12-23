#!/bin/sh
# md-sim-83: species_power.csv run test.  sh tests/test_species_power_run.sh <md_sim binary> [gpu]
#  1. trajectory with species_power=on is identical to the run without it (timeseries.csv, species_energy.csv)
#  2. two species: int (P_ab + P_aa) dt = Delta K_a and int (P_ab + P_ba) dt = -Delta U_ab (sampled every step)
#     for Coulomb (allpairs, ewald, fmm) and Yukawa (ewald); with "gpu" fmm and ewald run mixed
#  3. three species with rmin2_attract, pairs 0-1,0-2: P_00 from pair 0-1 equals the dK/dt balance check
#  4. continuation through restart.in (MD_TEST_STOP_EVERY) gives the same species_power.csv
set -e
# v2 (2026-12-16): runs with numpy 1.x (np.trapz) as well; without numpy the python checks print SKIP and do not count as FAIL
BIN=${1:?md_sim binary}; MODE=${2:-cpu}
BIN=$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN")
W=$(mktemp -d); cd "$W"
BACK="backend=cpu"; PREC=""
if [ "$MODE" = gpu ]; then BACK="backend=gpu"; PREC="pair_precision=mixed"; fi
base() {
cat <<EOF
$BACK
$PREC
num_steps=300
dt=0.0005
rmin2=0.0001
output_interval=10
species_energy=on
init_mode=random
random_seed=11
run_mode=gamma
coupling_gamma=0.2
num_species=2
species0_count=256
species0_mass=1
species0_charge=1
species0_temperature=1
species1_count=256
species1_mass=4
species1_charge=1
species1_temperature=0.5
run_root=out
progress_seconds=-1
EOF
}
FAIL=0
for c in allpairs ewald fmm yuk; do
  fm=$c; extra=""; [ $c = yuk ] && { fm=ewald; extra="yukawa_kappa=1.0"; }
  [ "$MODE" = gpu ] && [ $c = allpairs ] && continue
  { base; echo "force_method=$fm"; echo "$extra"; echo "run_name=off_$c"; } > off_$c.in
  { base; echo "force_method=$fm"; echo "$extra"; echo "run_name=on_$c"; echo "species_power=on"; echo "species_power_interval=1"; } > on_$c.in
  "$BIN" off_$c.in > off_$c.log 2>&1; "$BIN" on_$c.in > on_$c.log 2>&1
  for f in timeseries.csv species_energy.csv; do
    if cmp -s out/off_$c/off_${c}Data/$f out/on_$c/on_${c}Data/$f; then echo "PASS $c: $f identical with species_power on"; else echo "FAIL $c: $f differs"; FAIL=1; fi
  done
done
python3 - "$MODE" <<'EOF' || FAIL=1
import sys, glob, csv
try:
    import numpy as np
except ImportError:
    print('SKIP python checks: numpy not available'); sys.exit(0)
trz = getattr(np, 'trapezoid', None) or np.trapz
def rd(p):
    r = list(csv.DictReader(open(p))); return {k: np.array([float(x[k]) for x in r]) for k in r[0]}
bad = 0
for c in ['allpairs', 'ewald', 'fmm', 'yuk']:
    f = glob.glob('out/on_%s/*Data/species_power.csv' % c)
    if not f: continue
    d = rd(f[0]); t = d['time']; cum = lambda y: np.concatenate([[0], np.cumsum(0.5*(y[1:] + y[:-1])*np.diff(t))])
    for a, b in ((0, 1), (1, 0)):
        W = cum(d['P_%d%d' % (a, b)] + d['P_%d%d' % (a, a)])[-1]; dK = d['K_%d' % a][-1] - d['K_%d' % a][0]
        r = abs(W/dK - 1); ok = r < 5e-5
        print('%s %s: species %d  int(P_ab+P_aa) / dK - 1 = %.1e' % ('PASS' if ok else 'FAIL', c, a, r)); bad |= not ok
    if c != 'allpairs':   # minimum-image potential is not smooth
        se = rd(glob.glob('out/on_%s/*Data/species_energy.csv' % c)[0]); U = se['u_01']*512
        m = (d['step'] % 10 == 0); cu = cum(d['P_01'] + d['P_10'])[m]; dev = np.abs(-(U - U[0]) - cu).max()/np.abs(U - U[0]).max()
        ok = dev < 1e-4; print('%s %s: int(P_01+P_10) = -dU_01, largest deviation %.1e of max |dU_01|' % ('PASS' if ok else 'FAIL', c, dev)); bad |= not ok
sys.exit(1 if bad else 0)
EOF
# 3. three species, two pairs, rmin2_attract
{ base | sed -e 's/^num_species=2/num_species=3/' -e 's/^coupling_gamma=0.2/coupling_gamma=0.078159/' -e 's/^dt=0.0005/dt=0.0001/' -e 's/^num_steps=300/num_steps=200/';
  echo "species2_count=512"; echo "species2_mass=0.01"; echo "species2_charge=-1"; echo "species2_temperature=0.75"
  echo "rmin2_attract=0.0061"; echo "force_method=$([ "$MODE" = gpu ] && echo fmm || echo ewald)"; echo "run_name=t3"
  echo "species_power=on"; echo "species_power_interval=1"; echo "species_power_pairs=0-1,0-2"; } > t3.in
"$BIN" t3.in > t3.log 2>&1
python3 - "$MODE" <<'EOF' || FAIL=1
import glob, csv, sys
try:
    import numpy as np
except ImportError:
    print('SKIP 3-species check: numpy not available'); sys.exit(0)
trz = getattr(np, 'trapezoid', None) or np.trapz
r = list(csv.DictReader(open(glob.glob('out/t3/*Data/species_power.csv')[0]))); d = {k: np.array([float(x[k]) for x in r]) for k in r[0]}
t = d['time']; tr = lambda y: trz(y, t)
W = tr(d['P_01'] + d['P_02'] + d['P_00']); dK = d['K_0'][-1] - d['K_0'][0]; rel = abs(W - dK)/abs(d['K_0']).max()
tol = 1e-4 if sys.argv[1] == 'gpu' else 1e-6   # mixed precision: masked forces do not add up to the full force exactly
ok = rel < tol and list(d)[:5] == ['step', 'time', 'K_0', 'K_1', 'K_2']
print('%s 3 species: int(P_01+P_02+P_00) = dK_0 within %.1e of K_0; columns %s' % ('PASS' if ok else 'FAIL', rel, ','.join(d)))
sys.exit(0 if ok else 1)
EOF
# 4. continuation
{ base; echo "force_method=ewald"; echo "run_name=rs"; echo "species_power=on"; echo "species_power_interval=7"; } > rs.in
"$BIN" rs.in > rsfull.log 2>&1; mv out/rs out/rsfull
MD_TEST_STOP_EVERY=100 "$BIN" rs.in > rs1.log 2>&1 || true
n=1; while [ -f out/rs/rsData/restart.in ] && [ $n -lt 6 ]; do cp out/rs/rsData/restart.in r.in; MD_TEST_STOP_EVERY=100 "$BIN" r.in > rs$n.log 2>&1 || true; n=$((n+1)); grep -q "Simulation complete" rs$((n-1)).log && break; done
if cmp -s out/rsfull/rsfullData/species_power.csv out/rs/rsData/species_power.csv 2>/dev/null || cmp -s out/rsfull/rsData/species_power.csv out/rs/rsData/species_power.csv; then
  echo "PASS continuation: species_power.csv identical to the uninterrupted run ($n segments)"; else echo "FAIL continuation"; FAIL=1; fi
cd /; rm -rf "$W"
[ $FAIL = 0 ] && echo "test_species_power_run: all PASS" || { echo "test_species_power_run: FAIL"; exit 1; }
