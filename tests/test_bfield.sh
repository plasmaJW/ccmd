#!/bin/sh
# Uniform magnetic field (docs/BFIELD.txt; md-sim-48-hb1/hb2, main code md-sim-50).
#   sh tests/test_bfield.sh [binary]          (make test: ./md_sim; make gpu-chain-test: ./md_sim_gpu)
#  1. forces off: two particles (different Z/m) follow the exact helix; v exact to roundoff, |v_perp| kept
#  2. bfield=0 and no bfield key give byte-identical output (the B = 0 path is the old integrator)
#  3. interacting OCP at beta = 30: energy conserved as well as at B = 0; A, M_par, M_perp, T_par, T_perp
#     of the last bmom.csv row = the same moments computed from the final state file
#  4. split run (dump + start_step + bmom_vt) = one run, byte for byte, bmom.csv included
#  5. periodic checkpoint writes bmom_vt into restart.in; run_info.txt records bfield_used and bmom_vt_used
#  6. (GPU binary only) GPU == CPU at beta = 30 after 100 steps
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim}
case "$BIN" in *gpu*) BK=gpu ;; *) BK=cpu ;; esac
T=output/test_bfield_$BK
rm -rf $T && mkdir -p $T
fail() { echo "test_bfield: FAIL: $*"; exit 1; }

# ---- 1 ------------------------------------------------------------------------------------
cat > $T/gyro_p.in <<EOF
2
0 0 0  1.0 0.0 0.3  1.0 1.0
5 5 5  0.0 -2.0 -0.3  2.0 3.0
EOF
cat > $T/gyro.in <<EOF
num_steps=4000
dt=0.001
box_length=1000
gamma=0.0
output_interval=1000
init_mode=file
init_file=$T/gyro_p.in
bfield=2.0
moments=none
run_dir=off
output_file=$T/gyro.csv
dump_dir=$T/gyro_dump
progress_seconds=-1
backend=$BK
EOF
$BIN $T/gyro.in > $T/gyro.log
python3 - $T/gyro_dump/state_step0000004000.in <<'EOF' || fail "helix"
import math, sys
rows = open(sys.argv[1]).read().split('\n')[1:3]
init = [(0,0,0,1.0,0.0,0.3,1,1), (5,5,5,0,-2,-0.3,2,3)]
for l, (x0,y0,z0,vx,vy,vz,m,q) in zip(rows, init):
    f = list(map(float, l.split())); W = q * 2.0 / m; t = 4.0; s, c = math.sin(W*t), math.cos(W*t)
    ex = (x0 + (vx*s + vy*(1-c))/W, y0 + (vx*(c-1) + vy*s)/W, z0 + vz*t, vx*c + vy*s, -vx*s + vy*c, vz)
    ev = max(abs(f[i]-ex[i]) for i in range(3, 6)); ep = max(abs(f[i]-ex[i]) for i in range(3))
    dvp = abs(math.hypot(f[3], f[4]) - math.hypot(vx, vy))
    print(f"  helix: |dv| {ev:.1e}  |dx| {ep:.1e} (O((Omega dt)^2))  d|v_perp| {dvp:.1e}")
    assert ev < 1e-11 and dvp < 1e-11 and ep < 1e-6
EOF

# ---- 2 ------------------------------------------------------------------------------------
base() {   # $1 name, $2 extra line
cat > $T/$1.in <<EOF
run_mode=gamma
coupling_gamma=0.05
num_steps=$3
dt=0.00141
rmin2=0.0001
output_interval=100
init_mode=${4:-random}
${5:-random_seed=11}
num_species=1
species0_count=216
species0_mass=1
species0_charge=1
species0_temperature=1
moments=none
run_dir=off
output_file=$T/$1/ts.csv
dump_dir=$T/$1/dump
progress_seconds=-1
backend=$BK
$2
EOF
mkdir -p $T/$1
}
base b0none "" 400
base b0zero "bfield=0" 400
$BIN $T/b0none.in > /dev/null
$BIN $T/b0zero.in > /dev/null
cmp $T/b0none/ts.csv $T/b0zero/ts.csv || fail "bfield=0 changed the output"
cmp $T/b0none/dump/state_step0000000400.in $T/b0zero/dump/state_step0000000400.in || fail "bfield=0 changed the state"
echo "  bfield=0: byte-identical to no field"

# ---- 3 ------------------------------------------------------------------------------------
base e0 "bmom=on" 2000
base e30 "bfield_beta=30
bmom=on" 2000
$BIN $T/e0.in > $T/e0.log
$BIN $T/e30.in > $T/e30.log
grep -q "beta = Omega/omega_p = 30" $T/e30.log || fail "beta not resolved"
python3 - $T <<'EOF' || fail "energy / bmom"
import sys, csv
T = sys.argv[1]
def health(f):
    r = list(csv.DictReader(open(f)))
    return max(abs(float(x['energy_health']) - 1) for x in r)
h0, h30 = health(f"{T}/e0/ts.csv"), health(f"{T}/e30/ts.csv")
print(f"  max |health-1|: B=0 {h0:.1e}, beta=30 {h30:.1e}")
assert h30 < max(10 * h0, 1e-5)
EOF
# bmom row of the final step = the same moments computed here from the final state (same fixed v_T)
python3 - $T <<'EOF' || fail "bmom vs state file"
import sys, csv, math
T = sys.argv[1]
r = list(csv.DictReader(open(f"{T}/e30/bmom.csv")))
first, last = r[0], r[-1]
assert int(last['step']) == 2000
vt = math.sqrt((float(first['T_par']) + 2*float(first['T_perp'])) / 3)   # T_rep = 2 m <w^2>/3 = v_T^2 (m = 1)
rows = [list(map(float, l.split())) for l in open(f"{T}/e30/dump/state_step0000002000.in").read().split('\n')[1:] if l.strip()]
n = len(rows); V = [sum(x[3+k] for x in rows) / n for k in range(3)]
w = [(x[3]-V[0], x[4]-V[1], x[5]-V[2]) for x in rows]
szz = sum(c[2]**2 for c in w)/n; spp = sum(c[0]**2+c[1]**2 for c in w)/n
s3 = sum(c[2]**3 for c in w)/n; sp1 = sum(c[2]*(c[0]**2+c[1]**2) for c in w)/n
want = {'T_par': 2*szz, 'T_perp': spp, 'A': (szz-0.5*spp)/vt**2, 'M_par': s3/vt**3, 'M_perp': sp1/vt**3}
for k, b in want.items():
    a = float(last[k]); print(f"  {k}: bmom {a:+.8e}  state {b:+.8e}")
    assert abs(a - b) < 1e-9 + 1e-7 * abs(b), k
EOF

# ---- 4 ------------------------------------------------------------------------------------
base full "bfield_beta=10
bmom=on
bmom_vt=1.0" 600
base half1 "bfield_beta=10
bmom=on
bmom_vt=1.0" 300
$BIN $T/full.in > /dev/null
$BIN $T/half1.in > /dev/null
base half2 "bfield_beta=10
bmom=on
bmom_vt=1.0
start_step=300
continue_run=on" 300 file "init_file=$T/half1/dump/state_step0000000300.in"
sed -i "s|^output_file=.*|output_file=$T/half1/ts.csv|; s|^dump_dir=.*|dump_dir=$T/half1/dump|" $T/half2.in
$BIN $T/half2.in > /dev/null
cmp $T/full/dump/state_step0000000600.in $T/half1/dump/state_step0000000600.in || fail "split run state differs"
cmp $T/full/bmom.csv $T/half1/bmom.csv || fail "split run bmom.csv differs"
echo "  split run: state and bmom.csv byte-identical to one run"

# ---- 5 ------------------------------------------------------------------------------------
base ck "bfield_beta=10
bmom=on
checkpoint_seconds=0.000001" 300
sed -i 's/^run_dir=off/run_dir=on/; s|^output_file=.*||; s|^dump_dir=.*||' $T/ck.in
echo "run_root=$T/ck_root" >> $T/ck.in
echo "run_name=ck" >> $T/ck.in
$BIN $T/ck.in > /dev/null
grep -q '^bmom_vt=' $T/ck_root/ck/ckData/restart.in || fail "restart.in without bmom_vt"
echo "  restart.in carries $(grep '^bmom_vt=' $T/ck_root/ck/ckData/restart.in)"

grep -q '^bfield_used' $T/ck_root/ck/ckData/run_info.txt || fail "run_info.txt without bfield_used"
grep -q '^bmom_vt_used' $T/ck_root/ck/ckData/run_info.txt || fail "run_info.txt without bmom_vt_used"
echo "  run_info.txt records bfield_used and bmom_vt_used"

# ---- 5b. extend_runs keeps bmom's v_T (md-sim-50) ----------------------------------------
for nm in x300:300 x600:600; do
  n=${nm%%:*}; st=${nm##*:}
  base $n "bfield_beta=10
bmom=on" $st
  sed -i 's/^run_dir=off/run_dir=on/; s|^output_file=.*||; s|^dump_dir=.*||' $T/$n.in
  printf 'run_root=%s\nrun_name=%s\n' $T/xr $n >> $T/$n.in
  $BIN $T/$n.in > /dev/null
done
python3 tools/runs/extend_runs.py --inplace --t-end $(python3 -c "print(600*0.00141)") --out $T/xl.txt $T/x300.in > $T/xe.txt || fail "extend_runs"
grep -q "bmom v_T" $T/xe.txt || fail "extend_runs did not carry bmom v_T"
$BIN $T/xr/x300/x300Data/restart.in > /dev/null
cmp -s $T/xr/x300/x300Data/bmom.csv $T/xr/x600/x600Data/bmom.csv || fail "extended bmom.csv differs from the straight run"
echo "  extend_runs (300 -> 600 steps): bmom.csv == straight run (v_T carried)"

# ---- 6 (GPU) --------------------------------------------------------------------------------
if [ $BK = gpu ]; then
  [ -x ./md_sim ] || fail "./md_sim (CPU) needed for the GPU == CPU check"
  base gc "bfield_beta=30" 100
  sed "s/^backend=gpu/backend=cpu/; s|$T/gc/|$T/gcc/|g" $T/gc.in > $T/gcc.in; mkdir -p $T/gcc
  $BIN $T/gc.in > /dev/null
  ./md_sim $T/gcc.in > /dev/null
  python3 - $T/gc/dump/state_step0000000100.in $T/gcc/dump/state_step0000000100.in <<'EOF' || fail "GPU != CPU"
import sys
a = [list(map(float, l.split()[:6])) for l in open(sys.argv[1]).read().split('\n')[1:] if l.strip()]
b = [list(map(float, l.split()[:6])) for l in open(sys.argv[2]).read().split('\n')[1:] if l.strip()]
dv = max(abs(x[k]-y[k]) for x, y in zip(a, b) for k in range(3, 6))
dx = max(abs(x[k]-y[k]) for x, y in zip(a, b) for k in range(3))
print(f"  GPU vs CPU, beta 30, 100 steps: max |dv| {dv:.2e}, max |dx| {dx:.2e}")
assert dv < 1e-8 and dx < 1e-8
EOF
fi
echo "PASS: magnetic field (helix, B = 0 identical, energy, bmom, split run, restart, backend=$BK)"
