#!/bin/sh
# md-sim-43: what the reported temperature, the energy column and coupling_gamma mean in run_mode=gamma
# docs/UNITS.txt.
#  A. T_species in timeseries.csv  == 2 x m<w_c^2>  (w = v - species mean velocity, per Cartesian component c),
#     i.e. the gamma-mode input convention; m<w_c^2> itself is the temperature in code energy units.
#     Initial sampling: m<w_c^2> = T_input/2 (statistically).
#  B. two charges at distance r: the energy column (code energy units) == (coupling_gamma/2) q1 q2 / r,
#     species_energy.csv u_total == 2 x U/N (reported unit = code energy x 2, like the temperature).
#  => Gamma of a species = (coupling_gamma/2) / (r0 m<w_c^2>) = coupling_gamma / T_input = coupling_gamma / T_reported.
# usage: sh tests/test_units.sh [./md_sim | ./md_sim_gpu]
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim}
case "$BIN" in *gpu*) BACKEND=gpu ;; *) BACKEND=cpu ;; esac
D=output/_units_test
rm -rf $D && mkdir -p $D
cat > $D/a.in <<IN
run_mode=gamma
coupling_gamma=0.1
dt=0.001
num_steps=1
output_interval=1
init_mode=random
random_seed=11
num_species=2
species0_count=2048
species0_mass=1.0
species0_charge=1.0
species0_temperature=2.0
species1_count=2048
species1_mass=4.0
species1_charge=1.0
species1_temperature=3.0
species1_drift=0.3,0,0
force_method=allpairs
backend=$BACKEND
run_root=$D
run_name=a
dump_interval=1
progress_seconds=-1
IN
$BIN $D/a.in > $D/log_a.txt
# B: two particles, at rest, r = 0.5 (box 2^(1/3) = 1.26, so the minimum image is the only pair)
printf '2\n0 0 0  0 0 0  1 1  0\n0.5 0 0  0 0 0  1 1  0\n' > $D/two.txt
cat > $D/b.in <<IN
run_mode=gamma
coupling_gamma=0.1
dt=0.001
num_steps=1
output_interval=1
init_mode=file
init_file=$D/two.txt
num_species=1
species0_count=2
species0_mass=1.0
species0_charge=1.0
species0_temperature=1.0
force_method=allpairs
species_energy=on
backend=$BACKEND
run_root=$D
run_name=b
progress_seconds=-1
IN
$BIN $D/b.in > $D/log_b.txt
python3 - "$D" <<'PY'
import csv, glob, sys
D = sys.argv[1]
ok = True
# ---- A
f = sorted(glob.glob(D + "/a/dump/state_step*0.in"))[0]
L = [l.split() for l in open(f) if l.strip()]
rows = [list(map(float, r)) for r in L[1:]]
ts = list(csv.DictReader(open(D + "/a/aData/timeseries.csv")))[0]
Tin = {0: 2.0, 1: 3.0}
for s in (0, 1):
    R = [r for r in rows if int(r[8]) == s]; n = len(R); m = R[0][6]
    mean = [sum(r[3 + c] for r in R) / n for c in range(3)]
    mw2 = m * sum((r[3 + c] - mean[c]) ** 2 for r in R for c in range(3)) / (3 * n)   # m <w_c^2>
    rep = float(ts["T_species%d" % s])
    e1 = abs(rep / (2 * mw2) - 1)
    z = (mw2 / (Tin[s] / 2) - 1) / (2.0 / (3 * n)) ** 0.5
    print("  A species %d (m=%g, T_input=%g): m<w_c^2> = %.6f, reported T = %.6f, reported/(2 m<w_c^2>) - 1 = %.1e,"
          " m<w_c^2>/(T_input/2) - 1 = %+.4f (%+.1f sigma)" % (s, m, Tin[s], mw2, rep, e1, mw2 / (Tin[s] / 2) - 1, z))
    if e1 > 2e-6 or abs(z) > 5: ok = False
# ---- B
tb = list(csv.DictReader(open(D + "/b/bData/timeseries.csv")))[0]
U = float(tb["energy"]); Uexp = (0.1 / 2) * 1 * 1 / 0.5
se = list(csv.DictReader(open(D + "/b/bData/species_energy.csv")))[0]
ut = float(se["u_total"])
print("  B two charges, r = 0.5: energy column = %.10f, (coupling_gamma/2) q^2/r = %.10f;"
      " species_energy u_total = %.10f = 2 U/N -> %.10f" % (U, Uexp, ut, 2 * U / 2))
if abs(U / Uexp - 1) > 1e-9 or abs(ut / (2 * U / 2) - 1) > 1e-9: ok = False
print("  => Gamma(species) = (coupling_gamma/2)/m<w_c^2> = coupling_gamma/T_input: species 0 %.4f, species 1 %.4f"
      % (0.05 / (Tin[0] / 2), 0.05 / (Tin[1] / 2)))
sys.exit(0 if ok else 1)
PY
echo "PASS: units ($BACKEND): reported T = 2 m<w_c^2>, e^2 = coupling_gamma/2 in code units, Gamma = coupling_gamma/T_reported"
