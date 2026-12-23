#!/bin/sh
# md-sim-88: the sign of energy_health. r = sqrt((E0 - U)/K), so E - E0 = K (1 - r^2): r < 1 is an energy GAIN.
#   A run with a time step far too large (dt = b0, 256 like charges, coupling 0.1, rmin 0.005) heats. Checked on every
#   row: E - E0 from the energy column equals K (1 - r^2) with K from the temperature column, E grows, and r < 1.
#   The same system with dt = b0/50 keeps |r - 1| < 1e-4.
# usage: sh tests/test_energy_health_sign.sh [./md_sim]
set -e
cd "$(dirname "$0")/.."
CPU=${1:-./md_sim}
D=output/_energy_health_sign${SLURM_JOB_ID:+_$SLURM_JOB_ID}
rm -rf $D && mkdir -p $D
run() {   # name dt steps every
    cat > $D/$1.in <<EOF
run_mode=gamma
coupling_gamma=0.1
num_species=1
species0_count=256
species0_mass=1
species0_charge=1
species0_temperature=1
init_mode=random
random_seed=88
force_method=ewald
rmin2=2.5e-5
dt=$2
num_steps=$3
output_interval=$4
run_root=$D
run_name=$1
progress_seconds=-1
dump_interval=0
EOF
    $CPU $D/$1.in > $D/log_$1.txt 2>&1 || { cat $D/log_$1.txt; echo "FAIL: $1 did not run"; exit 1; }
}
run big 0.05 2000 200
run small 0.001 2000 200
python3 - $D <<'PY'
import sys
D = sys.argv[1]
def rows(n):
    f = [l.strip().split(",") for l in open("%s/%s/%sData/timeseries.csv" % (D, n, n))]
    c = {k: i for i, k in enumerate(f[0])}
    return [(float(r[c["temperature"]]), float(r[c["energy"]]), float(r[c["energy_health"]]),
             sum(float(r[c[k]]) ** 2 for k in ("U0_x", "U0_y", "U0_z"))) for r in f[1:]]
b = rows("big"); s = rows("small")
E0 = b[0][1]
dE = b[-1][1] - E0
worst = 0.0
for T, E, r, U2 in b:
    K = 1.5 * 256 * (T / 2.0) + 0.5 * 256 * U2   # reported temperature = 2 x code temperature, about the mean velocity
    worst = max(worst, abs((E - E0) - K * (1 - r * r)) / K)
assert dE > 0.01 * b[0][0] * 1.5 * 256 / 2, "the large time step did not heat (dE = %g)" % dE
assert b[-1][2] < 1, "energy grew by %g but energy_health = %.6f is not below 1" % (dE, b[-1][2])
assert worst < 1e-6, "E - E0 != K (1 - r^2): %.1e of K" % worst
hs = max(abs(r - 1) for _, _, r, _ in s)
assert hs < 1e-4, "dt = b0/50: |r - 1| = %.1e" % hs
print("PASS: energy_health sign: energy gained %.3g (%.0f %% of K), r = %.4f < 1; E - E0 = K (1 - r^2) to %.0e; dt b0/50: |r - 1| = %.0e"
      % (dE, 100 * dE / (1.5 * 256 * b[-1][0] / 2), b[-1][2], worst, hs))
PY
