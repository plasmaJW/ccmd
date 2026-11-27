#!/bin/sh
# md-sim-77: long-wavelength plasma-oscillation note and tools/analysis/modes_check.py
# (docs/PLASMA_OSCILLATION.txt).
#   1. the start-of-run note: printed for an OCP random start with the rescale thermostat at
#      k lambda_D < 0.3 (N 4096, Gamma 1: k lambda_D = 0.111), and NOT printed for the same input with
#      thermostat_type=langevin, with two species of different Z/m, at k lambda_D > 0.3 (N 128,
#      Gamma 0.1), or with init_mode=file
#   2. modes_check.py on synthetic states (N 4096, L 16): uncorrelated positions and Maxwell velocities
#      -> "thermal", S ~ 1; a longitudinal current u_x = A cos(k x) at k = 2 pi/L added -> RL(1,0,0) >> 1 and
#      "EXCITED", RT and the other axes ~ 1; a transverse flow u_y(x) -> RT(1,0,0) >> 1, RL ~ 1
# usage: sh tests/test_modes_check.sh [./md_sim]
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim}
D=output/_modes_test${SLURM_JOB_ID:+_$SLURM_JOB_ID}
rm -rf $D && mkdir -p $D
fail() { echo "FAIL: $*"; exit 1; }
mk() {   # name, key=value ...
    nm=$1; shift
    { echo run_mode=gamma; echo coupling_gamma=1.0; echo rmin2=0.0001; echo dt=0.001
      echo num_steps=1; echo output_interval=1; echo force_method=allpairs; echo moments=none
      echo progress_seconds=-1; echo run_root=$D; echo run_name=$nm; echo init_mode=random; echo random_seed=5
      echo num_species=1; echo species0_count=4096; echo species0_temperature=1.0; echo thermostat_steps=1
      for x in "$@"; do echo "$x"; done; } > $D/$nm.in
}
note() { grep -q "Note: init_mode=random gives the longest wavelength" "$1"; }
mk a dump_interval=1
$BIN $D/a.in > $D/log_a.txt 2>&1 || fail "run a"
note $D/log_a.txt || fail "note missing (OCP, random, rescale)"
grep -q "k lambda_D = 0.111" $D/log_a.txt || fail "k lambda_D not 0.111: $(grep 'k lambda_D' $D/log_a.txt)"
mk b thermostat_type=langevin
$BIN $D/b.in > $D/log_b.txt 2>&1 || fail "run b"
note $D/log_b.txt && fail "note printed with thermostat_type=langevin"
mk c num_species=2 species0_count=2048 species1_count=2048 species1_mass=5.0 species1_temperature=1.0
$BIN $D/c.in > $D/log_c.txt 2>&1 || fail "run c"
note $D/log_c.txt && fail "note printed for two species with different Z/m"
mk d species0_count=128 coupling_gamma=0.1
$BIN $D/d.in > $D/log_d.txt 2>&1 || fail "run d"
note $D/log_d.txt && fail "note printed at k lambda_D > 0.3"
ST=$(ls $D/a/dump/state_step*.in | tail -n 1)
[ -n "$ST" ] || fail "no dump from run a"
mk e init_mode=file init_file=$ST
$BIN $D/e.in > $D/log_e.txt 2>&1 || fail "run e"
note $D/log_e.txt && fail "note printed with init_mode=file"
echo "  note: OCP random + rescale (k lambda_D 0.111) yes; langevin, two Z/m, k lambda_D > 0.3, init_mode=file no"

python3 - $D <<'PY' || fail "synthetic states"
import sys, subprocess, json
import numpy as np
d = sys.argv[1]
rng = np.random.default_rng(1)
N, L = 4096, 16.0
def write(name, P, V):
    with open("%s/%s.in" % (d, name), "w") as f:
        f.write("%d\n" % N)
        for p, v in zip(P, V):
            f.write("%.10f %.10f %.10f %.10f %.10f %.10f 1 1 0\n" % (*p, *v))
P = rng.random((N, 3)) * L
V = rng.normal(size=(N, 3)) * np.sqrt(0.5)
write("thermal", P, V)
k = 2 * np.pi / L
VL = V.copy(); VL[:, 0] += 0.3 * np.cos(k * P[:, 0])       # longitudinal current along x, k along x
write("long", P, VL)
VT = V.copy(); VT[:, 1] += 0.3 * np.cos(k * P[:, 0])       # transverse: u_y(x)
write("trans", P, VT)
out = subprocess.run([sys.executable, "tools/analysis/modes_check.py", d + "/thermal.in", d + "/long.in", d + "/trans.in",
                      "--L", "16", "--json", d + "/modes.json", "--quiet"], capture_output=True, text=True)
assert out.returncode == 0, out.stderr
r = json.load(open(d + "/modes.json"))
th, lo, tr = (r["%s/%s.in" % (d, n)] for n in ("thermal", "long", "trans"))
assert th["verdict"].startswith("thermal") and th["mean_RL_axes"] < 3, th["mean_RL_axes"]
x = lo["mean"]["axes(1, 0, 0)"]
assert x["RL"] > 100 and x["RT"] < 5 and lo["verdict"].startswith("EXCITED"), x
assert lo["mean"]["axes(0, 1, 0)"]["RL"] < 10 and lo["mean"]["axes(0, 0, 1)"]["RL"] < 10
y = tr["mean"]["axes(1, 0, 0)"]
assert y["RT"] > 50 and y["RL"] < 10 and tr["verdict"].startswith("thermal"), y
print("    thermal: mean RL(axes) %.2f; longitudinal u_x(x): RL(100) %.0f, RT %.2f -> %s; transverse u_y(x): RT(100) %.0f, RL %.2f"
      % (th["mean_RL_axes"], x["RL"], x["RT"], lo["verdict"].split()[0], y["RT"], y["RL"]))
PY
echo "PASS: plasma-oscillation note (when and only when it applies) and modes_check.py (thermal, longitudinal, transverse)"
