#!/usr/bin/env python3
"""Seed inputs for the flow-relaxation ensemble: one run per equilibrium dump.

usage: python3 tools/seeds/make_seed_inputs.py <eq dump dir> <label> [x0=0.2] [t_run]
                                               [t_first=20] [t_last=170] [force_method=ewald]
                                               [pair_precision=mixed]

For every native dump state_step*.in in <eq dump dir> with t_first <= t <= t_last:
  - measures each species' mean velocity u_s and temperature T_s = <|v-u_s|^2>/3,
  - sets species drifts so that the run starts with u_0 = +x0 sqrt(T), u_1 = -x0 sqrt(T)
    (T = mean of the two), i.e. dU = x0 sqrt(4T): the SAME initial x0 at every temperature,
  - writes input/seeds/<label>/seed_<label>_sNN.in (run_name seed_<label>_sNN)
and a script input/seeds/<label>/run_seeds_<label>.sh that runs them one after another
(set CUDA_VISIBLE_DEVICES to pick the GPU; pass "a b" to run only seeds a..b).

t_run default: 40 if T < 1.5 else 120 (the windows of the u05_T23 analysis).
dt = 0.001 is assumed (dump step / 1000 = time).
"""
import glob
import os
import re
import sys
import numpy as np

if len(sys.argv) < 3:
    print(__doc__)
    sys.exit(2)
ddir, label = sys.argv[1], sys.argv[2]
x0 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
t_run = float(sys.argv[4]) if len(sys.argv) > 4 and float(sys.argv[4]) > 0 else None
t_first = float(sys.argv[5]) if len(sys.argv) > 5 else 20
t_last = float(sys.argv[6]) if len(sys.argv) > 6 else 170
fm = sys.argv[7] if len(sys.argv) > 7 else "ewald"
prec = sys.argv[8] if len(sys.argv) > 8 else "mixed"

files = []
for f in glob.glob(os.path.join(ddir, "state_step*.in")):
    step = int(re.search(r"state_step(\d+)\.in", f).group(1))
    t = step * 1e-3
    if t_first - 1e-9 <= t <= t_last + 1e-9:
        files.append((step, f))
files.sort()
if not files:
    sys.exit(f"no dumps with {t_first} <= t <= {t_last} in {ddir}")
odir = os.path.join("input", "seeds", label)
os.makedirs(odir, exist_ok=True)
names = []
print(f"{'seed':10s} {'dump':>30s} {'T':>8s} {'u0_now':>9s} {'u1_now':>9s} {'drift0':>9s} {'drift1':>9s}")
for k, (step, f) in enumerate(files, 1):
    a = np.loadtxt(f, skiprows=1)
    v, sp = a[:, 3:6], a[:, 8].astype(int)
    u = [v[sp == s].mean(0) for s in (0, 1)]
    T = np.mean([((v[sp == s] - u[s]) ** 2).sum(1).mean() / 3 for s in (0, 1)])
    us = x0 * np.sqrt(T)
    tr = t_run if t_run else (40.0 if T < 1.5 else 120.0)
    d0 = np.array([us, 0, 0]) - u[0]
    d1 = np.array([-us, 0, 0]) - u[1]
    name = f"seed_{label}_s{k:02d}"
    names.append(name)
    with open(os.path.join(odir, name + ".in"), "w") as g:
        g.write(f"""# seed {k} of the {label} ensemble (tools/seeds/make_seed_inputs.py)
# start: {f}  (T = {T:.5f}, species flows before drift: {u[0][0]:+.5f}, {u[1][0]:+.5f} in x)
# initial x0 = dU/sqrt(4T) = {x0}; u_s = +-{us:.5f}  (drifts below = target - current flow)
# md_check: new_experiment
backend=gpu
gpu_block_size=256
force_method={fm}
pair_precision={prec}
run_mode=gamma
coupling_gamma=0.1
rmin2=0.0001
dt=0.001
start_step=0
num_steps={int(round(tr * 1000))}
run_root=output
run_name={name}
output_interval=10
dump_interval=0
moments=M02 M20 M11
moment_interval=100
progress_seconds=120
init_mode=file
init_file={f}
num_species=2
species0_count={int((sp == 0).sum())}
species0_mass=1.0
species0_charge=1.0
species0_drift={d0[0]:.10f},{d0[1]:.10f},{d0[2]:.10f}
species1_count={int((sp == 1).sum())}
species1_mass=1.0
species1_charge=1.0
species1_drift={d1[0]:.10f},{d1[1]:.10f},{d1[2]:.10f}
""")
    print(f"{name:10s} {os.path.basename(f):>30s} {T:8.4f} {u[0][0]:+9.5f} {u[1][0]:+9.5f} {d0[0]:+9.5f} {d1[0]:+9.5f}")
sh = os.path.join(odir, f"run_seeds_{label}.sh")
with open(sh, "w") as g:
    g.write(f"""#!/bin/sh
# runs the {label} seeds in order; usage: sh {sh} [first last]   (default all {len(names)})
# GPU choice: CUDA_VISIBLE_DEVICES=1 sh {sh} 9 16
first=${{1:-1}}; last=${{2:-{len(names)}}}
i=1
for f in {' '.join(os.path.join(odir, n + '.in') for n in names)}; do
  if [ $i -ge $first ] && [ $i -le $last ]; then
    echo "=== seed $i: $f"
    ./md_sim_gpu "$f" || exit 1
  fi
  i=$((i+1))
done
""")
with open(os.path.join(odir, f"cases_{label}.txt"), "w") as g:
    g.write("".join(os.path.join(odir, n + ".in") + "\n" for n in names))
print(f"\nwrote {len(names)} inputs and {sh}")
