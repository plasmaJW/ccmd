#!/usr/bin/env python3
"""Seed states with FRESH velocities: equilibrium positions + new Maxwellian velocities.

usage: python3 tools/seeds/make_resampled_seeds.py <eq dump dir> <label> [--x0 0.2] [--T T]
         [--draws 1] [--t-first 20] [--t-last 170] [--stride 10] [--t-run auto]
         [--force-method ewald] [--precision mixed] [--rng 1]

Why (docs/SEEDS.txt, "seed independence"): seeds taken from consecutive dumps of ONE
equilibrium run share its slow fluctuations -- velocity moments (M11, M02, M20) of
order 1/sqrt(N) relax on the collision time 1/nu (60-150 time units), much longer than
the dump spacing. Positions decorrelate in a few time units, velocities' moments do not.
Re-drawing the velocities removes that memory. In equilibrium the classical canonical
distribution factorizes, so (equilibrium positions, fresh Maxwellian velocities) is again
an equilibrium state: no re-equilibration run is needed.

Per seed: positions of one eq dump; per species v = whitened Maxwellian draw * sqrt(T),
so each species has EXACTLY zero mean velocity and covariance T*I (no M20, exact T),
then the drift u_s = +-x0 sqrt(T) along x is added. M11, M02 are fresh noise.
T: --T, or (default) the mean species temperature measured in that dump.
--draws K: K independent velocity draws per dump (different positions are still better).
Writes input/seeds/<label>/state_<label>_sNN.in, seed_<label>_sNN.in (init_mode=file, no
drift keys) and run_seeds_<label>.sh, as make_seed_inputs.py does.
"""
import argparse
import glob
import os
import re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("ddir"); ap.add_argument("label")
ap.add_argument("--x0", type=float, default=0.2); ap.add_argument("--T", type=float, default=0.0)
ap.add_argument("--draws", type=int, default=1)
ap.add_argument("--moments", default="M02 M20 M11")
ap.add_argument("--t-first", type=float, default=20); ap.add_argument("--t-last", type=float, default=170)
ap.add_argument("--stride", type=float, default=10, help="use dumps every this many time units")
ap.add_argument("--t-run", type=float, default=0); ap.add_argument("--force-method", default="ewald")
ap.add_argument("--precision", default="mixed"); ap.add_argument("--rng", type=int, default=1)
ap.add_argument("--output-interval", type=int, default=100,
                help="timeseries/moment interval in steps (100 = t 0.1; the FP64 energy diagnostic is computed "
                     "at every output step and costs ~40%% of a mixed step at interval 10)")
a = ap.parse_args()

files = []
for f in glob.glob(os.path.join(a.ddir, "state_step*.in")):
    t = int(re.search(r"state_step(\d+)\.in", f).group(1)) * 1e-3
    if a.t_first - 1e-9 <= t <= a.t_last + 1e-9 and abs((t - a.t_first) / a.stride - round((t - a.t_first) / a.stride)) < 1e-6:
        files.append((t, f))
files.sort()
if not files:
    raise SystemExit(f"no dumps with {a.t_first} <= t <= {a.t_last} (stride {a.stride}) in {a.ddir}")
odir = os.path.join("input", "seeds", a.label)
os.makedirs(odir, exist_ok=True)
try:
    rng = np.random.default_rng(a.rng)
except AttributeError:          # numpy < 1.17 (system python3 3.6 on a GH200 cluster)
    rng = np.random.RandomState(a.rng)
names = []
k = 0
print(f"{'seed':16s} {'dump t':>7s} {'T':>8s}")
for t, f in files:
    arr = np.loadtxt(f, skiprows=1)
    pos, v_old, mq, sp = arr[:, 0:3], arr[:, 3:6], arr[:, 6:8], arr[:, 8].astype(int)
    T_dump = np.mean([((v_old[sp == s] - v_old[sp == s].mean(0)) ** 2).sum(1).mean() / 3 for s in (0, 1)])
    T = a.T if a.T > 0 else T_dump
    us = a.x0 * np.sqrt(T)
    for d in range(a.draws):
        k += 1
        v = np.empty_like(v_old)
        for s, sign in ((0, +1), (1, -1)):
            m = sp == s
            xi = rng.standard_normal((m.sum(), 3))
            xi -= xi.mean(0)
            C = np.cov(xi.T, bias=True)
            w, Q = np.linalg.eigh(C)
            xi = xi @ (Q @ np.diag(w ** -0.5) @ Q.T)          # exact identity covariance
            v[m] = xi * np.sqrt(T / mq[m, 0:1])               # mass column (here 1)
            v[m, 0] += sign * us
        name = f"seed_{a.label}_s{k:02d}"
        st = os.path.join(odir, f"state_{a.label}_s{k:02d}.in")
        with open(st, "w") as g:
            g.write(f"{len(arr)}\n")
            for i in range(len(arr)):
                g.write(f"{pos[i,0]:.17g} {pos[i,1]:.17g} {pos[i,2]:.17g}  {v[i,0]:.17g} {v[i,1]:.17g} {v[i,2]:.17g}  "
                        f"{mq[i,0]:.17g} {mq[i,1]:.17g}  {sp[i]}\n")
        tr = a.t_run if a.t_run > 0 else (40.0 if T < 1.5 else 120.0)
        with open(os.path.join(odir, name + ".in"), "w") as g:
            g.write(f"""# seed {k} of the {a.label} ensemble (tools/seeds/make_resampled_seeds.py)
# positions: {f} (t = {t:g}); velocities: fresh Maxwellian draw (rng {a.rng}, draw {d + 1}), whitened,
# T = {T:.5f} (dump T = {T_dump:.5f}); drift +-{us:.5f} along x already in the velocities (x0 = {a.x0})
# md_check: new_experiment
backend=gpu
gpu_block_size=256
force_method={a.force_method}
pair_precision={a.precision}
run_mode=gamma
coupling_gamma=0.1
rmin2=0.0001
dt=0.001
start_step=0
num_steps={int(round(tr * 1000))}
run_root=output
run_name={name}
output_interval={a.output_interval}
dump_interval=0
moments={a.moments}
moment_interval={a.output_interval}
progress_seconds=120
init_mode=file
init_file={st}
num_species=2
species0_count={int((sp == 0).sum())}
species0_mass=1.0
species0_charge=1.0
species1_count={int((sp == 1).sum())}
species1_mass=1.0
species1_charge=1.0
""")
        names.append(name)
        print(f"{name:16s} {t:7.1f} {T:8.5f}")
sh = os.path.join(odir, f"run_seeds_{a.label}.sh")
with open(sh, "w") as g:
    g.write(f"""#!/bin/sh
# runs the {a.label} seeds in order; usage: sh {sh} [first last]   (default all {len(names)})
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
with open(os.path.join(odir, f"cases_{a.label}.txt"), "w") as g:
    g.write("".join(os.path.join(odir, n + ".in") + "\n" for n in names))
print(f"\nwrote {len(names)} seeds (state files + inputs) and {sh}")
