#!/usr/bin/env python3
"""Replace the velocities of a state file by a fresh whitened Maxwellian (per species, each species
keeps its own measured temperature; exact zero mean, exact T, no M20). Positions and labels untouched.
usage: python3 tools/seeds/resample_velocities.py <in.in> <out.in> --rng R
(md-sim-46)"""
import argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--rng", type=int, required=True)
a = ap.parse_args()
arr = np.loadtxt(a.inp, skiprows=1); sp = arr[:, 8].astype(int); m = arr[:, 6:7]
rng = np.random.RandomState(a.rng)
for s in np.unique(sp):
    k = sp == s; v = arr[k, 3:6]; T = (m[k] * (v - v.mean(0)) ** 2).sum(1).mean() / 3
    xi = rng.standard_normal((k.sum(), 3)); xi -= xi.mean(0)
    w, Q = np.linalg.eigh(np.cov(xi.T, bias=True)); xi = xi @ (Q @ np.diag(w ** -0.5) @ Q.T)
    arr[k, 3:6] = xi * np.sqrt(T / m[k]); print(f"species {s}: T {T:.5f} kept, velocities redrawn (rng {a.rng})")
with open(a.out, "w") as g:
    g.write(f"{len(arr)}\n")
    for r in arr:
        g.write(f"{r[0]:.17g} {r[1]:.17g} {r[2]:.17g}  {r[3]:.17g} {r[4]:.17g} {r[5]:.17g}  {r[6]:.17g} {r[7]:.17g}  {int(r[8])}\n")
