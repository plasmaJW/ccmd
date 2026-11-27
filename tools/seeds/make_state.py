#!/usr/bin/env python3
"""Fortran DumpWrite pos/vel pair -> native md-sim state file, with each species'
mean flow removed and (optionally) its temperature rescaled.

usage: python3 tools/seeds/make_state.py <pos.csv> <vel.csv> <out.in> [T_target] [n_species0]

  T_target   physical temperature T = <|v - u_s|^2>/3 (mass 1) to scale EACH species to;
             omit or 0 = keep the temperatures, only remove the flows
  n_species0 particles of species 0 (the first block, as the Fortran code assigns);
             default N/2. Mass 1, charge 1 for both species (the flow-relaxation setup).
The positions are untouched, so the pair structure is that of the source state; with
a rescaled T it relaxes within a few plasma periods -- equilibrate before using it
(input/seeds/eq_*.in do that).
"""
import sys
import numpy as np

if len(sys.argv) < 4:
    print(__doc__)
    sys.exit(2)
pos = np.loadtxt(sys.argv[1], delimiter=",")[:, 1:4]
vel = np.loadtxt(sys.argv[2], delimiter=",")[:, 1:4]
n = len(pos)
Tt = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
n0 = int(sys.argv[5]) if len(sys.argv) > 5 else n // 2
sp = np.zeros(n, dtype=int)
sp[n0:] = 1
for s in (0, 1):
    m = sp == s
    vel[m] -= vel[m].mean(0)
    T = (vel[m] ** 2).sum(1).mean() / 3
    if Tt > 0:
        vel[m] *= np.sqrt(Tt / T)
    print(f"species {s}: {m.sum()} particles, T {T:.5f} -> {(vel[m] ** 2).sum(1).mean() / 3:.5f}, flow removed")
with open(sys.argv[3], "w") as f:
    f.write(f"{n}\n")
    for i in range(n):
        f.write(f"{pos[i,0]:.17g} {pos[i,1]:.17g} {pos[i,2]:.17g}  {vel[i,0]:.17g} {vel[i,1]:.17g} {vel[i,2]:.17g}  1 1  {sp[i]}\n")
print(f"wrote {sys.argv[3]} (N={n})")
