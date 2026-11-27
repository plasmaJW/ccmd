#!/usr/bin/env python3
"""Start state for a NEW, independent equilibrium run, made from a dump of an old one.

(md-sim-46)
usage: python3 tools/seeds/make_eq_state.py <dump state_step*.in> <out.in> --rng R [--T T]

Why: the seeds of the first two ensembles all took their positions from ONE equilibrium
run per temperature (dumps t = 20..170). Positions decorrelate in a few time units, but
slow position variables -- above all long-wavelength fluctuations of the species
CONCENTRATION, which relax only by interdiffusion -- may carry memory between dumps.
A second, independent run removes that.

How: the two species have equal mass and charge, so the Hamiltonian is symmetric under
relabeling; an equilibrium configuration with the species labels assigned uniformly at
random (counts kept) is again an exact equilibrium configuration of the mixture, with
fresh concentration fluctuations. Velocities: fresh whitened Maxwellian per species
(exact zero mean, exact T, no M20, fresh M11/M02), no drift. T: --T, or the dump's mean
species temperature. Rows are written species 0 first.
Refuses if the species differ in mass or charge (then relabeling is not an equilibrium move).
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dump"); ap.add_argument("out")
ap.add_argument("--rng", type=int, required=True, help="use a value not used before (seed ensembles used 1)")
ap.add_argument("--T", type=float, default=0.0)
a = ap.parse_args()

arr = np.loadtxt(a.dump, skiprows=1)
pos, v_old, mq, sp = arr[:, 0:3], arr[:, 3:6], arr[:, 6:8], arr[:, 8].astype(int)
if not (np.allclose(mq[:, 0], mq[0, 0]) and np.allclose(mq[:, 1], mq[0, 1])):
    raise SystemExit("species differ in mass or charge: relabeling would not give an equilibrium state")
T_dump = np.mean([((v_old[sp == s] - v_old[sp == s].mean(0)) ** 2).sum(1).mean() / 3 for s in (0, 1)])
T = a.T if a.T > 0 else T_dump
try:
    rng = np.random.default_rng(a.rng)
    perm = rng.permutation(len(sp)); normal = rng.standard_normal
except AttributeError:                      # numpy < 1.17 (system python3 3.6)
    rng = np.random.RandomState(a.rng)
    perm = rng.permutation(len(sp)); normal = rng.standard_normal
sp_new = sp[perm]                           # same counts, random assignment to positions
same = (sp_new == sp).mean()
v = np.empty_like(v_old)
for s in (0, 1):
    m = sp_new == s
    xi = normal((m.sum(), 3))
    xi -= xi.mean(0)
    w, Q = np.linalg.eigh(np.cov(xi.T, bias=True))
    xi = xi @ (Q @ np.diag(w ** -0.5) @ Q.T)
    v[m] = xi * np.sqrt(T / mq[m, 0:1])
order = np.argsort(sp_new, kind="stable")
with open(a.out, "w") as g:
    g.write(f"{len(arr)}\n")
    for i in order:
        g.write(f"{pos[i,0]:.17g} {pos[i,1]:.17g} {pos[i,2]:.17g}  {v[i,0]:.17g} {v[i,1]:.17g} {v[i,2]:.17g}  "
                f"{mq[i,0]:.17g} {mq[i,1]:.17g}  {sp_new[i]}\n")
print(f"{a.out}: N={len(arr)} counts {np.bincount(sp_new).tolist()}, T={T:.5f} (dump {T_dump:.5f}), "
      f"labels kept {same:.3f} (random: 0.5), rng {a.rng}")
