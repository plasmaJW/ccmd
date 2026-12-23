#!/usr/bin/env python3
"""tile_state.py (v2.2, md-sim-88, 2026-12-23) -- repeat a cubic md-sim state file K times along z (md-sim-84, docs/BOX_ASPECT.txt).

    python3 tools/tile_state.py <cube state file> <K> --box-length L [--velocities redraw-all|redraw|keep] [--seed S]
                                [--zero-total-velocity] [--gamma G] -o <out>

Use: an equilibrium start for a long box (box_aspect=K) without the long-wavelength plasma oscillations
that init_mode=random leaves (docs/PLASMA_OSCILLATION.txt). Take an equilibrated dump of a cube of side L (N0 particles),
repeat it at z + r L (r = 0 .. K-1), and start the K box with init_mode=file, box_aspect=K and every
species<k>_count multiplied by K. In gamma mode the box is then (K N0 / K)^(1/3) = L again.

  --box-length L     side of the cube the dump came from (box_length in its run_info.txt). Required.
  --velocities redraw-all (default, v2) every copy gets new Maxwellian velocities; the species mean velocity and
                     sum m w^2 are matched to the dump (K times) over the whole K box, not copy by copy.
  --velocities redraw (v1) copy 0 keeps the dump's velocities, copies 1..K-1 are redrawn and matched copy by copy.
  --velocities keep  every copy keeps the dump's velocities: an exact replica of the cube (a check).
  --zero-total-velocity  (md-sim-88) after the above, subtract the mass-weighted mean velocity of ALL particles,
                     V = sum m v / sum m, from every particle: total momentum 0. The species temperatures and the flow
                     of one species relative to another do not change. Default off (the dump's species mean velocities are
                     kept). NVE keeps V, and so does the Langevin stage with thermostat_frame=species (the default);
                     thermostat_frame=lab gives the system a new random V.
  --gamma G          coupling_gamma of the run: the Langevin time is then also printed in t0 (t_p = sqrt(2 pi / G) t0).
  v2: positions are wrapped into [0, L) before tiling (x, y, z). The positions stay periodic in L, so density modes
  at k that are not multiples of 2 pi/L start at zero, and the cube's own wavenumbers start with K times the thermal
  potential energy: run a Langevin stage before the NVE part, at least ln(K) x thermostat_tau t_p long
  (thermostat_tau = 1: K = 8 about 2 t_p, K = 32 about 3.5 t_p, K = 128 about 5 t_p; t_p = 2 pi / omega_p
  = sqrt(2 pi / Gamma) t0, e.g. 7.9 t0 at Gamma 0.1 and 5.6 t0 at Gamma 0.2). The mode energy decays at about the Langevin friction 1/(tau t_p) or faster
  (0.4/t0 measured at K = 8, Gamma 0.2), so the rule is on the safe side. At the end of the Langevin stage the
  density power of kmodes m = K (the cube's first wavenumber) should be near its thermal value.
Lines of the input file that start with '#' are dropped; the output is one count line and
x y z vx vy vz mass charge species lines in %.17g (the md-sim state format).
"""
import argparse
import math
import random
import sys


def read_state(path):
    with open(path) as f:
        lines = [l for l in f if l.strip() and not l.lstrip().startswith('#')]
    n = int(lines[0].split()[0])
    rows = []
    for l in lines[1:n + 1]:
        p = l.split()
        if len(p) not in (8, 9):
            sys.exit("tile_state: malformed line: %s" % l.strip())
        r = [float(x) for x in p[:8]] + [int(p[8]) if len(p) == 9 else 0]
        rows.append(r)
    if len(rows) != n:
        sys.exit("tile_state: %s has %d particle lines, count line says %d" % (path, len(rows), n))
    return rows


def species_stats(rows):
    st = {}
    for r in rows:
        s = r[8]
        d = st.setdefault(s, {'n': 0, 'm': 0.0, 'p': [0.0, 0.0, 0.0]})
        d['n'] += 1
        d['m'] += r[6]
        for a in range(3):
            d['p'][a] += r[6] * r[3 + a]
    for s, d in st.items():
        d['U'] = [d['p'][a] / d['m'] for a in range(3)]
        k2 = 0.0
        for r in rows:
            if r[8] == s:
                k2 += r[6] * sum((r[3 + a] - d['U'][a]) ** 2 for a in range(3))
        d['mw2'] = k2   # sum m w^2 (3 (N_s - 1) T_s in code units)
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('state')
    ap.add_argument('K', type=int)
    ap.add_argument('--box-length', type=float, required=True)
    ap.add_argument('--velocities', choices=('redraw-all', 'redraw', 'keep'), default='redraw-all')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--zero-total-velocity', action='store_true')
    ap.add_argument('--gamma', type=float, default=0.0)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    if a.K < 1:
        sys.exit("tile_state: K must be >= 1")
    if a.gamma < 0:
        sys.exit("tile_state: --gamma must be > 0")
    rows = read_state(a.state)
    L = a.box_length
    # v2: wrap every position into [0, L) first. md-sim state files are not wrapped, and after a run the
    # unwrapped displacement is correlated with the velocity (<w_z dz> ~ diffusion); kept velocities would then
    # carry a long-wavelength outward flow in the K box. The set of positions mod L is unchanged.
    for r in rows:
        for ax in range(3):
            r[ax] -= L * math.floor(r[ax] / L)
            if r[ax] >= L:
                r[ax] -= L
    st = species_stats(rows)
    rng = random.Random(a.seed)
    out = []
    for c in range(a.K):
        block = [list(r) for r in rows]
        for r in block:
            r[2] += c * L
        redraw = (a.velocities == 'redraw-all') or (a.velocities == 'redraw' and c > 0)
        if redraw:
            for r in block:
                sig = (1.0 / r[6]) ** 0.5
                for ax in range(3):
                    r[3 + ax] = rng.gauss(0.0, sig)
        if a.velocities == 'redraw' and c > 0:   # v1 behaviour: each copy matched to the dump's species mean and sum m w^2
            for s, d in st.items():
                idx = [i for i, r in enumerate(block) if r[8] == s]
                fix_species(block, idx, d['U'], d['mw2'])
        out.extend(block)
    if a.velocities == 'redraw-all':
        # v2: match the species mean velocity and sum m w^2 (K x the dump's) over the whole K box only, not copy by
        # copy: per-copy matching suppresses the long-wavelength transverse flows below their thermal size.
        for s, d in st.items():
            idx = [i for i, r in enumerate(out) if r[8] == s]
            fix_species(out, idx, d['U'], a.K * d['mw2'])
    V = [0.0, 0.0, 0.0]
    if a.zero_total_velocity:   # md-sim-88
        mt = math.fsum(r[6] for r in out)
        for _ in range(2):      # the second pass removes the roundoff left by the first
            dV = [math.fsum(r[6] * r[3 + ax] for r in out) / mt for ax in range(3)]
            for r in out:
                for ax in range(3):
                    r[3 + ax] -= dV[ax]
            V = [V[ax] + dV[ax] for ax in range(3)]
    with open(a.out, 'w') as f:
        f.write("%d\n" % len(out))
        for r in out:
            f.write("%.17g %.17g %.17g  %.17g %.17g %.17g  %.17g %.17g  %d\n" % tuple(r))
    counts = {s: d['n'] * a.K for s, d in sorted(st.items())}
    print("tile_state v2.2: %d particles x %d = %d -> %s (positions wrapped into [0, L); velocities: %s)"
          % (len(rows), a.K, len(out), a.out, a.velocities))
    print("input lines for the K box: init_mode=file, init_file=%s, box_aspect=%d, %s"
          % (a.out, a.K, ", ".join("species%d_count=%d" % (s, c) for s, c in counts.items())))
    print("box: L_x = L_y = %.10g, L_z = %.10g (gamma mode gives the same L_x from N/K)" % (L, a.K * L))
    if a.zero_total_velocity:
        print("total velocity removed from every particle: (%.6g, %.6g, %.6g) (total momentum is now 0)" % tuple(V))
    lk = math.log(a.K)
    t0 = (", here %.1f t0 at Gamma %g" % (lk * math.sqrt(2 * math.pi / a.gamma), a.gamma)) if a.gamma > 0 else ""
    print("then: a Langevin stage of at least ln(K) x thermostat_tau t_p = %.1f t_p for thermostat_tau = 1 "
          "(t_p = sqrt(2 pi / Gamma) t0%s) before the NVE part (the cube's own wavenumbers start with K times the "
          "thermal potential energy; docs/BOX_ASPECT.txt)" % (lk, t0))


def fix_species(block, idx, U0, mw2_target):
    """shift the velocities of block[idx] to the mean U0 and rescale the random part to sum m w^2 = mw2_target"""
    mt = sum(block[i][6] for i in idx)
    U = [sum(block[i][6] * block[i][3 + ax] for i in idx) / mt for ax in range(3)]
    k2 = sum(block[i][6] * sum((block[i][3 + ax] - U[ax]) ** 2 for ax in range(3)) for i in idx)
    f = (mw2_target / k2) ** 0.5 if k2 > 0 else 0.0
    for i in idx:
        for ax in range(3):
            block[i][3 + ax] = U0[ax] + f * (block[i][3 + ax] - U[ax])


if __name__ == '__main__':
    main()
