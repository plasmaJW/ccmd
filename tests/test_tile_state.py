#!/usr/bin/env python3
"""md-sim-86: checks of tools/tile_state.py (v2) without md_sim and without numpy.

    python3 tests/test_tile_state.py [tools/tile_state.py]

A synthetic cube (N0 = 512, two species, masses 1 and 4) whose positions are NOT wrapped and are correlated with the
velocities (x = x0 + 20 v, as after a long run without wrapping) is tiled K = 8 times:
  1. redraw-all (default): N = K N0; x, y in [0, L), z in [0, K L); species mean velocity equals the dump's;
     sum m w^2 per species equals K times the dump's; the m = 1, 2, 3 u_z sin amplitudes are thermal (|a| < 4 rms).
     (The tile_state v1 of md-sim-85, which did not wrap and kept copy 0's velocities, gives up to 4.6 rms, one-signed, on this cube.)
  3. (md-sim-88) --zero-total-velocity: total momentum 0, species temperatures and relative flow unchanged, positions
     unchanged, for redraw-all and keep; without the option the file does not depend on --gamma. The printed Langevin
     time in t0 is ln(K) sqrt(2 pi / G) for G = 0.02, 0.1, 0.2, and no fixed Gamma is printed without --gamma.
  2. keep: copy r is the wrapped dump shifted by r L along z, velocities unchanged.
Prints PASS/FAIL lines; exit status 1 on a failure.
"""
import math
import os
import random
import subprocess
import sys
import tempfile

TOOL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "tile_state.py")
N0, K, T = 512, 8, 0.375
L = N0 ** (1.0 / 3.0)
fails = 0


def check(ok, msg):
    global fails
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails += 1


def read(path):
    with open(path) as f:
        lines = [l.split() for l in f if l.strip() and not l.startswith('#')]
    n = int(lines[0][0])
    rows = [[float(x) for x in r[:8]] + [int(r[8])] for r in lines[1:1 + n]]
    assert len(rows) == n
    return rows


def species_stats(rows, s):
    idx = [r for r in rows if r[8] == s]
    mt = sum(r[6] for r in idx)
    U = [sum(r[6] * r[3 + a] for r in idx) / mt for a in range(3)]
    mw2 = sum(r[6] * sum((r[3 + a] - U[a]) ** 2 for a in range(3)) for r in idx)
    return U, mw2, idx


def uz_sin(rows, s, m):
    U, _, idx = species_stats(rows, s)
    Lz = K * L
    a = 2.0 / len(idx) * sum((r[5] - U[2]) * math.sin(2 * math.pi * m * r[2] / Lz) for r in idx)
    rms = math.sqrt(2.0 * T / idx[0][6] / len(idx))
    return a / rms


rng = random.Random(3)
with tempfile.TemporaryDirectory() as d:
    cube = os.path.join(d, "cube.in")
    rows0 = []
    for i in range(N0):
        s = 0 if i < N0 // 2 else 1
        m = 1.0 if s == 0 else 4.0
        v = [rng.gauss(0.0, math.sqrt(T / m)) for _ in range(3)]
        x = [rng.uniform(-L / 2, L / 2) + 20.0 * v[a] for a in range(3)]
        rows0.append(x + v + [m, 1.0, s])
    with open(cube, "w") as f:
        f.write("%d\n" % N0)
        for r in rows0:
            f.write("%.17g %.17g %.17g %.17g %.17g %.17g %g %g %d\n" % tuple(r))

    def tile(mode, out):
        subprocess.run([sys.executable, TOOL, cube, str(K), "--box-length", repr(L), "--velocities", mode,
                        "--seed", "8601", "-o", out], check=True, stdout=subprocess.DEVNULL)
        return read(out)

    # 1. redraw-all
    t = tile("redraw-all", os.path.join(d, "ra.in"))
    check(len(t) == K * N0, "redraw-all: N = K N0 = %d" % (K * N0))
    inside = all(0 <= r[0] < L and 0 <= r[1] < L and 0 <= r[2] < K * L for r in t)
    check(inside, "redraw-all: positions wrapped (x, y in [0, L), z in [0, K L))")
    for s in (0, 1):
        U0, mw0, _ = species_stats(rows0, s)
        U1, mw1, _ = species_stats(t, s)
        du = max(abs(U1[a] - U0[a]) for a in range(3))
        check(du < 1e-12, "redraw-all species %d: mean velocity equals the dump's (max diff %.1e)" % (s, du))
        check(abs(mw1 / (K * mw0) - 1) < 1e-12, "redraw-all species %d: sum m w^2 = K x dump (ratio - 1 = %.1e)"
              % (s, mw1 / (K * mw0) - 1))
        a = [uz_sin(t, s, m) for m in (1, 2, 3)]
        check(max(abs(x) for x in a) < 4.0, "redraw-all species %d: u_z sin m=1..3 / thermal rms = %s (|.| < 4)"
              % (s, ", ".join("%+.2f" % x for x in a)))
    # 2. keep: exact replica of the wrapped cube
    tk = tile("keep", os.path.join(d, "keep.in"))
    worst = 0.0
    for r in range(K):
        for i, q in enumerate(rows0):
            p = tk[r * N0 + i] if len(tk) == K * N0 else None
            w = [q[a] - L * math.floor(q[a] / L) for a in range(3)]
            w[2] += r * L
            worst = max(worst, max(abs(p[a] - w[a]) for a in range(3)), max(abs(p[3 + a] - q[3 + a]) for a in range(3)))
    check(worst < 1e-9 * L * K, "keep: copy r = wrapped dump + r L along z, velocities unchanged (max diff %.1e)" % worst)

    # 3. md-sim-88: --zero-total-velocity, --gamma
    def tile2(mode, out, *extra):
        o = subprocess.run([sys.executable, TOOL, cube, str(K), "--box-length", repr(L), "--velocities", mode,
                            "--seed", "8601", "-o", out] + list(extra), check=True, capture_output=True, text=True).stdout
        return read(out), o

    for mode in ("redraw-all", "keep"):
        ref = tile(mode, os.path.join(d, "r.in"))
        z, _ = tile2(mode, os.path.join(d, "z.in"), "--zero-total-velocity")
        mt = sum(r[6] for r in z)
        P0 = max(abs(math.fsum(r[6] * r[3 + a] for r in ref)) / mt for a in range(3))
        P1 = max(abs(math.fsum(r[6] * r[3 + a] for r in z)) / mt for a in range(3))
        check(P0 > 1e-3 and P1 < 1e-15, "%s --zero-total-velocity: |V| %.1e -> %.1e" % (mode, P0, P1))
        worst, rel = 0.0, 0.0
        u = {}
        for s in (0, 1):
            Ua, ma, _ = species_stats(ref, s)
            Ub, mb, _ = species_stats(z, s)
            worst = max(worst, abs(mb / ma - 1))
            u[s] = (Ua, Ub)
        for a in range(3):
            rel = max(rel, abs((u[1][0][a] - u[0][0][a]) - (u[1][1][a] - u[0][1][a])))
        check(worst < 1e-12 and rel < 1e-13, "%s: species sum m w^2 (%.0e) and relative flow (%.0e) unchanged" % (mode, worst, rel))
        check(all(p[:3] == q[:3] and p[6:] == q[6:] for p, q in zip(ref, z)), "%s: positions, masses, charges unchanged" % mode)
    base, o0 = tile2("redraw-all", os.path.join(d, "g0.in"))
    check("Gamma 0.2" not in o0 and "t_p = sqrt(2 pi / Gamma) t0" in o0, "message without --gamma names no fixed Gamma")
    for G, want in ((0.02, "36.9 t0 at Gamma 0.02"), (0.1, "16.5 t0 at Gamma 0.1"), (0.2, "11.7 t0 at Gamma 0.2")):
        _, o = tile2("redraw-all", os.path.join(d, "g1.in"), "--gamma", repr(G))
        check(want in o, "message at Gamma %g: %s" % (G, want))   # by hand: ln 8 = 2.0794; t_p = 17.725, 7.927, 5.605 t0
    check(open(os.path.join(d, "g0.in"), "rb").read() == open(os.path.join(d, "g1.in"), "rb").read(), "--gamma does not change the file")

print("test_tile_state: %s" % ("all PASS" if fails == 0 else "%d FAIL" % fails))
sys.exit(1 if fails else 0)
