#!/usr/bin/env python3
"""md-sim-87: checks of tools/perturb_state.py without md_sim and without numpy.

    python3 tests/test_perturb_state.py [tools/perturb_state.py]

A synthetic two-species state (N 4000, masses 1 and 4, T 1, K = 8 box) gets
  1. --mode flow:x:1:0.1 --mode flow:y:3:0.1 --sign both: positions unchanged; species mean velocities unchanged;
     the added sin amplitude of each mode (theory's u_m in v_T = sqrt(2 T_0/m_0)) is eps to 2 % and the -eps file
     adds exactly the opposite; the mean temperature rise of the pair is the added (1/2) m u^2 of both modes to 5 %;
  2. --mode temp:2:0.1: sum m w^2 and mean velocity of each species unchanged; added dT/T sin amplitude eps to 3 %;
     the flow sin amplitude of m = 2 unchanged to 1e-3 v_T.
Prints PASS/FAIL lines; exit status 1 on a failure.
"""
import math
import os
import random
import subprocess
import sys
import tempfile

TOOL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "perturb_state.py")
N, K, T = 4000, 8, 1.0
L = (N / K) ** (1.0 / 3.0)
Lz = K * L
fails = 0


def check(ok, msg):
    global fails
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails += 1


def read(path):
    with open(path) as f:
        lines = [l.split() for l in f if l.strip()]
    return [[float(x) for x in r[:8]] + [int(r[8])] for r in lines[1:1 + int(lines[0][0])]]


def stats(rows):
    st = {}
    for s in sorted(set(r[8] for r in rows)):
        idx = [r for r in rows if r[8] == s]
        mt = sum(r[6] for r in idx)
        U = [sum(r[6] * r[3 + a] for r in idx) / mt for a in range(3)]
        mw2 = sum(r[6] * sum((r[3 + a] - U[a]) ** 2 for a in range(3)) for r in idx)
        st[s] = (U, mw2, len(idx))
    return st


def flow_amp(rows, ax, m, vT):
    k = 2 * math.pi * m / Lz
    return 2.0 / len(rows) * sum(r[3 + ax] * math.sin(k * r[2]) for r in rows) / vT


def temp_amp(rows, st, m):
    k = 2 * math.pi * m / Lz
    a = 0.0
    for r in rows:
        U, mw2, n = st[r[8]]
        Ts = mw2 / (3.0 * (n - 1))
        a += (r[6] * sum((r[3 + b] - U[b]) ** 2 for b in range(3)) / (3.0 * Ts) - 1.0) * math.sin(k * r[2])
    return 2.0 / len(rows) * a


rng = random.Random(87)
with tempfile.TemporaryDirectory() as d:
    src = os.path.join(d, "s.in")
    rows0 = []
    for i in range(N):
        s = 0 if i < N // 2 else 1
        m = 1.0 if s == 0 else 4.0
        rows0.append([rng.uniform(0, L), rng.uniform(0, L), rng.uniform(0, Lz)] +
                     [rng.gauss(0.0, math.sqrt(T / m)) for _ in range(3)] + [m, 1.0, s])
    with open(src, "w") as f:
        f.write("%d\n" % N)
        for r in rows0:
            f.write("%.17g %.17g %.17g %.17g %.17g %.17g %g %g %d\n" % tuple(r))
    st0 = stats(rows0)
    vT = math.sqrt(2.0 * st0[0][1] / (3.0 * (st0[0][2] - 1)) / 1.0)

    # 1. shear flows, +-eps pair
    out = os.path.join(d, "f.in")
    subprocess.run([sys.executable, TOOL, src, "--box-length", repr(L), "--box-aspect", str(K),
                    "--mode", "flow:x:1:0.1", "--mode", "flow:y:3:0.1", "--sign", "both", "-o", out],
                   check=True, stdout=subprocess.DEVNULL)
    fp, fm = read(out), read(os.path.join(d, "f_minus.in"))
    dpos = max(abs(a[j] - b[j]) for a, b in zip(fp + fm, rows0 + rows0) for j in range(3))
    check(dpos == 0.0, "flow: positions unchanged")
    for name, rr in (("+eps", fp), ("-eps", fm)):
        st = stats(rr)
        du = max(abs(st[s][0][b] - st0[s][0][b]) for s in st for b in range(3))
        check(du < 1e-13, "flow %s: species mean velocities unchanged (%.1e)" % (name, du))
    for ax, m in ((0, 1), (1, 3)):
        b0 = flow_amp(rows0, ax, m, vT)
        ap, am = flow_amp(fp, ax, m, vT) - b0, flow_amp(fm, ax, m, vT) - b0
        check(abs(ap / 0.1 - 1) < 0.02, "flow %s m %d: added amplitude %.5f v_T (eps 0.1, 2 %%)" % ('xy'[ax], m, ap))
        check(abs(ap + am) < 1e-12, "flow %s m %d: -eps adds the opposite (sum %.1e)" % ('xy'[ax], m, ap + am))
    stp, stm = stats(fp), stats(fm)
    T0 = sum(st0[s][1] for s in st0) / (3.0 * N)
    Tp = 0.5 * (sum(stp[s][1] for s in stp) + sum(stm[s][1] for s in stm)) / (3.0 * N)   # the pair mean: no v.u term
    # added kinetic energy per particle (1/2) <m u^2> with u = eps v_T sin: (1/2) m_avg eps^2 v_T^2 / 2 per mode
    mavg = 2.5
    dT_exp = 2.0 * (2.0 / 3.0) * 0.5 * mavg * 0.01 * vT * vT / 2.0
    check(abs((Tp - T0) / dT_exp - 1) < 0.05, "flow: temperature rise (mean of the +-eps pair) %.5f, expected %.5f (two modes, 5 %%)" % (Tp - T0, dT_exp))

    # 2. temperature mode
    out = os.path.join(d, "t.in")
    subprocess.run([sys.executable, TOOL, src, "--box-length", repr(L), "--box-aspect", str(K),
                    "--mode", "temp:2:0.1", "-o", out], check=True, stdout=subprocess.DEVNULL)
    tp = read(out)
    st = stats(tp)
    dmw = max(abs(st[s][1] / st0[s][1] - 1) for s in st)
    du = max(abs(st[s][0][b] - st0[s][0][b]) for s in st for b in range(3))
    check(dmw < 1e-12 and du < 1e-13, "temp: sum m w^2 (%.1e) and mean velocity (%.1e) unchanged" % (dmw, du))
    at = temp_amp(tp, st, 2) - temp_amp(rows0, st0, 2)
    check(abs(at / 0.1 - 1) < 0.03, "temp m 2: added dT/T amplitude %.5f (eps 0.1, 3 %%)" % at)
    df = max(abs(flow_amp(tp, ax, 2, vT) - flow_amp(rows0, ax, 2, vT)) for ax in (0, 1))
    check(df < 1e-3, "temp: flow amplitudes of m 2 unchanged (%.1e v_T)" % df)

print("test_perturb_state: %s" % ("all PASS" if fails == 0 else "%d FAIL" % fails))
sys.exit(1 if fails else 0)
