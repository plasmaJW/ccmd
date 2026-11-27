#!/usr/bin/env python3
"""Compare a pair_precision=mixed run with its fp64 twin (same input otherwise).

usage: python3 tools/precision_check/compare_runs.py <fp64 timeseries.csv> <mixed timeseries.csv> [Ns=20480]

Reports
  1. energy health: max |health - 1| and drift per unit time, for both runs
  2. flow relaxation rate nu from ln(dU) on [0,20], [20,40], [0,40] (OU error model,
     as in the u05_T23 analysis), and the difference in units of the combined error
  3. trajectory separation |dU_mixed - dU_fp64| versus the thermal noise level
     sqrt(2T/Ns): the two runs start identical and drift apart chaotically; the
     statistical comparison (2) is what matters, (3) shows when they decorrelate
  4. heating: T(end) - T(0) of both runs
Pass criteria (suggested): rates agree within 2 sigma; energy-health drift of the
mixed run within a few times the fp64 one and far below the physical heating rate.
"""
import sys
import numpy as np
import pandas as pd


def fit(t, y, T, Ns):
    ly = np.log(y)
    tc = t - t.mean()
    nu = -np.sum(tc * ly) / np.sum(tc * tc)
    k = max(1, len(t) // 600)
    ts, ys, Ts = t[::k], y[::k], T[::k]
    tcs = ts - ts.mean()
    w = tcs / np.sum(tcs * tcs)
    sig = np.sqrt(2 * Ts / Ns) / ys
    S = np.outer(sig, sig) * np.exp(-np.abs(ts[:, None] - ts[None, :]) * max(nu, 1e-4))
    return nu, float(np.sqrt(w @ S @ w))


def load(f):
    d = pd.read_csv(f)
    du = (d.U0_x - d.U1_x).values
    T = 0.25 * (d.T_species0 + d.T_species1).values   # physical T (reported value is 2x in gamma mode)
    return d, du, T


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    Ns = int(sys.argv[3]) if len(sys.argv) > 3 else 20480
    (d1, u1, T1), (d2, u2, T2) = load(sys.argv[1]), load(sys.argv[2])
    n = min(len(d1), len(d2))
    t = d1.time.values[:n]
    if not np.allclose(t, d2.time.values[:n]):
        print("warning: output times differ; trajectory comparison (3) skipped")
    print(f"fp64 : {sys.argv[1]}  ({len(d1)} rows, t <= {d1.time.iloc[-1]:g})")
    print(f"mixed: {sys.argv[2]}  ({len(d2)} rows, t <= {d2.time.iloc[-1]:g})\n")

    print("1. energy health")
    for name, d in (("fp64", d1), ("mixed", d2)):
        h = d.energy_health.values
        ok = ~np.isnan(h)                       # md-sim-69: energy_interval leaves nan between energy rows
        h = h[ok]
        sl = np.polyfit(d.time.values[ok], h, 1)[0]
        print(f"   {name:6s} max|h-1| = {np.max(np.abs(h - 1)):.3e}   drift = {sl:+.3e} per unit time")

    print("\n2. relaxation rate nu (d dU/dt = -nu dU)")
    tmax = min(d1.time.iloc[-1], d2.time.iloc[-1])
    for lo, hi in ((0, 20), (20, 40), (0, 40)):
        if lo >= tmax:
            continue
        hi = min(hi, tmax + 1e-9)
        r = []
        for d, u, T in ((d1, u1, T1), (d2, u2, T2)):
            tt = d.time.values
            m = (tt >= lo) & (tt <= hi) & (u > 0)
            r.append(fit(tt[m], u[m], T[m], Ns))
        diff = (r[1][0] - r[0][0]) / np.hypot(r[0][1], r[1][1])
        print(f"   [{lo:>2},{hi:>5.1f}]  fp64 {r[0][0]:.5f} +- {r[0][1]:.5f}   mixed {r[1][0]:.5f} +- {r[1][1]:.5f}"
              f"   diff = {diff:+.2f} sigma")
    print("   (the two runs share the initial state, so their noise is partly correlated early on;"
          " the sigma above treats them as independent and is conservative)")

    if np.allclose(t, d2.time.values[:n]):
        print("\n3. trajectory separation |dU_mixed - dU_fp64| / sqrt(2T/Ns)")
        sep = np.abs(u2[:n] - u1[:n]) / np.sqrt(2 * T1[:n] / Ns)
        for tq in (0.1, 0.5, 1, 2, 5, 10, 20, 40):
            i = np.searchsorted(t, tq)
            if i < n:
                print(f"   t = {t[i]:6.2f}: {sep[i]:.3e}")
        print("   (grows exponentially until ~1 = fully decorrelated; expected for any rounding change)")

    print("\n4. heating T(end) - T(0)")
    for name, T in (("fp64", T1), ("mixed", T2)):
        print(f"   {name:6s} {T[n - 1] - T[0]:+.5f}  (T0 = {T[0]:.5f})")


if __name__ == "__main__":
    main()
