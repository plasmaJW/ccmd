#!/usr/bin/env python3
"""Ensemble analysis of flow-relaxation seeds: Coulomb log per seed, ensemble mean,
and the temperature dependence d lnLambda / d ln T between ensembles.

usage: python3 tools/seeds/analyze_seeds.py LABEL=GLOB [LABEL=GLOB ...] [--tmax T]
  e.g. python3 tools/seeds/analyze_seeds.py "T1=output/seed_T1_s*/*Data/timeseries.csv" \
                                            "T2=output/seed_T2_s*/*Data/timeseries.csv"

Per seed: nu from ln(dU) over the whole run (or t <= tmax), OU error model; window-mean
T and x = dU/sqrt(4T); effective lnLambda = nu T^1.5 / (0.005908 G(x)) with the
velocity-dependent drag G = g + h/Lbar (solved self-consistently), plus the soft-core
deficit of r_min = 0.01 (exact cross section, drag-weighted). Units: Gamma = 0.1
(e^2 = 0.05), n_b = 1/2, equal masses -- the md-sim flow-relaxation setup.
Ensemble: mean and the EMPIRICAL standard error std/sqrt(M), next to the OU-model
error / sqrt(M) (they should agree if the error model is right).
Between consecutive labels: dlnL, the exponent q in b_max ~ T^q
(dlnL = (1+q) ln(T2/T1)), and the distance to q = 0 (spacing), 1/2 (Debye), -1 (const).
With M11.csv next to timeseries.csv, a second column lnL_M11 applies the heat-flux
(thermal force) correction of theory_notes/drag_lnL_corrections_v2 sec. 4: the rate is
refitted in integral form with dU_eff = dU + 0.6 v_t M11x, M11x = (M11x(s0) - M11x(s1))/2,
and lnL is scaled by nu_eff/nu. Model-dependent (13-moment Landau coefficient 0.6).
Checks printed per ensemble: Spearman trend of lnL with seed order (seeds from one
equilibrium chain can share slow fluctuations -- see docs/SEEDS.txt) and the late/early
half-window rate ratio.
"""
import os
import glob
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import erf

NS, C = 20480, 0.005908
HX = [0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22, 0.24, 0.26, 0.28, 0.3, 0.32, 0.34, 0.36, 0.38, 0.4, 0.42, 0.44, 0.46, 0.48, 0.5, 0.52, 0.54, 0.56, 0.58, 0.6, 0.62, 0.64, 0.66, 0.68, 0.7, 0.72, 0.74, 0.76, 0.78, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 1, 1.02, 1.04, 1.06, 1.08, 1.1, 1.12, 1.14, 1.16, 1.18, 1.2]
HH = [0.000159963, 0.000639415, 0.00143704, 0.00255066, 0.00397722, 0.00571283, 0.00775276, 0.0100915, 0.0127226, 0.015639, 0.018833, 0.0222958, 0.0260183, 0.0299906, 0.0342022, 0.038642, 0.0432985, 0.0481595, 0.0532126, 0.0584449, 0.0638432, 0.0693939, 0.0750832, 0.0808971, 0.0868215, 0.0928422, 0.0989448, 0.105115, 0.111339, 0.117601, 0.123889, 0.130188, 0.136484, 0.142765, 0.149016, 0.155226, 0.161381, 0.167469, 0.173479, 0.1794, 0.18522, 0.19093, 0.19652, 0.201981, 0.207303, 0.212479, 0.217501, 0.222363, 0.227057, 0.231579, 0.235922, 0.240082, 0.244055, 0.247838, 0.251427, 0.254821, 0.258016, 0.261013, 0.26381, 0.266406]
SOFT_U = [3.5, 3.62301, 3.75034, 3.88214, 4.01858, 4.15981, 4.30601, 4.45735, 4.614, 4.77616, 4.94402, 5.11777, 5.29764, 5.48382, 5.67655, 5.87605, 6.08257, 6.29634, 6.51762, 6.74669, 6.9838, 7.22924, 7.48331, 7.74632, 8.01856, 8.30037, 8.59209, 8.89406, 9.20664, 9.53021, 9.86514, 10.2119, 10.5708, 10.9423, 11.3268, 11.7249, 12.137, 12.5635, 13.0051, 13.4621, 13.9353, 14.425, 14.932, 15.4568, 16]
SOFT_D = [0, 0, 0, 0, 0, 0, 0, 0, 0.000144479, 0.00191312, 0.00821227, 0.0226741, 0.0492801, 0.0919046, 0.153647, 0.235797, 0.336266, 0.447424, 0.556661, 0.661248, 0.761875, 0.859556, 0.954473, 1.04697, 1.1357, 1.2259, 1.3128, 1.39824, 1.48212, 1.56444, 1.64692, 1.72772, 1.8036, 1.88638, 1.96393, 2.04257, 2.11956, 2.19399, 2.26936, 2.34002, 2.42212, 2.49625, 2.5676, 2.64451, 2.71792]


def g(x):
    return 3 * np.sqrt(np.pi) * (erf(x) - 2 * x * np.exp(-x * x) / np.sqrt(np.pi)) / (4 * x ** 3)


def G(x, L):
    return g(x) + np.interp(x, HX, HH) / L


def soft_deficit(T):
    u = np.array(SOFT_U)
    return float(np.trapezoid(u * np.exp(-u ** 2 / (4 * T)) * np.array(SOFT_D), u) / (2 * T))


def fit(t, y, T):
    ly = np.log(y)
    tc = t - t.mean()
    nu = -np.sum(tc * ly) / np.sum(tc * tc)
    k = max(1, len(t) // 600)
    ts, ys, Ts = t[::k], y[::k], T[::k]
    tcs = ts - ts.mean()
    w = tcs / np.sum(tcs * tcs)
    sig = np.sqrt(2 * Ts / NS) / ys
    S = np.outer(sig, sig) * np.exp(-np.abs(ts[:, None] - ts[None, :]) * max(nu, 1e-4))
    return nu, float(np.sqrt(w @ S @ w))


def seed(f, tmax):
    d = pd.read_csv(f)
    t = d.time.values - d.time.values[0]
    du = (d.U0_x - d.U1_x).values
    T = 0.25 * (d.T_species0 + d.T_species1).values
    m = (du > 0) & (t <= tmax)
    nu, se = fit(t[m], du[m], T[m])
    Tm = T[m].mean()
    x = du[m].mean() / np.sqrt(4 * Tm)
    L = nu * Tm ** 1.5 / g(x) / C
    for _ in range(30):
        L = nu * Tm ** 1.5 / G(x, L) / C
    sd = soft_deficit(Tm)
    out = dict(nu=nu, se=se, T=Tm, x=x, L=L + sd, Lse=se * Tm ** 1.5 / G(x, L) / C, soft=sd,
               health=float(np.nanmax(np.abs(d.energy_health.values - 1))), tend=float(t[m][-1]))
    tt, uu, TT = t[m], du[m], T[m]
    Gx = G(uu / np.sqrt(4 * TT), L)

    def ifit(lo, hi, M):
        k = (tt >= lo) & (tt <= hi)
        src = Gx[k] * (uu[k] + (0.6 * np.sqrt(2 * TT[k]) * M[k] if M is not None else 0))
        I = np.concatenate([[0], np.cumsum(0.5 * (src[1:] + src[:-1]) * np.diff(tt[k]))])
        return np.linalg.lstsq(np.vstack([np.ones_like(I), -I]).T, uu[k], rcond=None)[0][1]
    th = tt[-1]
    out["late_early"] = ifit(th / 2, th, None) / ifit(0, th / 2, None)
    mf = os.path.join(os.path.dirname(f), "M11.csv")
    if os.path.exists(mf):
        m11 = pd.read_csv(mf)
        M = np.interp(tt, m11.time.values - d.time.values[0], 0.5 * (m11.s0_x - m11.s1_x).values)
        out["fM11"] = ifit(0, th, M) / ifit(0, th, None)
        out["L_M11"] = out["L"] * out["fM11"]
    return out


def main():
    args = [a for a in sys.argv[1:] if "=" in a and not a.startswith("--")]
    tmax = 1e30
    if "--tmax" in sys.argv:
        tmax = float(sys.argv[sys.argv.index("--tmax") + 1])
    if not args:
        print(__doc__)
        sys.exit(2)
    ens = []
    for a in args:
        lab, pat = a.split("=", 1)
        files = sorted(glob.glob(pat))
        if not files:
            print(f"{lab}: no files match {pat}")
            continue
        rows = [seed(f, tmax) for f in files]
        print(f"\n{lab}: {len(rows)} seeds")
        hasm = all("L_M11" in r for r in rows)
        print(f"   {'file':52s} {'t_end':>6s} {'nu':>8s} {'T':>6s} {'x':>6s} {'lnL':>6s} {'+-':>6s} {'late/early':>10s}"
              + (f" {'lnL_M11':>8s}" if hasm else "") + f" {'max|h-1|':>9s}")
        for f, r in zip(files, rows):
            print(f"   {f[-52:]:52s} {r['tend']:6.1f} {r['nu']:.5f} {r['T']:6.3f} {r['x']:6.3f} {r['L']:6.3f} {r['Lse']:6.3f} "
                  f"{r['late_early']:10.3f}" + (f" {r['L_M11']:8.3f}" if hasm else "") + f" {r['health']:9.1e}")
        M = len(rows)
        mod = np.sqrt(np.mean([r["Lse"] ** 2 for r in rows]) / M)
        Tm = np.mean([r["T"] for r in rows])
        le = np.array([r["late_early"] for r in rows])
        print(f"   late/early rate ratio {le.mean():.3f} +- {le.std(ddof=1) / np.sqrt(M) if M > 1 else float('nan'):.3f}")
        for key, name in (("L", "lnL"), ("L_M11", "lnL_M11")):
            if key == "L_M11" and not hasm:
                continue
            L = np.array([r[key] for r in rows])
            emp = L.std(ddof=1) / np.sqrt(M) if M > 1 else float("nan")
            print(f"   mean {name:8s} = {L.mean():.3f}   empirical err {emp:.3f}   OU-model err {mod:.3f}   "
                  f"(T = {Tm:.4f}, soft-core deficit {rows[0]['soft']:.4f} included)")
            if M > 3:
                rho = stats.spearmanr(np.arange(M), L)
                flag = "   <-- check seed independence (docs/SEEDS.txt)" if rho.pvalue < 0.05 else ""
                print(f"      trend with seed order: Spearman {rho.correlation:+.2f} (p = {rho.pvalue:.3f}){flag}")
            ens.append((lab + ("" if key == "L" else "[M11]"), Tm, L.mean(), emp if M > 2 else mod, mod))
    pairs = []
    for suffix in ("", "[M11]"):
        sub = [e for e in ens if e[0].endswith(suffix) and (suffix or not e[0].endswith("[M11]"))]
        pairs += list(zip(sub, sub[1:]))
    for (l1, T1, L1, e1, _), (l2, T2, L2, e2, _) in pairs:
        lr = np.log(T2 / T1)
        dL, e = L2 - L1, np.hypot(e1, e2)
        q, qe = dL / lr - 1, e / lr
        print(f"\n{l1} -> {l2}: dlnL = {dL:.3f} +- {e:.3f}  (ln T2/T1 = {lr:.4f})")
        print(f"   q = {q:+.3f} +- {qe:.3f};  vs spacing (q=0) {q / qe:+.1f} sigma, Debye (q=1/2) {(q - 0.5) / qe:+.1f} sigma, "
              f"const lnL (q=-1) {(q + 1) / qe:+.1f} sigma")


if __name__ == "__main__":
    main()
