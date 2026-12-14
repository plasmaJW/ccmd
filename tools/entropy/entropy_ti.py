#!/usr/bin/env python3
"""Excess entropy of an equilibrium Coulomb system by thermodynamic integration over the coupling (md-sim-80).

    s_ex(G) = u_ex(G) - f_ex(G),    f_ex(G) = f_ex(G_1) + int_{G_1}^{G} u_ex(G') dG'/G'

per particle, in units of k_B (u_ex in units of T). G is the code's coupling Gamma = e^2/(r0 T) (r0 = n^(-1/3),
charge Z = 1; docs/UNITS.txt); s_ex depends only on G at fixed composition, so any constant factor in the
definition of G drops out of dG/G. Below the smallest G_1 the Debye-Hueckel limit is used:

    u_DH/T = -(4 pi G sum_s x_s Z_s^2)^(3/2) / (8 pi),   f_DH = (2/3) u_DH,   s_DH = (1/3) u_DH,

which needs G_1 small enough that the measured u_ex(G_1) is close to u_DH (the script warns when they differ by
more than 10 %). The integral over ln G uses a cubic Hermite interpolant; the script also prints the integral with every
other point dropped, as an estimate of the quadrature error.

Input, one of
  --table FILE        CSV with columns Gamma,u_over_T[,u_err]   (u_over_T = excess potential energy per particle / T)
  --runs DIR ...      CCMD run folders (<run>/<run>Data or the Data folder itself) with species_energy.csv;
                      u_over_T = <u_total>/<T>, T = (2/3) sum_s x_s <k_s>, Gamma = coupling_gamma / <T>
                      (reported units, docs/UNITS.txt), averaged over --tmin <= time <= --tmax; the error is the
                      standard error of 8 blocks. Composition and charges are read from setup.in.
  --x 0.5,0.5 --Z 1,2   composition and charges for the Debye-Hueckel part with --table (default: one species, Z 1)

Output: a table Gamma, u_over_T, f_over_T, s_ex, s_ex_err (and --out FILE as CSV).
Test: python3 entropy_ti.py --selftest
"""
import argparse, csv, glob, math, os, sys


def dh_u(G, x, Z):
    a = 4.0 * math.pi * G * sum(xi * zi * zi for xi, zi in zip(x, Z))
    return -a ** 1.5 / (8.0 * math.pi)


def _slopes(X, Y):
    """du/dlnG at the points: three-point formula for uneven spacing, one-sided at the ends."""
    n = len(X)
    d = [0.0] * n
    if n == 1:
        return d
    if n == 2:
        d[0] = d[1] = (Y[1] - Y[0]) / (X[1] - X[0])
        return d
    for i in range(1, n - 1):
        h0, h1 = X[i] - X[i - 1], X[i + 1] - X[i]
        d[i] = (-h1 / (h0 * (h0 + h1))) * Y[i - 1] + ((h1 - h0) / (h0 * h1)) * Y[i] + (h0 / (h1 * (h0 + h1))) * Y[i + 1]
    h0, h1 = X[1] - X[0], X[2] - X[1]
    d[0] = (-(2 * h0 + h1) / (h0 * (h0 + h1))) * Y[0] + ((h0 + h1) / (h0 * h1)) * Y[1] - (h0 / (h1 * (h0 + h1))) * Y[2]
    h0, h1 = X[-2] - X[-3], X[-1] - X[-2]
    d[-1] = (h1 / (h0 * (h0 + h1))) * Y[-3] - ((h0 + h1) / (h0 * h1)) * Y[-2] + ((2 * h1 + h0) / (h1 * (h0 + h1))) * Y[-1]
    return d


def integrate(G, u, uerr, x, Z):
    """Returns f, s, s_err lists (per particle, units of T / k_B) at the points G (sorted ascending).
    The integral over ln G uses the cubic Hermite interpolant with three-point slopes (trapezoid plus the
    end-slope correction h^2 (d_{j-1} - d_j)/12); the error estimate uses the trapezoid weights."""
    n = len(G)
    X = [math.log(g) for g in G]
    d = _slopes(X, u)
    f = [0.0] * n
    wt = [[0.0] * n for _ in range(n)]       # trapezoid weights, for the error propagation only
    f0 = (2.0 / 3.0) * dh_u(G[0], x, Z)
    acc = f0
    f[0] = f0
    for j in range(1, n):
        h = X[j] - X[j - 1]
        acc += 0.5 * h * (u[j] + u[j - 1]) + h * h * (d[j - 1] - d[j]) / 12.0
        f[j] = acc
    for i in range(n):
        for j in range(1, i + 1):
            h = X[j] - X[j - 1]
            wt[i][j] += 0.5 * h
            wt[i][j - 1] += 0.5 * h
    s = [u[i] - f[i] for i in range(n)]
    serr = []
    for i in range(n):
        v = 0.0
        for j in range(n):
            w = (1.0 if j == i else 0.0) - wt[i][j]
            v += (w * uerr[j]) ** 2
        serr.append(math.sqrt(v))
    return f, s, serr


def read_setup(d):
    p = {}
    for line in open(os.path.join(d, 'setup.in')):
        line = line.split('#')[0].strip()
        if '=' in line:
            k, v = line.split('=', 1)
            p[k.strip()] = v.strip()
    ns = int(p.get('num_species', '1'))
    cnt = [float(p.get('species%d_count' % s, '0')) for s in range(ns)]
    if ns == 1 and cnt[0] == 0:
        cnt = [1.0]
    Z = [float(p.get('species%d_charge' % s, '1')) for s in range(ns)]
    tot = sum(cnt)
    return float(p['coupling_gamma']), [c / tot for c in cnt], Z


def read_run(d, tmin, tmax):
    if not os.path.exists(os.path.join(d, 'species_energy.csv')):
        sub = glob.glob(os.path.join(d, '*Data'))
        if not sub:
            sys.exit('no species_energy.csv in ' + d)
        d = sub[0]
    cg, x, Z = read_setup(d)
    rows = list(csv.DictReader(open(os.path.join(d, 'species_energy.csv'))))
    ks = sorted(k for k in rows[0] if k.startswith('k_'))
    ut, T = [], []
    for r in rows:
        t = float(r['time'])
        if t < tmin or (tmax is not None and t > tmax):
            continue
        ut.append(float(r['u_total']))
        T.append(2.0 / 3.0 * sum(xs * float(r[k]) for xs, k in zip(x, ks)))
    if len(ut) < 16:
        sys.exit('%s: only %d rows in the time window' % (d, len(ut)))
    nb = 8
    m = len(ut) // nb
    blocks = [sum(ut[b * m:(b + 1) * m]) / sum(T[b * m:(b + 1) * m]) for b in range(nb)]
    mean_u, mean_T = sum(ut) / len(ut), sum(T) / len(T)
    ub = sum(blocks) / nb
    err = math.sqrt(sum((b - ub) ** 2 for b in blocks) / (nb - 1) / nb)
    return cg / mean_T, mean_u / mean_T, err, x, Z


def selftest():
    x, Z = [1.0], [1.0]
    C = (4.0 * math.pi) ** 1.5 / (8.0 * math.pi)
    a = 0.7
    G = [0.001 * 1.25 ** i for i in range(40)]
    u = [-C * g ** 1.5 + a * g * g for g in G]
    f, s, _ = integrate(G, u, [0.0] * len(G), x, Z)
    exact = [-C * g ** 1.5 / 3.0 + a * g * g / 2.0 for g in G]
    err = max(abs(si - ei) for si, ei in zip(s, exact)) / max(abs(ei) for ei in exact)
    print('selftest: u = -C G^1.5 + a G^2 on %d points (ratio 1.25), G %.3g-%.3g: max |s_ex error| / max |s_ex| = %.2e'
          % (len(G), G[0], G[-1], err))
    ok = err < 2e-3
    u2 = [-C * g ** 1.5 for g in G[:10]]
    _, s2, _ = integrate(G[:10], u2, [0.0] * 10, x, Z)
    err2 = max(abs(si - ui / 3.0) for si, ui in zip(s2, u2))
    print('selftest: Debye-Hueckel data: max |s_ex - u/3| = %.2e' % err2)
    ok = ok and err2 < 1e-3 * abs(u2[-1])
    print('PASS: entropy_ti selftest' if ok else 'FAIL: entropy_ti selftest')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table')
    ap.add_argument('--runs', nargs='*')
    ap.add_argument('--tmin', type=float, default=0.0)
    ap.add_argument('--tmax', type=float, default=None)
    ap.add_argument('--x', default='1')
    ap.add_argument('--Z', default='1')
    ap.add_argument('--out')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    pts = []
    x = [float(v) for v in a.x.split(',')]
    Z = [float(v) for v in a.Z.split(',')]
    if a.table:
        for r in csv.DictReader(open(a.table)):
            pts.append((float(r['Gamma']), float(r['u_over_T']), float(r.get('u_err') or 0.0)))
    elif a.runs:
        comp = None
        for d in a.runs:
            G, u, e, xr, Zr = read_run(d, a.tmin, a.tmax)
            if comp and (comp[0] != xr or comp[1] != Zr):
                sys.exit('runs differ in composition or charges')
            comp = (xr, Zr)
            pts.append((G, u, e))
        x, Z = comp
    else:
        ap.error('give --table or --runs (or --selftest)')
    x = [xi / sum(x) for xi in x]
    pts.sort()
    G = [p[0] for p in pts]; u = [p[1] for p in pts]; ue = [p[2] for p in pts]
    if len(set(G)) != len(G):
        sys.exit('two points with the same Gamma')
    dh = dh_u(G[0], x, Z)
    if abs(u[0] - dh) > 0.1 * abs(dh):
        print('WARNING: at the smallest Gamma %.4g the measured u/T %.5f differs from Debye-Hueckel %.5f by more than 10 %%;'
              ' the part below it is not reliable. Add points at smaller Gamma.' % (G[0], u[0], dh))
    f, s, se = integrate(G, u, ue, x, Z)
    if len(G) >= 5:
        idx = [0] + list(range(2, len(G), 2)) if (len(G) - 1) % 2 == 0 else list(range(0, len(G), 2))
        _, sc, _ = integrate([G[i] for i in idx], [u[i] for i in idx], [0.0] * len(idx), x, Z)
        dq = max(abs(sc[k] - s[i]) for k, i in enumerate(idx))
        print('quadrature check: dropping every other point changes s_ex by up to %.2e' % dq)
    print('%10s %12s %12s %12s %10s' % ('Gamma', 'u_over_T', 'f_over_T', 's_ex', 's_ex_err'))
    for row in zip(G, u, f, s, se):
        print('%10.5g %12.6f %12.6f %12.6f %10.2e' % row)
    if a.out:
        with open(a.out, 'w') as fo:
            fo.write('Gamma,u_over_T,u_err,f_over_T,s_ex,s_ex_err\n')
            for g, uu, e, ff, ss, sse in zip(G, u, ue, f, s, se):
                fo.write('%.10g,%.10g,%.3g,%.10g,%.10g,%.3g\n' % (g, uu, e, ff, ss, sse))
    return 0


if __name__ == '__main__':
    sys.exit(main())
