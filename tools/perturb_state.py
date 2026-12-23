#!/usr/bin/env python3
"""perturb_state.py (v1, md-sim-87, 2026-12-20) -- add sinusoidal flow / temperature perturbations along z to an
md-sim state file (long-box transport runs, docs/BOX_ASPECT.txt "Perturbation runs").

    python3 tools/perturb_state.py <state> --box-length L --box-aspect K --mode flow:x:1:0.1 [--mode temp:3:0.1 ...]
                                   [--sign +1|-1|both] [--phase sin|cos] -o <out>

Modes (k = 2 pi m / L_z, L_z = K L; z of each particle is used as it is, sin(k z) has period L_z):
  flow:<x|y>:<m>:<eps>   shear flow  u_a(z) = eps v_T sin(k z) added to every particle (all species the same u),
                         v_T = sqrt(2 T_0 / m_0) of species 0 (theory's convention: the flow background of a mode is
                         v_T / sqrt(N) per component).
  temp:<m>:<eps>         temperature  T_s(z) = T_s (1 + eps sin(k z)): the peculiar velocity w = v - U_s of each
                         particle of species s is multiplied by sqrt(1 + eps sin(k z)).
  --phase cos uses cos(k z) instead (a check on the cos components).
  --sign -1 uses -eps; --sign both writes <out> with +eps and <out with _minus before the extension> with -eps from the
  same unperturbed state (a +-eps pair: the even orders cancel in the half difference).
Afterwards, for each species: the mean velocity is set back to the input's (the perturbation adds no momentum), and with
temp modes only, sum m w^2 is set back to the input's (no net heating; changes are O(1/sqrt N) of eps). A flow mode
adds its kinetic energy (1/2) sum m u^2 = N m eps^2 v_T^2 / 4 (it reappears as viscous heating).
T_s is taken from the state: sum m w^2 / (3 (N_s - 1)), or --temperature T for every species.
Printed: the measured amplitudes before and after, in theory's definitions
  u_m = (2/N) sum v_a sin(k z)  [v_T],   dT_m / T = (2/N) sum (m w^2 / (3 T) - 1) sin(k z)
(the before values are the thermal background, rms 1/sqrt(N) and sqrt(4/(3N)) per component).
Insert the perturbation at the start of the NVE part: Langevin run with a dump at its last step -> this tool ->
init_mode=file NVE run (box_aspect=K, same counts).
"""
import argparse
import math
import os
import sys


def read_state(path):
    with open(path) as f:
        lines = [l for l in f if l.strip() and not l.lstrip().startswith('#')]
    n = int(lines[0].split()[0])
    rows = []
    for l in lines[1:n + 1]:
        p = l.split()
        if len(p) not in (8, 9):
            sys.exit("perturb_state: malformed line: %s" % l.strip())
        rows.append([float(x) for x in p[:8]] + [int(p[8]) if len(p) == 9 else 0])
    if len(rows) != n:
        sys.exit("perturb_state: %s has %d particle lines, count line says %d" % (path, len(rows), n))
    return rows


def write_state(path, rows):
    with open(path, "w") as f:
        f.write("%d\n" % len(rows))
        for r in rows:
            f.write("%.17g %.17g %.17g  %.17g %.17g %.17g  %.17g %.17g  %d\n" % tuple(r))


def stats(rows):
    st = {}
    for r in rows:
        d = st.setdefault(r[8], {'n': 0, 'mt': 0.0, 'p': [0.0] * 3, 'm': r[6]})
        d['n'] += 1
        d['mt'] += r[6]
        for a in range(3):
            d['p'][a] += r[6] * r[3 + a]
    for s, d in st.items():
        d['U'] = [d['p'][a] / d['mt'] for a in range(3)]
        d['mw2'] = sum(r[6] * sum((r[3 + a] - d['U'][a]) ** 2 for a in range(3)) for r in rows if r[8] == s)
        d['T'] = d['mw2'] / (3.0 * max(d['n'] - 1, 1))
    return st


def parse_mode(txt):
    p = txt.split(':')
    try:
        if p[0] == 'flow' and len(p) == 4 and p[1] in ('x', 'y'):
            return ('flow', 'xy'.index(p[1]), int(p[2]), float(p[3]))
        if p[0] == 'temp' and len(p) == 3:
            return ('temp', None, int(p[1]), float(p[2]))
    except ValueError:
        pass
    sys.exit("perturb_state: bad --mode %s (flow:<x|y>:<m>:<eps> or temp:<m>:<eps>)" % txt)


def amplitudes(rows, st, modes, Lz, vT, fn):
    """measured (2/N) sums per mode, over all particles (flow in v_T, temperature relative to each species' T)"""
    out = []
    N = len(rows)
    for kind, ax, m, _ in modes:
        k = 2.0 * math.pi * m / Lz
        if kind == 'flow':
            a = 2.0 / N * sum(r[3 + ax] * fn(k * r[2]) for r in rows) / vT
        else:
            a = 2.0 / N * sum((r[6] * sum((r[3 + b] - st[r[8]]['U'][b]) ** 2 for b in range(3)) / (3.0 * st[r[8]]['T'])
                               - 1.0) * fn(k * r[2]) for r in rows)
        out.append(a)
    return out


def perturb(rows0, modes, sign, Lz, vT, fn, st0):
    rows = [list(r) for r in rows0]
    for kind, ax, m, eps in modes:
        if kind != 'temp':
            continue
        k = 2.0 * math.pi * m / Lz
        for r in rows:
            f = 1.0 + sign * eps * fn(k * r[2])
            if f <= 0.0:
                sys.exit("perturb_state: temp eps %g makes 1 + eps sin <= 0" % eps)
            U = st0[r[8]]['U']
            g = math.sqrt(f)
            for b in range(3):
                r[3 + b] = U[b] + (r[3 + b] - U[b]) * g
    any_temp = any(md[0] == 'temp' for md in modes)
    if any_temp:   # sum m w^2 back to the input's, species by species
        st = stats(rows)
        for r in rows:
            s = st[r[8]]
            g = math.sqrt(st0[r[8]]['mw2'] / s['mw2'])
            for b in range(3):
                r[3 + b] = s['U'][b] + (r[3 + b] - s['U'][b]) * g
    for kind, ax, m, eps in modes:
        if kind != 'flow':
            continue
        k = 2.0 * math.pi * m / Lz
        for r in rows:
            r[3 + ax] += sign * eps * vT * fn(k * r[2])
    st = stats(rows)   # species mean velocity back to the input's
    for r in rows:
        for b in range(3):
            r[3 + b] += st0[r[8]]['U'][b] - st[r[8]]['U'][b]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('state')
    ap.add_argument('--box-length', type=float, required=True, help='L = L_x = L_y (run_info.txt box_length)')
    ap.add_argument('--box-aspect', type=int, required=True, help='K (L_z = K L)')
    ap.add_argument('--mode', action='append', required=True)
    ap.add_argument('--sign', choices=('+1', '-1', 'both'), default='+1')
    ap.add_argument('--phase', choices=('sin', 'cos'), default='sin')
    ap.add_argument('--temperature', type=float, default=None)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    modes = [parse_mode(t) for t in a.mode]
    keys = [(md[0], md[1], md[2]) for md in modes]
    if len(set(keys)) != len(keys):
        sys.exit("perturb_state: the same mode given twice")
    rows = read_state(a.state)
    Lz = a.box_aspect * a.box_length
    st0 = stats(rows)
    if a.temperature is not None:
        for d in st0.values():
            d['T'] = a.temperature
    s0 = min(st0)
    vT = math.sqrt(2.0 * st0[s0]['T'] / st0[s0]['m'])
    fn = math.sin if a.phase == 'sin' else math.cos
    N = len(rows)
    print("perturb_state v1: %s, N = %d, L_z = %.10g, v_T = sqrt(2 T_%d / m_%d) = %.10g, phase %s"
          % (a.state, N, Lz, s0, s0, vT, a.phase))
    print("  thermal background rms per component: flow %.5f v_T, temperature %.5f" % (1 / math.sqrt(N), math.sqrt(4.0 / (3 * N))))
    before = amplitudes(rows, st0, modes, Lz, vT, fn)
    signs = [1.0, -1.0] if a.sign == 'both' else [float(a.sign)]
    root, ext = os.path.splitext(a.out)
    for sg in signs:
        out = a.out if sg > 0 or a.sign != 'both' else root + "_minus" + ext
        rp = perturb(rows, modes, sg, Lz, vT, fn, st0)
        after = amplitudes(rp, st0, modes, Lz, vT, fn)
        write_state(out, rp)
        print("  -> %s (sign %+d)" % (out, int(sg)))
        for md, b, c in zip(modes, before, after):
            name = ("flow %s" % 'xy'[md[1]]) if md[0] == 'flow' else "temp"
            print("     %-6s m %3d eps %+.4g: measured %s amplitude before %+.5f, after %+.5f, added %+.5f"
                  % (name, md[2], sg * md[3], a.phase, b, c, c - b))
        st = stats(rp)
        for s in sorted(st):
            print("     species %d: T %.10g -> %.10g, mean velocity (%.3g, %.3g, %.3g) unchanged to %.1e"
                  % (s, st0[s]['mw2'] / (3.0 * max(st0[s]['n'] - 1, 1)), st[s]['T'], *st[s]['U'],
                     max(abs(st[s]['U'][b] - st0[s]['U'][b]) for b in range(3))))


if __name__ == '__main__':
    main()
