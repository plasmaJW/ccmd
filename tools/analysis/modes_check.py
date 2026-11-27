#!/usr/bin/env python3
"""modes_check.py (md-sim-77) -- long-wavelength charge-density and current modes of md-sim state files.

Why (docs/PLASMA_OSCILLATION.txt): init_mode=random puts S(k) = 1 into the longest wavelengths, where an
equilibrium plasma has S(k) ~ (k lambda_D)^2 << 1. That energy becomes a plasma oscillation at k = 2 pi/L,
which hardly decays when every particle has the same Z/m (OCP), and a rescale / NHC thermostat keeps it.
It shows as a kinetic anisotropy of ~1e-3 T at N 1e5 (docs/PLASMA_OSCILLATION.txt).
This tool measures it from dumps (numpy only; based on the Hangang aniso_check_v1.py jk, 11/22).

usage:
  python3 tools/analysis/modes_check.py <state file | run folder> [...] [--L <box>] [--from-step S] [--max M]
                                        [--json out.json] [--quiet]
  a run folder (the one holding dump/ and <name>Data/) uses dump/state_step*.in, every dump with
  step >= --from-step (default: thermostat_steps + 1 from <name>Data/setup.in, i.e. the NVE part),
  at most --max of them (default 12, evenly spaced; 0 = all). A state file is used as it is
  (dump/posopt_release.in, an init_file, ...).
  The box side is read from <name>Data/run_info.txt (box_length) when there is one; otherwise --L;
  otherwise N^(1/3) (gamma mode, r0 units).

For each k in the set below (n = integer vector, k = 2 pi n / L):
  axes  n = (1,0,0), (0,1,0), (0,0,1)            |k| = 2 pi/L
  diag  n = (1,1,0), (1,-1,0), (1,0,1), (1,0,-1), (0,1,1), (0,1,-1)   |k| = sqrt 2 * 2 pi/L
  axes2 n = (2,0,0), (0,2,0), (0,0,2)
it prints
  S    = |sum_i q_i exp(i k.x_i)|^2 / sum_i q_i^2              (charge structure factor; 1 = uncorrelated,
                                                                 equilibrium OCP ~ (k lambda_D)^2)
  RL   = |sum_i q_i (w_i . khat) exp(i k.x_i)|^2 / sum_i q_i^2 (w_i . khat)^2   (longitudinal charge current)
  RT   = the same for the two transverse directions, averaged
where w = v - (mean velocity of the particle's species). In thermal equilibrium RL and RT are
exponentially distributed with mean 1 per state. An excited plasma oscillation gives RL >> 1 (and S > its
equilibrium value), RT ~ 1. A shear flow would give RT >> 1.
With one charge per particle (OCP) RL, RT along the axes are Hangang's R_aa(k_a) and R_ab(k_b).
Summary per input: mean over the states; 'EXCITED' when the mean RL over the three axes is above
1 + 4/sqrt(3 n_states) (4 standard deviations of a thermal mean; at least 2).
Exit status: 0 always (it is a diagnostic).
"""
import glob, json, os, re, sys
import numpy as np

KSET = [("axes", (1, 0, 0)), ("axes", (0, 1, 0)), ("axes", (0, 0, 1)),
        ("diag", (1, 1, 0)), ("diag", (1, -1, 0)), ("diag", (1, 0, 1)), ("diag", (1, 0, -1)),
        ("diag", (0, 1, 1)), ("diag", (0, 1, -1)),
        ("axes2", (2, 0, 0)), ("axes2", (0, 2, 0)), ("axes2", (0, 0, 2))]


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def load_state(path):
    with open(path) as f:
        n = int(f.readline().split()[0])
    a = np.loadtxt(path, skiprows=1, ndmin=2)
    if a.shape[0] != n or a.shape[1] < 9:
        raise ValueError("%s: expected %d rows of 9 columns (x y z vx vy vz mass charge species)" % (path, n))
    return a[:, 0:3], a[:, 3:6], a[:, 7], a[:, 8].astype(int)


def modes(P, V, q, sp, L):
    W = V.copy()
    for s in np.unique(sp):
        W[sp == s] -= V[sp == s].mean(0)
    q2 = np.sum(q * q)
    out = []
    for fam, n in KSET:
        k = 2.0 * np.pi * np.array(n, float) / L
        kh = k / np.linalg.norm(k)
        e = np.exp(1j * (P @ k))
        S = abs(np.sum(q * e)) ** 2 / q2
        wl = W @ kh
        RL = abs(np.sum(q * wl * e)) ** 2 / np.sum(q * q * wl * wl)
        # two transverse unit vectors
        t1 = np.cross(kh, [0, 0, 1] if abs(kh[2]) < 0.9 else [1, 0, 0]); t1 /= np.linalg.norm(t1)
        t2 = np.cross(kh, t1)
        rt = []
        for t in (t1, t2):
            wt = W @ t
            rt.append(abs(np.sum(q * wt * e)) ** 2 / np.sum(q * q * wt * wt))
        out.append(dict(family=fam, n=list(n), S=float(S), RL=float(RL), RT=float(np.mean(rt))))
    return out


def run_folder_states(r):
    data = glob.glob(os.path.join(r, "*Data"))
    L = None
    ts = 0
    if data:
        D = data[0]
        if os.path.exists(os.path.join(D, "run_info.txt")):
            m = re.search(r"^box_length\s+(\S+)", open(os.path.join(D, "run_info.txt")).read(), re.M)
            if m:
                L = float(m.group(1))
        if os.path.exists(os.path.join(D, "setup.in")):
            m = re.search(r"^thermostat_steps=(\d+)", open(os.path.join(D, "setup.in")).read(), re.M)
            if m:
                ts = int(m.group(1))
    s0 = int(arg("--from-step", ts + 1))
    ds = glob.glob(os.path.join(r, "dump", "state_step*.in"))
    ds = sorted(ds, key=lambda f: int(re.search(r"step(\d+)", f).group(1)))
    ds = [d for d in ds if int(re.search(r"step(\d+)", d).group(1)) >= s0]
    nmax = int(arg("--max", 12))
    if nmax > 0 and len(ds) > nmax:
        ds = [ds[i] for i in np.linspace(0, len(ds) - 1, nmax).astype(int)]
    return ds, L


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    skip = set()
    for o in ("--L", "--from-step", "--max", "--json"):
        if o in sys.argv:
            skip.add(sys.argv.index(o) + 1)
    inputs = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and i not in skip]
    quiet = "--quiet" in sys.argv
    res = {}
    for inp in inputs:
        if os.path.isdir(inp):
            states, L = run_folder_states(inp)
        else:
            states, L = [inp], None
        if not states:
            print("%s: no state files" % inp)
            continue
        rows = []
        for f in states:
            P, V, q, sp = load_state(f)
            Lb = float(arg("--L", 0)) or L or len(P) ** (1.0 / 3.0)
            m = modes(P, V, q, sp, Lb)
            rows.append(dict(state=os.path.basename(f), modes=m))
            if not quiet:
                ax = [x for x in m if x["family"] == "axes"]
                print("  %-34s S(axes) %s  RL(axes) %s  RT(axes) %s" % (
                    os.path.basename(f), " ".join("%7.2f" % x["S"] for x in ax),
                    " ".join("%7.2f" % x["RL"] for x in ax), " ".join("%5.2f" % x["RT"] for x in ax)))
        mean = {}
        for i, (fam, n) in enumerate(KSET):
            mean["%s%s" % (fam, n)] = {k: float(np.mean([r["modes"][i][k] for r in rows])) for k in ("S", "RL", "RT")}
        rl_axes = np.mean([mean["axes%s" % (n,)]["RL"] for fam, n in KSET if fam == "axes"])
        rt_all = np.mean([v["RT"] for v in mean.values()])
        # thermal: RL per mode and state is exponential with mean 1, so the mean of the 3 n values has
        # standard deviation 1/sqrt(3 n); "EXCITED" above 4 of those (at least 2)
        thr = max(2.0, 1.0 + 4.0 / np.sqrt(3.0 * len(rows)))
        verdict = ("EXCITED (long-wavelength plasma oscillation)" if rl_axes > thr else "thermal") + " [threshold %.2f]" % thr
        print("%s: %d states, L %.6g; mean over states:" % (inp, len(rows), Lb))
        for fam in ("axes", "diag", "axes2"):
            ks = [("%s%s" % (f, n), n) for f, n in KSET if f == fam]
            print("   %-5s " % fam + "  ".join("n=%s S %.2f RL %.2f RT %.2f" % ("".join("%d" % c for c in n).replace("-1", "m"),
                                                    mean[key]["S"], mean[key]["RL"], mean[key]["RT"]) for key, n in ks))
        print("   -> mean RL over the axes %.2f, mean RT %.2f: %s" % (rl_axes, rt_all, verdict))
        res[inp] = dict(n_states=len(rows), L=Lb, mean=mean, mean_RL_axes=float(rl_axes), mean_RT=float(rt_all),
                        verdict=verdict, states=rows)
    out = arg("--json", None)
    if out:
        json.dump(res, open(out, "w"), indent=1)
        print("-> %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
