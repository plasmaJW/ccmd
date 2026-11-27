#!/usr/bin/env python3
"""Is the particle density uniform with respect to the FMM tree? (md-sim-63, docs/FMM.txt)

The periodic GPU FMM puts a fixed grid of leaves on the box, origin (0,0,0), leaf side h = L / 2^level.
Two ways it could make an equilibrium (OCP or mixture) non-uniform:
  (1) leaf scale: the force error jumps when a particle crosses a leaf face (the near/far split changes),
      so the error has a component periodic in the leaf grid -> density modulated with period h;
  (2) box scale: a wrong neutralizing-background term (charge, dipole, quadrupole of the background,
      Ewald convention) acts like an external potential ~ (x - L/2)^2 -> density bent across the box.
Expected size if the FMM error (relative ~3e-7) acted as an external potential: dn/n ~ 3e-7 Gamma, far
below what any sampling can see; this script measures what is there.

For every run (a directory holding state_step*.in somewhere below it, plus run_info.txt or setup.in):
  box profile   per axis, B bins over [0, L): fitted amplitudes of cos(2 pi x/L), sin(2 pi x/L) and of the
                parabola P = 12 ((x - L/2)^2 / L^2 - 1/12) (mean 0; -1 at the centre plane, +2 at the faces),
                relative to the mean density: dn/n = a P
  leaf profile  for each leaf level 2..6: positions folded into one leaf, f = frac(x / h), 16 bins; fitted
                amplitudes of cos(2 pi f) and cos(4 pi f) (a pile-up at or a depletion near the leaf faces
                shows in both), and the density in the outer 1/16 of the leaf next to each face
Per run the three axes and all frames are pooled. The error bars do NOT trust Poisson statistics (frames
of one run are correlated): every amplitude is computed per run, and the mean over the runs of a group is
given with the run-to-run standard error (groups: --group-key, default coupling_gamma). A group needs >= 3
runs for an error bar. Poisson sigma of one run is printed for reference.

usage: python3 tools/analysis/density_uniformity.py RUNDIR [RUNDIR ...] [--skip-steps K] [--level L]
           [--group-key coupling_gamma] [--json out.json]
  --skip-steps K   skip the first K state files after step 0 of every run (default 0; step 0, the
                   initial state, is never used)
  --level L        mark the run's leaf level in the report (otherwise read from run_info.txt, line
                   "fmm_level_used" or "leaf level"); all levels 2..6 are analysed anyway
Needs numpy. Reads x y z (columns 1-3) of the state files; line 1 is N.
"""
import argparse, glob, json, math, os, re, sys
import numpy as np

BOX_BINS = 32
LEAF_BINS = 16
LEVELS = (2, 3, 4, 5, 6)


def read_kv(path):
    d = {}
    try:
        for line in open(path):
            line = line.split("#")[0].strip()
            if "=" in line:
                k, v = line.split("=", 1); d[k.strip()] = v.strip()
            else:
                parts = line.split(None, 1)
                if len(parts) == 2: d.setdefault(parts[0], parts[1])
    except OSError:
        pass
    return d


def run_meta(rundir):
    info, setup = {}, {}
    for name in ("setup.in", "run_info.txt"):
        for p in glob.glob(os.path.join(rundir, "**", name), recursive=True):
            kv = read_kv(p)
            if name == "setup.in": setup.update(kv)
            info.update(kv)
    # md-sim-64: run_info.txt of md-sim < 45 wrote "allpairs (minimum image)" for FMM
    # runs; the input (setup.in) then has the method that ran
    fs = setup.get("force_method", "").split()
    if fs and fs[0] != "allpairs" and info.get("force_method", "").startswith("allpairs"):
        info["force_method"] = fs[0]
    L = None
    for k in ("box_length",):
        if k in info:
            try: L = float(info[k].split()[0])
            except ValueError: pass
    lev = None
    if "fmm_level_used" in info:
        try: lev = int(info["fmm_level_used"].split()[0])
        except ValueError: pass
    if lev is None:
        for v in info.values():
            m = re.search(r"leaf level (\d+)", v)
            if m: lev = int(m.group(1)); break
    if lev is None and "fmm_level" in info:
        try: lev = int(info["fmm_level"]) if int(info["fmm_level"]) >= 0 else None
        except ValueError: pass
    return info, L, lev


def step_of(path):
    m = re.search(r"state_step(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def fit_modes(prof, basis):
    """least squares of prof (relative deviation per bin) on the columns of basis"""
    A = np.asarray(basis).T
    coef, *_ = np.linalg.lstsq(A, prof, rcond=None)
    return coef


def analyse_run(rundir, skip, level_override):
    info, L, lev = run_meta(rundir)
    files = sorted(glob.glob(os.path.join(rundir, "**", "state_step*.in"), recursive=True), key=step_of)
    files = [f for f in files if step_of(f) > 0][skip:]          # step 0 (initial state) never counts
    if not files:
        return None
    box_counts = np.zeros(BOX_BINS)
    leaf_counts = {l: np.zeros(LEAF_BINS) for l in LEVELS}
    npos = 0
    for f in files:
        x = np.loadtxt(f, skiprows=1, usecols=(0, 1, 2))
        if L is None:                                   # gamma mode: n = 1 in units of r0^-3 is not assumed
            raise SystemExit(f"{rundir}: no box_length in run_info.txt / setup.in (give a run directory with run_info.txt)")
        u = np.mod(x, L).ravel() / L                     # all three axes pooled, in [0, 1)
        u[u >= 1.0] = 0.0
        box_counts += np.bincount(np.minimum((u * BOX_BINS).astype(int), BOX_BINS - 1), minlength=BOX_BINS)
        for l in LEVELS:
            fr = np.mod(u * (1 << l), 1.0)
            leaf_counts[l] += np.bincount(np.minimum((fr * LEAF_BINS).astype(int), LEAF_BINS - 1), minlength=LEAF_BINS)
        npos += u.size
    # box scale
    xb = (np.arange(BOX_BINS) + 0.5) / BOX_BINS
    rel = box_counts / box_counts.mean() - 1.0
    cb = fit_modes(rel, [np.cos(2 * np.pi * xb), np.sin(2 * np.pi * xb), 12.0 * ((xb - 0.5) ** 2 - 1.0 / 12.0)])
    res = {"run": rundir, "frames": len(files), "positions": int(npos), "L": L, "level": level_override if level_override is not None else lev,
           "group": None, "box_cos1": cb[0], "box_sin1": cb[1], "box_parab": cb[2],
           "box_chi2_dof": float(((box_counts - box_counts.mean()) ** 2 / box_counts.mean()).sum() / (BOX_BINS - 1)),
           "leaf": {}}
    xf = (np.arange(LEAF_BINS) + 0.5) / LEAF_BINS
    for l in LEVELS:
        c = leaf_counts[l]
        r = c / c.mean() - 1.0
        cf = fit_modes(r, [np.cos(2 * np.pi * xf), np.cos(4 * np.pi * xf)])
        res["leaf"][l] = {"cos1": cf[0], "cos2": cf[1], "edge": float(0.5 * (r[0] + r[-1])),
                          "chi2_dof": float(((c - c.mean()) ** 2 / c.mean()).sum() / (LEAF_BINS - 1))}
    res["poisson_leaf_bin"] = math.sqrt(LEAF_BINS / npos)
    res["info_species"] = info.get("num_species", "?")
    res["info_force"] = info.get("force_method", "?")
    return res, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--skip-steps", type=int, default=0)
    ap.add_argument("--level", type=int, default=None)
    ap.add_argument("--group-key", default="coupling_gamma")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = []
    for rd in a.runs:
        out = analyse_run(rd, a.skip_steps, a.level)
        if out is None:
            print(f"  {rd}: no state files after the skip, ignored", file=sys.stderr)
            continue
        res, info = out
        res["group"] = f"{info.get('force_method', '?')} {a.group_key}={info.get(a.group_key, '?')}"
        rows.append(res)
    if not rows:
        raise SystemExit("no runs with state files")
    print("Density with respect to the box and to the FMM leaf grid (relative deviations of the density)")
    print(f"  {len(rows)} runs; per run: three axes and all frames pooled; box profile {BOX_BINS} bins, leaf profile {LEAF_BINS} bins")
    print("  amplitudes: box cos/sin(2 pi x/L) and parabola a (dn/n = -a at the centre plane, +2a at the faces);")
    print("              leaf cos(2 pi f), cos(4 pi f), edge = outer 1/16 next to a face (box-scale bends also show at leaf levels 2-3)")
    print("  error = run-to-run standard error of the group mean (frames of a run are correlated); 'z' = mean / error")
    groups = {}
    for r in rows: groups.setdefault(r["group"], []).append(r)

    def stat(vals):
        v = np.asarray(vals, float)
        if len(v) < 3: return float(v.mean()), float("nan")
        return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))

    summary = {}
    for gname in sorted(groups):
        g = groups[gname]
        levs = sorted({r["level"] for r in g if r["level"] is not None})
        npos = sum(r["positions"] for r in g)
        print(f"\n  {gname}: {len(g)} runs, {npos:.3g} positions, leaf level(s) used {levs if levs else 'unknown'}, "
              f"species {sorted({r['info_species'] for r in g})}")
        s = {}
        for key in ("box_cos1", "box_sin1", "box_parab"):
            m, e = stat([r[key] for r in g]); s[key] = (m, e)
            print(f"    {key:10s} {m:+.2e} +- {e:.1e}  (z {m / e if e == e and e > 0 else float('nan'):+.1f})")
        print(f"    box chi2/dof per run: {np.mean([r['box_chi2_dof'] for r in g]):.2f} (1 for independent samples; >1 = correlated frames or structure)")
        for l in LEVELS:
            mark = " <- used" if l in levs else ""
            parts = []
            for key in ("cos1", "cos2", "edge"):
                m, e = stat([r["leaf"][l][key] for r in g]); s[f"leaf{l}_{key}"] = (m, e)
                parts.append(f"{key} {m:+.1e}+-{e:.0e} (z {m / e if e == e and e > 0 else float('nan'):+.1f})")
            print(f"    leaf level {l}: " + "  ".join(parts) + mark)
        print(f"    Poisson sigma of one leaf bin, one run: {np.mean([r['poisson_leaf_bin'] for r in g]):.1e}")
        summary[gname] = s
    if a.json:
        json.dump({"runs": rows, "summary": summary}, open(a.json, "w"), indent=1, default=float)
        print(f"\n  written {a.json}")


if __name__ == "__main__":
    main()
