#!/usr/bin/env python3
"""extend_runs.py -- continue FINISHED runs to a later end time     (md-sim-46)

A finished run (status "done") leaves its last state in <run folder>/dump/state_step<N>.in (md-sim-39 and
later always dump the final state, also with dump_interval=0). This script writes, in the run's data
folder, the same two files md_sim writes when it stops at the wall limit:
  <data dir>/restart.in   the run's input + init_file=<last dump>, start_step=N, num_steps=<rest>,
                          continue_run=on, energy_ref=<E0 of the first segment, exact>, run_root/run_name,
                          and for FMM runs the leaf level (and small-box mode) the run used
  <data dir>/status       "incomplete N <new last step>"   (the old one kept as status_done_<N>)
so a batch script or a plain `md_sim <data dir>/restart.in`
continues it like any interrupted run, appending to timeseries.csv and the moment CSVs
(docs/CHAIN_RUNS.txt). The continuation is the same trajectory a longer run would have made
(tests/test_extend_runs.sh: byte-identical CSVs).

FMM runs with fmm_level_select=tune: the level is decided at start-up by timing, so a new segment
could pick another one. The level the run used is taken, in this order, from
  run_info.txt  "fmm_level_used" / "fmm_smallbox_used"  (md-sim-46 and later, last segment wins)
  <data dir>/restart.in "fmm_level=" / "fmm_smallbox="     (a periodic checkpoint left it; md-sim-39+)
and written into the new restart.in. bmom.csv's fixed v_T likewise (run_info.txt "bmom_vt_used", md-sim-50).
E0 (energy_health) likewise: run_info.txt "energy_ref_used"
(md-sim-46), else a restart.in, else the first timeseries row (10 digits: the health column may then
differ from a straight run in its last digit; the trajectory does not). If neither level exists the script says so; the continuation then tunes
again (a different tree only changes rounding: same statistics, not the same trajectory).

usage (Python 3.6 OK, numpy not needed):
  runs in this folder:      python3 tools/runs/extend_runs.py --inplace --t-end 7000 --out <list> <case inputs>
  runs of another package:  python3 tools/runs/extend_runs.py --src ../other-package --t-end 3000 \\
                                --moments "M02 M03 M04 M11 M20" --out input/ext/cases_ext.txt \\
                                input/cases/case_s01.in [more, paths relative to --src]
  (--src copies the run folder, the case input and its init state here; the old package is not touched)
"""
import argparse
import os
import re
import shutil
import sys

ap = argparse.ArgumentParser()
ap.add_argument("cases", nargs="+", help="case inputs, relative to --src")
ap.add_argument("--src", default=".", help="old package folder that ran the cases")
ap.add_argument("--inplace", action="store_true", help="the runs are in THIS folder (extend again, no copy)")
ap.add_argument("--t-end", type=float, required=True, help="new end time (time units)")
ap.add_argument("--moments", default="", help="new moment list (empty: keep the run's list)")
ap.add_argument("--out", required=True, help="case list to write (one input per line)")
ap.add_argument("--force", action="store_true", help="overwrite an existing copy here")
a = ap.parse_args()

DROP = ("init_mode", "init_file", "start_step", "num_steps", "continue_run", "energy_ref",
        "fortran_pos_file", "fortran_vel_file", "run_name", "run_root", "fmm_level", "fmm_smallbox", "bmom_vt")


def keyval(path):
    d = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                d[k.strip()] = v.strip()
    return d


def first_last_rows(csv):
    with open(csv) as f:
        head = f.readline().strip().split(",")
        first = f.readline().strip().split(",")
        last = first
        for line in f:
            if line.strip():
                last = line.strip().split(",")
    return head, first, last


def fmm_tree(data):
    """(level, smallbox, where) the run used, or (None, None, None)"""
    ri = os.path.join(data, "run_info.txt")
    lev = sb = None
    if os.path.exists(ri):
        for line in open(ri):
            m = re.match(r"fmm_level_used\s+(\d+)", line)
            if m: lev = m.group(1)
            m = re.match(r"fmm_smallbox_used\s+(\w+)", line)
            if m: sb = m.group(1)
    if lev is not None:
        return lev, sb, "run_info.txt"
    rs = os.path.join(data, "restart.in")
    if os.path.exists(rs):
        kv = keyval(rs)
        if "fmm_level" in kv:
            return kv["fmm_level"], kv.get("fmm_smallbox"), "restart.in"
    return None, None, None


def bmom_vt_of(data, case_kv):
    """md-sim-50: the fixed v_T of bmom.csv (docs/BFIELD.txt): the input's bmom_vt, else run_info.txt
    "bmom_vt_used" (first one), else a checkpoint restart.in. None if bmom is off or unknown."""
    if case_kv.get("bmom", "off") != "on":
        return None
    if float(case_kv.get("bmom_vt", "0") or 0) > 0:
        return case_kv["bmom_vt"]
    ri = os.path.join(data, "run_info.txt")
    if os.path.exists(ri):
        for line in open(ri):
            m = re.match(r"bmom_vt_used\s+(\S+)", line)
            if m:
                return m.group(1)
    rs = os.path.join(data, "restart.in")
    if os.path.exists(rs):
        return keyval(rs).get("bmom_vt")
    return None


def exact_e0(data):
    """energy_ref of the first segment at full precision: run_info.txt "energy_ref_used" (md-sim-46; the
    FIRST one, later segments repeat it) or a restart.in left by a checkpoint"""
    ri = os.path.join(data, "run_info.txt")
    if os.path.exists(ri):
        for line in open(ri):
            m = re.match(r"energy_ref_used\s+(\S+)", line)
            if m:
                return float(m.group(1)), "run_info.txt"
    rs = os.path.join(data, "restart.in")
    if os.path.exists(rs):
        kv = keyval(rs)
        if "energy_ref" in kv:
            return float(kv["energy_ref"]), "restart.in"
    return None, None


out_cases = []
if a.inplace and os.path.abspath(a.src) != os.path.abspath("."):
    sys.exit("--inplace needs --src . (run from the folder that holds the runs)")
for c in a.cases:
    src_in = os.path.join(a.src, c)
    p = keyval(src_in)
    root, name, dt = p.get("run_root", "output"), p["run_name"], float(p["dt"])
    src_run = os.path.join(a.src, root, name)
    src_data = os.path.join(src_run, name + "Data")
    st = open(os.path.join(src_data, "status")).read().split()
    if not st or st[0] != "done":
        sys.exit("%s: status is %r, not done -- finish it in %s first" % (c, " ".join(st), a.src))
    head, first, last = first_last_rows(os.path.join(src_data, "timeseries.csv"))
    N = int(last[head.index("step")])
    E0, e_from = exact_e0(src_data)
    if E0 is None:      # runs before md-sim-46 without a restart.in: 10 digits from the CSV; energy_health
        E0, e_from = float(first[head.index("energy")]), "timeseries.csv, 10 digits"   # may differ in its last digit
    ckpt_rel = os.path.join(root, name, "dump", "state_step%010d.in" % N)
    if not os.path.exists(os.path.join(a.src, ckpt_rel)):
        sys.exit("%s: last state %s not found (runs before md-sim-39 with dump_interval=0 have none:"
                 " use tools/runs/make_long_inputs.py)" % (c, os.path.join(a.src, ckpt_rel)))
    new_last = int(round(a.t_end / dt))
    if new_last <= N:
        sys.exit("%s: already at step %d >= %d (t_end %g)" % (c, N, new_last, a.t_end))

    # copy run folder and case input here
    dst_run = os.path.join(root, name)
    if not a.inplace:
        if os.path.exists(dst_run):
            if not a.force:
                sys.exit("%s exists here (use --force to overwrite)" % dst_run)
            shutil.rmtree(dst_run)
        os.makedirs(root, exist_ok=True)
        shutil.copytree(src_run, dst_run)
        os.makedirs(os.path.dirname(c) or ".", exist_ok=True)
        shutil.copy2(src_in, c)
        init = p.get("init_file", "")
        if init and os.path.exists(os.path.join(a.src, init)) and not os.path.exists(init):
            os.makedirs(os.path.dirname(init) or ".", exist_ok=True)
            shutil.copy2(os.path.join(a.src, init), init)       # keeps the case self-contained here

    data = os.path.join(dst_run, name + "Data")
    lev, sb, where = fmm_tree(data) if p.get("force_method") == "fmm" else (None, None, None)
    lines = []
    base = os.path.join(data, "restart.in")          # inplace: keep the last segment's settings (e.g. moments)
    if not (a.inplace and os.path.exists(base)):
        base = c
    with open(base) as f:
        for line in f:
            s = line.strip()
            if s.startswith("# --- continuation"):
                break
            if s.startswith("# md_check: new_experiment"):
                continue
            k = s.split("=", 1)[0].strip() if "=" in s and not s.startswith("#") else None
            if k in DROP:
                continue
            if k and k.startswith("species") and k.endswith("_drift"):
                continue
            if k == "moments" and a.moments:
                line = "moments=%s\n" % a.moments
            lines.append(line)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    lines.append("# --- continuation written by tools/runs/extend_runs.py (finished run extended to t = %g) ---\n" % a.t_end)
    lines.append("init_mode=file\ninit_file=%s\nstart_step=%d\nnum_steps=%d\ncontinue_run=on\nenergy_ref=%.17g\n"
                 % (ckpt_rel, N, new_last - N, E0))
    note = ""
    if p.get("force_method") == "fmm":
        if lev is not None:
            lines.append("fmm_level=%s\n" % lev)
            if sb and p.get("pair_precision", "fp64") == "mixed":
                lines.append("fmm_smallbox=%s\n" % sb)
            note = ", FMM level %s%s (from %s)" % (lev, "/" + sb if sb else "", where)
        elif p.get("fmm_level_select", "tune") == "tune" and "fmm_level" not in p:
            note = ", FMM level NOT recorded (run before md-sim-46): the continuation tunes again"
    vt = bmom_vt_of(data, p)
    if vt is not None:
        lines.append("bmom_vt=%s\n" % vt)
        note += ", bmom v_T %s" % vt
    elif p.get("bmom") == "on":
        note += ", bmom v_T NOT recorded: the extension measures it again (bmom.csv scale changes)"
    lines.append("run_root=%s\nrun_name=%s\n" % (root, name))
    with open(os.path.join(data, "restart.in"), "w") as g:
        g.writelines(lines)
    shutil.copy2(os.path.join(data, "status"), os.path.join(data, "status_done_%d" % N))
    with open(os.path.join(data, "status"), "w") as g:
        g.write("incomplete %d %d\n" % (N, new_last))
    out_cases.append(c)
    print("%-55s step %d (t %g) -> %d (t %g), E0 %.10g (%s)%s%s" % (c, N, N * dt, new_last, a.t_end, E0, e_from,
          ", moments: " + a.moments if a.moments else "", note))

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out, "w") as g:
    g.write("".join(x + "\n" for x in out_cases))
print("-> %s (%d cases)" % (a.out, len(out_cases)))
