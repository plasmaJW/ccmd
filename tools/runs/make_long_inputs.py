#!/usr/bin/env python3
"""make_long_inputs.py -- rerun finished cases from t = 0 to a later end time   (md-sim-46)

Only for runs made BEFORE md-sim-39 with dump_interval=0: those did not dump the final state, so
tools/runs/extend_runs.py has nothing to continue from. (md-sim-39 and later always dump it; use
extend_runs.py, which costs only the new part.) md_sim is deterministic (mixed precision: fixed-point accumulation; the same start gives
the same trajectory on the PC GPU and on GH200), so rerunning the same input from t = 0
reproduces the old t <= 600 / 1000 part exactly and then goes on -- the overlap is a free check.

Per case: copy the case input and its init state from --src, set num_steps for --t-end, the moment
list (--moments) and dump_interval (--dump-every, time units; the last state is then also dumped,
so the run can be extended later with tools/runs/extend_runs.py --inplace).

usage (from this folder):
  python3 tools/runs/make_long_inputs.py --src ../other-package --t-end 3000 --moments "M02 M03 M04 M11 M20" \
      --dump-every 500 --out input/long/cases_long_s01.txt input/cases/case_s01.in ...
"""
import argparse, os, re, shutil, sys
ap = argparse.ArgumentParser()
ap.add_argument("cases", nargs="+"); ap.add_argument("--src", required=True)
ap.add_argument("--t-end", type=float, required=True); ap.add_argument("--moments", default="")
ap.add_argument("--dump-every", type=float, default=500.0); ap.add_argument("--out", required=True)
a = ap.parse_args()
out = []
for c in a.cases:
    src_in = os.path.join(a.src, c)
    txt = open(src_in).read()
    dt = float(re.search(r"^dt=(\S+)", txt, re.M).group(1))
    init = re.search(r"^init_file=(\S+)", txt, re.M).group(1)
    name = re.search(r"^run_name=(\S+)", txt, re.M).group(1)
    m = re.search(r"^run_root=(\S+)", txt, re.M); root = m.group(1) if m else "output"
    if os.path.exists(os.path.join(root, name)):
        sys.exit("%s/%s already exists here -- remove it or use another folder" % (root, name))
    if re.search(r"^force_method=fmm", txt, re.M) and not re.search(r"^fmm_level=", txt, re.M):
        print("  note: %s is FMM without fmm_level; on the GPU the tune may pick another level than the"
              " old run (same statistics, the overlap is then not bit-identical)" % c)
    if not os.path.exists(os.path.join(a.src, init)):
        sys.exit("%s: init state %s not found" % (c, os.path.join(a.src, init)))
    n = int(round(a.t_end / dt)); de = int(round(a.dump_every / dt))
    txt = re.sub(r"^num_steps=.*$", "num_steps=%d" % n, txt, flags=re.M)
    txt = re.sub(r"^dump_interval=.*$", "dump_interval=%d" % de, txt, flags=re.M)
    if "dump_format=" not in txt:
        txt = txt.replace("dump_interval=%d" % de, "dump_interval=%d\ndump_format=native" % de)
    if a.moments:
        txt = re.sub(r"^moments=.*$", "moments=%s" % a.moments, txt, flags=re.M)
    txt = txt.replace("# md_check: new_experiment",
                      "# make_long_inputs.py: rerun of %s/%s to t = %g (same start state -> same trajectory)\n# md_check: new_experiment" % (a.src, c, a.t_end), 1)
    os.makedirs(os.path.dirname(c) or ".", exist_ok=True); os.makedirs(os.path.dirname(init) or ".", exist_ok=True)
    shutil.copy2(os.path.join(a.src, init), init)
    open(c, "w").write(txt)
    out.append(c)
    print("%-55s t_end %g (%d steps), dump every %d steps, moments %s" % (c, a.t_end, n, de, a.moments or "(kept)"))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
open(a.out, "w").write("".join(x + "\n" for x in out))
print("-> %s (%d cases)" % (a.out, len(out)))
