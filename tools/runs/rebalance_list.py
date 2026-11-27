#!/usr/bin/env python3
"""rebalance_list.py -- rewrite a pack case list so the GPUs get equal REMAINING work (Python 3.6, no numpy).
(md-sim-46)
The pack worker takes cases w, w+4, w+8, ... of the list (read once when the job starts), so a list whose long cases
sit on the same worker index leaves GPUs idle for days. The list file is read again when the job chains, so rewriting it
now changes the next chain only (the running job keeps its own copy in memory).
  python3 tools/runs/rebalance_list.py <case list> [--ms 14.2] [--gpus 4] [--write]      (from the package folder)
  --ms: ms per step of these cases (for the hours printed), --gpus: workers per job (e.g. 4).
Remaining steps: num_steps of <data>/restart.in (= steps left after the last checkpoint) if the run is incomplete,
else num_steps of the input; done / failed cases are dropped from the new list (kept in <list>.before_rebalance).
"""
import os, re, sys
def kv(path, k):
    for l in open(path):
        if l.startswith(k + "="): return l.split("=", 1)[1].split("#")[0].strip()
    return None
L = sys.argv[1]; ms = float(sys.argv[sys.argv.index("--ms") + 1]) if "--ms" in sys.argv else 14.2
G = int(sys.argv[sys.argv.index("--gpus") + 1]) if "--gpus" in sys.argv else 4
cases = [l.strip() for l in open(L) if l.strip() and not l.lstrip().startswith("#")]
rem, done = {}, 0
for c in cases:
    root = kv(c, "run_root") or "output"; name = kv(c, "run_name")
    data = os.path.join(root, name, name + "Data")
    st = open(os.path.join(data, "status")).read().split()[0] if os.path.exists(os.path.join(data, "status")) else ""
    if st in ("done", "failed"): done += 1; continue
    r = os.path.join(data, "restart.in")
    rem[c] = int(kv(r, "num_steps")) if os.path.exists(r) else int(kv(c, "num_steps"))
# md-sim-46: the worker takes list index w, w+G, ... so every group must have the same number of cases
# (the last row may be short, and then its cases must belong to groups 0..k-1). Assign row by row: the G
# longest remaining cases go one each to the groups, longest to the least loaded group.
order = sorted(rem, key=lambda c: -rem[c]); g = [[0, []] for _ in range(G)]
for r0 in range(0, len(order), G):
    row = order[r0:r0 + G]
    for c, j in zip(row, sorted(g, key=lambda x: x[0])):
        j[0] += rem[c]; j[1].append(c)
g.sort(key=lambda x: -len(x[1])); rows = max(len(x[1]) for x in g) if g[0][1] else 0
flat = [x[1][r] for r in range(rows) for x in g if r < len(x[1])]
assert all(flat[i] in g[i % G][1] for i in range(len(flat)))      # index i -> worker i % G
# old layout for comparison
old = [0] * G
for i, c in enumerate(cases):
    if c in rem: old[i % G] += rem[c]
h = lambda s: s * ms / 1000 / 3600
print("%s: %d cases, %d done/failed, %d left, %.0f GPU h left (at %.1f ms/step)" % (L, len(cases), done, len(rem), h(sum(rem.values())), ms))
print("  now (index w, w+G, ...): GPU hours %s -> job ends when the longest is done: %.1f h" % (" / ".join("%.1f" % h(x) for x in old), h(max(old))))
print("  balanced            : GPU hours %s -> %.1f h" % (" / ".join("%.1f" % h(x[0]) for x in g), h(max(x[0] for x in g))))
for c in order[:6]: print("    longest: %-60s %8d steps (%.1f h)" % (c, rem[c], h(rem[c])))
if "--write" in sys.argv:
    os.rename(L, L + ".before_rebalance")
    open(L, "w").write("".join(c + "\n" for c in flat))
    print("written %s (%d cases); old list -> %s.before_rebalance" % (L, len(flat), L))
else:
    print("(dry run; add --write to rewrite the list)")
