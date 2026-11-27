#!/bin/sh
# md-sim-42: equilibrium VACF diagnostic (vacf_interval / vacf_lags / vacf_start / vacf_frame).
#  1. vacf.csv == the VACF computed from native dumps of the same run (species frame, two species, drift)
#  2. vacf on/off: timeseries.csv identical (the diagnostic does not touch the trajectory)
#  3. chained run (wall_limit segments) == straight run's VACF over the pairs that do not cross a restart
#  4. bad vacf keys refused
# usage: sh tests/test_vacf.sh [./md_sim | ./md_sim_gpu]
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim}
case "$BIN" in *gpu*) BACKEND=gpu ;; *) BACKEND=cpu ;; esac
D=output/_vacf_test
rm -rf $D && mkdir -p $D
base() { cat <<EOF
run_mode=gamma
coupling_gamma=1.0
dt=0.004
rmin2=0.0001
output_interval=25
init_mode=random
random_seed=777
num_species=2
species0_count=300
species0_mass=1.0
species0_charge=1.0
species0_temperature=1.0
species1_count=212
species1_mass=4.0
species1_charge=1.0
species1_temperature=1.0
species1_drift=0.3,0,0
force_method=ewald
ewald_tol=1e-6
backend=$BACKEND
run_root=$D
progress_seconds=-1
num_steps=600
vacf_interval=5
vacf_lags=30
vacf_start=20
EOF
}
{ base; echo run_name=straight; echo dump_interval=5; echo dump_format=native; } > $D/straight.in
{ base; echo run_name=off; echo vacf_interval=0; } > $D/off.in
{ base; echo run_name=chain; echo dump_interval=0; [ -z "$STOP_EVERY" ] && echo wall_limit=${WL:-0.25}; } > $D/chain.in   # md-sim-51: STOP_EVERY=k (MD_TEST_STOP_EVERY)
$BIN $D/straight.in > $D/log_straight.txt
$BIN $D/off.in > $D/log_off.txt
cmp -s $D/straight/straightData/timeseries.csv $D/off/offData/timeseries.csv || { echo "FAIL: vacf on/off changed timeseries.csv"; exit 1; }
seg=1
set +e
MD_TEST_STOP_EVERY=${STOP_EVERY:-0} $BIN $D/chain.in > $D/log_chain_1.txt; rc=$?
while [ $rc -eq 3 ] && [ $seg -lt 200 ]; do
  seg=$((seg + 1)); MD_TEST_STOP_EVERY=${STOP_EVERY:-0} $BIN $D/chain/chainData/restart.in > $D/log_chain_$seg.txt; rc=$?
done
set -e
[ $rc -eq 0 ] || { echo "FAIL: chained run ended with rc $rc"; exit 1; }
grep -h "^Stopping\|stopped at step\|checkpoint at step" $D/log_chain_*.txt > $D/stops.txt || true
# 5 (md-sim-42). node failure: SIGKILL after a periodic checkpoint, continue from restart.in. vacf.csv must hold
#    exactly the pairs inside [.. checkpoint] and inside (checkpoint ..]: the samples the dead run took after its last
#    checkpoint are dropped with it.
{ base; echo run_name=dead; echo dump_interval=0; echo checkpoint_seconds=${CKPT:-0.5}; } > $D/dead.in
$BIN $D/dead.in > $D/log_dead.txt 2>&1 &
pid=$!
t=0; while kill -0 $pid 2>/dev/null && [ ! -f $D/dead/deadData/status ]; do sleep 0.1; t=$((t+1)); [ $t -gt 600 ] && break; done
sleep ${KILL_AFTER:-1.5}
if ! kill -9 $pid 2>/dev/null; then echo "FAIL: the dead run finished before it could be killed (lower CKPT / KILL_AFTER)"; exit 1; fi
wait $pid 2>/dev/null || true
grep -q '^incomplete' $D/dead/deadData/status || { echo "FAIL: no periodic checkpoint before the kill"; exit 1; }
ck=$(sed -n 's/^start_step=//p' $D/dead/deadData/restart.in)
$BIN $D/dead/deadData/restart.in > $D/log_dead_cont.txt
python3 - "$D" "$seg" "$ck" <<'EOF'
# md-sim-42: pure python (no numpy) so the test runs on any python3 >= 3.6
import csv, glob, re, sys
D, nseg, ck = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
def rows(f): return {int(r["lag"]): r for r in csv.DictReader(open(f))}
fs = sorted(glob.glob(D + "/straight/dump/state_step*.in") + glob.glob(D + "/straight/straightData/dump/state_step*.in"),
            key=lambda f: int(re.search(r"step(\d+)", f).group(1)))
steps, V, S = [], [], None
for f in fs:
    st = int(re.search(r"step(\d+)", f).group(1))
    if st < 20 or (st - 20) % 5 or st in steps: continue
    L = [l for l in open(f) if l.strip() and not l.lstrip().startswith("#")]
    n = int(L[0].split()[0]); vals = [float(x) for x in " ".join(L[1:]).split()]; w = len(vals) // n
    a = [vals[i * w:(i + 1) * w] for i in range(n)]
    S = [int(r[8]) for r in a]; v = [r[3:6] for r in a]
    for s in (0, 1):
        idx = [i for i in range(n) if S[i] == s]
        m = [sum(v[i][d] for i in idx) / len(idx) for d in range(3)]
        for i in idx: v[i] = [v[i][d] - m[d] for d in range(3)]
    steps.append(st); V.append(v)
T = len(V); n = len(S); ns = [S.count(0), S.count(1)]
def dot(t, u, s): return sum(V[t][i][0] * V[u][i][0] + V[t][i][1] * V[u][i][1] + V[t][i][2] * V[u][i][2] for i in range(n) if S[i] == s)
# 1. straight
r = rows(D + "/straight/straightData/vacf.csv"); mx = 0.0
for k, row in r.items():
    assert int(row["count"]) == T - k, (k, row["count"], T - k)
    for s in (0, 1):
        c = sum(dot(t, t - k, s) for t in range(k, T)) / (T - k) / ns[s]
        mx = max(mx, abs(c - float(row["c_%d" % s])) / abs(c))
if mx > 1e-12: print("FAIL: vacf.csv vs dumps max rel diff %.3e" % mx); sys.exit(1)
# 3. chain: segment boundaries = the global steps the later segments started from (restart.in start_step)
starts = []
for f in sorted(glob.glob(D + "/log_chain_*.txt"), key=lambda f: int(re.search(r"_(\d+)\.txt", f).group(1)))[:-1]:
    m = re.search(r"stop requested \((?:wall_limit|test_stop)\) at step (\d+)", open(f).read())   # global step of the checkpoint
    if m: starts.append(int(m.group(1)))
if nseg > 1 and len(starts) != nseg - 1:
    print("FAIL: could not read the restart steps from the chain logs (%s)" % starts); sys.exit(1)
import bisect
segid = [bisect.bisect_right(starts, st) for st in steps]
# a sample at a segment's first step (= the previous segment's stop step) belongs to the previous segment
for j, st in enumerate(steps):
    if st in starts: segid[j] -= 1
rc = rows(D + "/chain/chainData/vacf.csv"); mx = 0.0
for k, row in rc.items():
    pairs = [t for t in range(k, T) if segid[t] == segid[t - k]]
    assert int(row["count"]) == len(pairs), (k, row["count"], len(pairs))
    for s in (0, 1):
        c = sum(dot(t, t - k, s) for t in pairs) / len(pairs) / ns[s]
        mx = max(mx, abs(c - float(row["c_%d" % s])) / abs(c))
if mx > 1e-9: print("FAIL: chained vacf.csv vs straight dumps (same-segment pairs) max rel diff %.3e" % mx); sys.exit(1)
# 5. killed after the periodic checkpoint at step ck, continued
rd = rows(D + "/dead/deadData/vacf.csv"); md = 0.0
segd = [0 if st <= ck else 1 for st in steps]
for k, row in rd.items():
    pairs = [t for t in range(k, T) if segd[t] == segd[t - k]]
    assert int(row["count"]) == len(pairs), ("dead", k, row["count"], len(pairs))
    for s in (0, 1):
        c = sum(dot(t, t - k, s) for t in pairs) / len(pairs) / ns[s]
        md = max(md, abs(c - float(row["c_%d" % s])) / abs(c))
if md > 1e-9: print("FAIL: killed + continued vacf.csv vs same-segment pairs max rel diff %.3e" % md); sys.exit(1)
print("  vacf: killed after the periodic checkpoint at step %d + continued == same-segment pairs (max rel %.1e)" % (ck, md))
print("  vacf: straight == dumps (%d samples), chain of %d segments (restarts at %s) == same-segment pairs (max rel %.1e)" % (T, nseg, starts, mx))
EOF
# 4. bad keys
for bad in "vacf_lags=0" "vacf_lags=5000" "vacf_frame=foo" "vacf_interval=-1" "vacf_start=-5"; do
  { base; echo run_name=bad; echo "$bad"; echo num_steps=5; } > $D/bad.in
  if $BIN $D/bad.in > $D/log_bad.txt 2>&1; then echo "FAIL: $bad accepted"; exit 1; fi
done
echo "PASS: vacf diagnostic: == dump VACF, trajectory unchanged, chained and killed+continued == same-segment pairs, bad keys refused"
