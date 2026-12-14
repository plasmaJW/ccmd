#!/bin/sh
# md-sim-80: entropy.csv in a run (docs/ENTROPY.txt).
#   1. two species (masses 1 and 4, temperatures 1 and 0.5), Ewald, N 256 + 256: entropy.csv has one row per
#      entropy step, the header of the default set, nclip 0, and s_total = s_kin + s2
#   2. s2 of the rows at the g(r) steps equals s2 rebuilt from gr_step*.dat by the same rule (bins merged to
#      20 pairs at g = 1, noise term 1/(2N) per nonzero bin), to the 6 printed digits of g
#   3. entropy=on does not change the trajectory (timeseries.csv byte for byte against entropy=off)
#   4. a chain (stops every 70 steps) writes the same entropy.csv as the straight run
#   5. input errors: entropy=maybe, entropy_moments=Q12
#   6. (GPU, make gpu-entropy-test) BACKEND=gpu runs 1-5 with the GPU binary, and its entropy.csv equals the CPU
#      run of the same input to 1e-9 (pair_precision fp64)
# usage: sh tests/test_entropy_run.sh ./md_sim            BACKEND=gpu sh tests/test_entropy_run.sh ./md_sim_gpu ./md_sim
set -e
cd "$(dirname "$0")/.."
CPU=${1:-./md_sim}
D=output/_entropy_run${BACKEND:+_$BACKEND}
REF=${2:-}
rm -rf $D && mkdir -p $D
fail() { echo "FAIL: $*"; exit 1; }
mk() {   # name, key=value ...
    nm=$1; shift
    { echo run_mode=gamma; echo coupling_gamma=2.5; echo dt=0.002; echo rmin2=0.0001
      echo num_steps=200; echo output_interval=10; echo init_mode=random; echo random_seed=31
      echo num_species=2
      echo species0_count=256; echo species0_mass=1.0; echo species0_charge=1.0; echo species0_temperature=1.0
      echo species1_count=256; echo species1_mass=4.0; echo species1_charge=1.0; echo species1_temperature=0.5
      echo force_method=ewald; echo moments=none; echo dump_interval=0; echo progress_seconds=-1
      echo run_root=$D; echo run_name=$nm
      [ -n "$BACKEND" ] && echo backend=$BACKEND && echo pair_precision=fp64
      for x in "$@"; do echo "$x"; done; } > $D/$nm.in
}

mk a entropy=on entropy_interval=20 gr_steps=0,100,-1
$CPU $D/a.in > $D/log_a.txt 2>&1 || { tail -5 $D/log_a.txt; fail "run a"; }
grep -q "^Entropy: .*5 moment(s), pair part" $D/log_a.txt || fail "no Entropy start line"
python3 - $D/a/aData <<'PY' || fail "entropy.csv checks"
import sys, csv, math, glob
d = sys.argv[1]
R = list(csv.DictReader(open(d + "/entropy.csv")))
h = list(R[0].keys())
assert len(R) == 11, "rows %d" % len(R)
assert [r["step"] for r in R] == [str(20 * i) for i in range(11)]
for c in ("d02_s0", "d03_s0", "d04_s0", "d11_s0", "d20_s0", "s2_00", "s2_01", "s2_11", "s_kin", "s2", "s_total"):
    assert c in h, c
for r in R:
    assert r["nclip_s0"] == "0" and r["nclip_s1"] == "0"
    assert abs(float(r["s_total"]) - float(r["s_kin"]) - float(r["s2"])) < 1e-9
    assert abs(float(r["s2_00"]) + float(r["s2_01"]) + float(r["s2_11"]) - float(r["s2"])) < 1e-8
    sk = sum(256 / 512 * float(r["skin_s%d" % s]) for s in (0, 1))
    assert abs(sk - float(r["s_kin"])) < 1e-9
# s2 from the g(r) files, same rule as src/entropy.c
N, ns, n_s = 512, 2, [256, 256]
L = N ** (1 / 3)
V = L ** 3
for f in sorted(glob.glob(d + "/gr_step*.dat")):
    step = int(f[-14:-4])
    rows = [list(map(float, l.split())) for l in open(f) if not l.startswith("#")]
    dr = rows[1][0] - rows[0][0]
    s2, col = 0.0, 1
    for s in range(ns):
        for t in range(s, ns):
            P = n_s[s] * (n_s[s] - 1) / 2 if s == t else n_s[s] * n_s[t]
            integ = nz = 0.0
            c = shell = 0.0
            for b, row in enumerate(rows):
                r0, r1 = b * dr, (b + 1) * dr
                sh = 4 / 3 * math.pi * (r1 ** 3 - r0 ** 3)
                shell += sh
                c += row[col] * P * sh / V
                expc = P * shell / V
                if expc < 20.0 and b < len(rows) - 1:
                    continue
                g = c / expc
                integ += ((g * math.log(g) if g > 0 else 0.0) - g + 1.0) * shell
                if c > 0.5:
                    nz += 1
                c = shell = 0.0
            s2 += -(P / V) * integ / N + 0.5 * nz / N
            col += 1
    row = [r for r in R if int(r["step"]) == step][0]
    assert abs(s2 - float(row["s2"])) < 2e-4, "step %d: s2 from g(r) %.6f, entropy.csv %s" % (step, s2, row["s2"])
    print("    step %4d: s2 %.6f (entropy.csv) = %.6f (from gr_step file)" % (step, float(row["s2"]), s2))
PY

mk b entropy=off gr_steps=0,100,-1
$CPU $D/b.in > $D/log_b.txt 2>&1 || fail "run b"
cmp -s $D/a/aData/timeseries.csv $D/b/bData/timeseries.csv || fail "entropy=on changed the trajectory"
[ ! -e $D/b/bData/entropy.csv ] || fail "entropy=off wrote entropy.csv"
for f in $D/a/aData/gr_step*.dat; do cmp -s $f $D/b/bData/$(basename $f) || fail "g(r) differs: $f"; done
echo "  entropy=on: same timeseries.csv and g(r) files as entropy=off"

mk c entropy=on entropy_interval=20
set +e
MD_TEST_STOP_EVERY=70 $CPU $D/c.in > $D/log_c1.txt 2>&1; rc=$?; k=1
while [ $rc -eq 3 ] && [ $k -lt 10 ]; do
    k=$((k+1))
    MD_TEST_STOP_EVERY=70 $CPU $D/c/cData/restart.in > $D/log_c$k.txt 2>&1; rc=$?
done
set -e
[ $rc -eq 0 ] || fail "chain rc=$rc"
[ $k -ge 3 ] || fail "chain: only $k segments"
mk s entropy=on entropy_interval=20
$CPU $D/s.in > $D/log_s.txt 2>&1 || fail "run s"
cmp -s $D/s/sData/entropy.csv $D/c/cData/entropy.csv || fail "chain != straight (entropy.csv)"
echo "  chain of $k segments == straight run (entropy.csv byte for byte)"

for bad in "entropy=maybe" "entropy=on entropy_moments=Q12" "entropy_pair=yes"; do
    mk e $bad num_steps=2; sed -i "s/ entropy_moments/\nentropy_moments/" $D/e.in
    if $CPU $D/e.in > $D/log_e.txt 2>&1; then fail "accepted $bad"; fi
    rm -rf $D/e
done
echo "  refused: entropy=maybe, entropy_moments=Q12, entropy_pair=yes"
if [ -n "$REF" ]; then
    mk r entropy=on entropy_interval=20 backend=cpu
    sed -i '/^backend=gpu$/d' $D/r.in
    $REF $D/r.in > $D/log_r.txt 2>&1 || fail "CPU reference run"
    python3 - $D/a/aData/entropy.csv $D/r/rData/entropy.csv <<'PY' || fail "GPU != CPU"
import sys, csv
A = list(csv.DictReader(open(sys.argv[1]))); B = list(csv.DictReader(open(sys.argv[2])))
assert len(A) == len(B)
w = max(abs(float(a[k]) - float(b[k])) for a, b in zip(A, B) for k in a if k not in ("step", "time"))
assert w < 1e-9, "max difference %.2e" % w
print("    GPU entropy.csv == CPU to %.1e" % w)
PY
fi
echo "PASS: entropy.csv (columns, s2 = g(r) files, trajectory unchanged, chain == straight, input errors)"
