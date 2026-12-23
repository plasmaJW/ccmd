#!/bin/sh
# md-sim-82: rmin2_attract (docs/RMIN_ATTRACT.txt). 128 ions (q +1, m 1) + 128 light particles (m 0.01),
# coupling_gamma 0.1, rmin2 1e-4, random start.
#   1. same-sign charges: rmin2_attract=0.01 changes nothing (timeseries byte-identical to the run without it)
#   2. opposite charges, rmin2_attract = rmin2: byte-identical to the run without the key
#   3. opposite charges, rmin2_attract=0.01 (rmin_attract 0.1), dt 1e-3, 1 t0: the energy is conserved
#      (max |health - 1| < 1e-4) with force_method allpairs, ewald and fmm (each path uses the key),
#      while the same run without the key (rmin 0.01 for all pairs) is not (> 1e-3: the test can tell)
#   4. input error: rmin2_attract < 0
# GPU (second argument, md_sim_gpu): case 3 with allpairs fp64 / mixed, ewald fp64 / mixed and fmm mixed
#   (max |health - 1| < 1e-4), and case 1 on the GPU (byte-identical energy rows)
# usage: sh tests/test_rmin_attract_run.sh [./md_sim] [./md_sim_gpu]
set -e
cd "$(dirname "$0")/.."
CPU=${1:-./md_sim}
GPU=$2
D=output/_rmin_attract_run${SLURM_JOB_ID:+_$SLURM_JOB_ID}
rm -rf $D && mkdir -p $D
fail() { echo "FAIL: $*"; exit 1; }
mk() {   # name, q1, key=value ...
    nm=$1; q1=$2; shift 2
    cat > $D/$nm.in <<EOF
num_steps=1000
dt=0.001
rmin2=0.0001
output_interval=50
init_mode=random
random_seed=7
run_mode=gamma
coupling_gamma=0.1
num_species=2
species0_count=128
species0_mass=1.0
species0_charge=1.0
species0_temperature=1.0
species1_count=128
species1_mass=0.01
species1_charge=$q1
species1_temperature=1.0
run_root=$D
run_name=$nm
progress_seconds=-1
dump_interval=0
EOF
    for x in "$@"; do echo "$x" >> $D/$nm.in; done
}
run() { "$1" $D/$2.in > $D/$2.log 2>&1 || { tail -5 $D/$2.log; fail "$2 did not run"; }; }
ts() { echo $D/$1/$1Data/timeseries.csv; }
same() { cmp -s "$(ts $1)" "$(ts $2)" || fail "$1 and $2 differ"; }
health() {   # name, limit, lt|gt
    python3 - "$(ts $1)" $2 $3 <<'PY' || fail "$1"
import sys
f, lim, how = sys.argv[1], float(sys.argv[2]), sys.argv[3]
rows = [l.rstrip("\n").split(",") for l in open(f)][1:]
h = max(abs(float(r[-1]) - 1.0) for r in rows)
ok = h < lim if how == "lt" else h > lim
print("  %-22s max |health - 1| = %.2e (%s %.0e)" % (f.split("/")[-3], h, "<" if how == "lt" else ">", lim))
assert ok
PY
}

# 1. same sign
mk same0 1.0; mk same1 1.0 rmin2_attract=0.01
run $CPU same0; run $CPU same1; same same0 same1
grep -q "has no effect" $D/same1.log || fail "same-sign warning missing"
# 2. rmin2_attract = rmin2
mk opp0 -1.0 num_steps=200; mk opp1 -1.0 num_steps=200 rmin2_attract=0.0001
run $CPU opp0; run $CPU opp1; same opp0 opp1
# 3. conservation, three force paths
mk noatt -1.0
mk ap -1.0 rmin2_attract=0.01
mk ew -1.0 rmin2_attract=0.01 force_method=ewald
mk fm -1.0 rmin2_attract=0.01 force_method=fmm
for x in noatt ap ew fm; do run $CPU $x; done
health noatt 1e-3 gt
for x in ap ew fm; do health $x 1e-4 lt; done
grep -q "rmin_attract     0.1" $D/ap/run_info.txt 2>/dev/null || grep -rq "rmin_attract" $D/ap || fail "run_info lacks rmin_attract"
# 4. input error
mk bad -1.0 rmin2_attract=-1
if $CPU $D/bad.in > $D/bad.log 2>&1; then fail "rmin2_attract < 0 accepted"; fi

if [ -n "$GPU" ]; then
    mk gsame0 1.0 backend=gpu pair_precision=fp64; mk gsame1 1.0 backend=gpu pair_precision=fp64 rmin2_attract=0.01
    run $GPU gsame0; run $GPU gsame1; same gsame0 gsame1
    for c in "gap64 force_method=allpairs pair_precision=fp64" "gapmx force_method=allpairs pair_precision=mixed" \
             "gew64 force_method=ewald pair_precision=fp64" "gewmx force_method=ewald pair_precision=mixed" \
             "gfmmx force_method=fmm pair_precision=mixed"; do
        set -- $c; nm=$1; shift
        mk $nm -1.0 backend=gpu rmin2_attract=0.01 "$@"
        run $GPU $nm; health $nm 1e-4 lt
    done
fi
echo "PASS: rmin2_attract -- same sign and rmin2_attract = rmin2 unchanged, attractive core used by allpairs/ewald/fmm${GPU:+ (CPU and GPU)}"
