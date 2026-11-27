#!/bin/sh
# md-sim-71: Yukawa runs (docs/YUKAWA.txt). 1024 particles, two species, yukawa_kappa=1 (kappa r0).
#   CPU: all-pairs and Ewald conserve the energy (|energy_health - 1| < 1e-6 over 200 steps), the
#        species_energy decomposition adds up to the timeseries energy (e_total N / 2 = energy, background
#        included), restart.in carries yukawa_kappa (a chain == the straight run)
#   input errors: fmm, images, stress=on, yukawa_kappa < 0
#   GPU (second argument, md_sim_gpu): all-pairs fp64 / mixed and Ewald fp64 / mixed against the CPU run of
#        the same input: energy rows (fp64 1e-9, mixed 1e-6 relative) over the first 60 steps, and
#        GPU energy conservation over 200 steps
#   GPU_COUNT=2 (environment): also all-pairs fp64 / mixed with gpu_count=2 against the CPU
# usage: [GPU_COUNT=2] sh tests/test_yukawa_run.sh [./md_sim] [./md_sim_gpu]
set -e
cd "$(dirname "$0")/.."
CPU=${1:-./md_sim}
GPU=$2
D=output/_yukawa_run${SLURM_JOB_ID:+_$SLURM_JOB_ID}
rm -rf $D && mkdir -p $D
fail() { echo "FAIL: $*"; exit 1; }
mk() {   # name, key=value ...
    nm=$1; shift
    { grep -v -e "^output_file" -e "^run_dir" -e "^backend" -e "^num_steps" input/params_backend_check.in
      echo yukawa_kappa=1.0; echo run_root=$D; echo run_name=$nm; echo species_energy=on
      echo progress_seconds=-1; echo dump_interval=0; echo num_steps=${NSTEPS:-200}
      for x in "$@"; do echo "$x"; done; } > $D/$nm.in
}
check_run() {   # name, max |health - 1|
    python3 - $D/$1/$1Data $2 <<'PY' || fail "$1"
import sys
d, lim = sys.argv[1], float(sys.argv[2])
rows = [l.rstrip("\n").split(",") for l in open(d + "/timeseries.csv")][1:]
h = max(abs(float(r[-1]) - 1.0) for r in rows)
se = {l.split(",")[0]: l.split(",") for l in list(open(d + "/species_energy.csv"))[1:]}
n = 1024
worst = 0.0
for r in rows:
    if r[0] in se:
        e = float(r[-2]); et = float(se[r[0]][8]) * n / 2.0
        worst = max(worst, abs(e - et) / abs(e))
assert h < lim, "energy drift max |health - 1| = %.2e > %.0e" % (h, lim)
assert worst < 1e-9, "species_energy e_total N/2 != energy (%.2e)" % worst
print("    max |energy_health - 1| = %.1e, species_energy e_total N/2 == energy (%.0e)" % (h, worst))
PY
}
mk ca backend=cpu
$CPU $D/ca.in > $D/log_ca.txt || { tail -n 5 $D/log_ca.txt; fail "CPU all-pairs run"; }
grep -q "^Yukawa pair: kappa r0 = 1 " $D/log_ca.txt || fail "no Yukawa line in the log"
echo "  CPU all-pairs (minimum image), yukawa_kappa=1:"; check_run ca 1e-6
mk ce backend=cpu force_method=ewald
$CPU $D/ce.in > $D/log_ce.txt || { tail -n 5 $D/log_ce.txt; fail "CPU Ewald run"; }
grep -q "Ewald for the Yukawa pair" $D/log_ce.txt || fail "no Yukawa Ewald line"
echo "  CPU Ewald:"; check_run ce 1e-6
# chain through restart.in (stops at 70, 140)
NSTEPS=200 mk ch backend=cpu
set +e
MD_TEST_STOP_EVERY=70 $CPU $D/ch.in > $D/log_ch1.txt; rc=$?; k=1
while [ $rc -eq 3 ] && [ $k -lt 10 ]; do k=$((k+1)); MD_TEST_STOP_EVERY=70 $CPU $D/ch/chData/restart.in > $D/log_ch$k.txt; rc=$?; done
set -e
[ $rc -eq 0 ] || fail "Yukawa chain rc=$rc"
cmp -s $D/ca/caData/timeseries.csv $D/ch/chData/timeseries.csv || fail "Yukawa chain != straight run (timeseries.csv)"
grep -q "^yukawa_kappa *= *1" $D/ch/chData/restart.in 2>/dev/null || grep -q "yukawa_kappa=1" $D/ch/chData/restart.in || fail "restart.in lost yukawa_kappa"
echo "  chain of $k segments through restart.in == straight run"
for bad in "force_method=fmm" "force_method=images rmax_box=0.4" "force_method=ewald stress=on" "yukawa_kappa=-1"; do
    mk bad backend=cpu $bad
    if $CPU $D/bad.in > $D/log_bad.txt 2>&1; then fail "accepted: yukawa with $bad"; fi
done
echo "  refused: fmm, images, stress=on, yukawa_kappa < 0"
if [ -n "$GPU" ]; then
    NSTEPS=60 mk c60 backend=cpu
    NSTEPS=60 mk c60e backend=cpu force_method=ewald
    $CPU $D/c60.in > /dev/null; $CPU $D/c60e.in > /dev/null
    CASES='"g1 c60 pair_precision=fp64 1e-9" "g2 c60 pair_precision=mixed 1e-6" "g3 c60e force_method=ewald 1e-9" "g4 c60e force_method=ewald 1e-6 pair_precision=mixed"'
    if [ "${GPU_COUNT:-1}" -gt 1 ]; then   # all-pairs over several GPUs (replicated data; Ewald is one GPU only)
        CASES="$CASES \"g5 c60 pair_precision=fp64 gpu_count=$GPU_COUNT 1e-9\" \"g6 c60 pair_precision=mixed gpu_count=$GPU_COUNT 1e-6\""
    fi
    eval "set -- $CASES"
    for v in "$@"; do
        set -- $v
        nm=$1; ref=$2; shift 2
        lim=""; extra=""
        for x in "$@"; do case $x in 1e-*) lim=$x ;; *) extra="$extra $x" ;; esac; done
        NSTEPS=60 mk $nm backend=gpu $extra
        $GPU $D/$nm.in > $D/log_$nm.txt || { tail -n 5 $D/log_$nm.txt; fail "GPU $nm"; }
        python3 - $D/$ref/${ref}Data/timeseries.csv $D/$nm/${nm}Data/timeseries.csv $lim <<'PY' || fail "GPU $nm vs CPU"
import sys
a = [l.split(",") for l in list(open(sys.argv[1]))[1:]]; b = [l.split(",") for l in list(open(sys.argv[2]))[1:]]
lim = float(sys.argv[3]); w = max(abs(float(x[-2]) - float(y[-2])) / abs(float(x[-2])) for x, y in zip(a, b))
assert len(a) == len(b) and w < lim, "energy rows differ by %.2e (limit %.0e)" % (w, lim)
print("    GPU %s: energy rows vs CPU %.1e (limit %.0e)" % (sys.argv[2].split("/")[-3], w, lim))
PY
    done
    mk gl backend=gpu pair_precision=mixed force_method=ewald
    $GPU $D/gl.in > $D/log_gl.txt || fail "GPU 200-step run"
    echo "  GPU Ewald mixed, 200 steps:"; check_run gl 1e-6
fi
echo "PASS: Yukawa runs (CPU all-pairs and Ewald${GPU:+, GPU fp64/mixed}): energy conserved, species_energy adds up, chain, input checks"
