#!/bin/sh
# md-sim-41: species_energy=on splits the potential energy
# by charge masking; u_00 + u_01 + u_11 must equal u_total, and g(r) must be written at gr_steps.
# usage: sh tests/test_species_energy.sh [binary] [base input]
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim}
BASE=${2:-input/params_backend_check_ewald.in}
case "$BIN" in *gpu*) BACKEND="backend=gpu" ;; *) BACKEND="backend=cpu" ;; esac
D=output/_species_energy_test
rm -rf $D && mkdir -p $D
{ sed -e '/^num_steps=/d' -e '/^output_file=/d' -e '/^run_dir=/d' -e '/^backend=/d' $BASE
  echo num_steps=60; echo output_interval=20; echo run_root=$D; echo run_name=se; echo progress_seconds=-1
  echo species_energy=on; echo gr_steps=0,-1; echo gr_rmax=4; echo gr_bins=80; echo $BACKEND; } > $D/se.in
$BIN $D/se.in > $D/log.txt
f=$D/se/seData/species_energy.csv
[ -f $f ] || { echo "FAIL: no species_energy.csv"; exit 1; }
python3 - "$f" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
assert len(rows) == 4, len(rows)
worst = max(abs(float(r["u_00"]) + float(r["u_01"]) + float(r["u_11"]) - float(r["u_total"])) / abs(float(r["u_total"]))
            for r in rows)
print("  max |u_00+u_01+u_11-u_total|/|u_total| = %.2e over %d rows" % (worst, len(rows)))
sys.exit(0 if worst < 1e-9 else 1)
PY
n=$(ls $D/se/seData/gr_step*.dat 2>/dev/null | wc -l)
[ "$n" -eq 2 ] || { echo "FAIL: expected 2 g(r) files, found $n"; exit 1; }
echo "PASS: species_energy splits u_total by charge masking; g(r) written at gr_steps ($BACKEND, $(basename $BASE))"
