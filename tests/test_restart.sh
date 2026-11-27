#!/bin/sh
# A straight 200-step run must match a 100-step run + restart from its
# checkpoint for steps 100..200, in every output column except energy_health
# (which a restart measures from its own starting energy, by design).
set -e
cd "$(dirname "$0")/.."
D=output/_restart_test
rm -rf $D && mkdir -p $D
base() { sed -e '/^num_steps=/d' -e '/^output_file=/d' -e '/^start_step=/d' \
             -e '/^init_mode=/d' -e '/^init_file=/d' -e '/^dump_/d' input/params_backend_check.in; echo run_dir=off; }
{ base; echo num_steps=200; echo output_file=$D/straight.csv; echo init_mode=random; } > $D/a.in
{ base; echo num_steps=100; echo output_file=$D/first.csv;    echo init_mode=random;
        echo dump_interval=100; echo dump_dir=$D/dumps; } > $D/b.in
{ base; echo num_steps=100; echo output_file=$D/second.csv;   echo init_mode=file;
        echo init_file=$D/dumps/state_step0000000100.in; echo start_step=100; } > $D/c.in
./md_sim $D/a.in > /dev/null
./md_sim $D/b.in > /dev/null
./md_sim $D/c.in > /dev/null
# straight rows for steps 100..200 vs first.csv's last row + second.csv's rows
# after its first; every column except the last (energy_health)
drop_last() { awk -F, 'BEGIN{OFS=","} {NF=NF-1; print}'; }
drop_last < $D/straight.csv | awk -F, 'NR>1 && $1>=100' > $D/s.txt
{ drop_last < $D/first.csv | tail -1; drop_last < $D/second.csv | awk -F, 'NR>2'; } > $D/r.txt
if cmp -s $D/s.txt $D/r.txt; then
    echo "PASS: restart from a native checkpoint reproduces the straight run exactly"
else
    echo "FAIL: restart diverges from the straight run"; diff $D/s.txt $D/r.txt | head; exit 1
fi
