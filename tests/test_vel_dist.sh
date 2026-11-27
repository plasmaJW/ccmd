#!/bin/sh
# End-to-end check of tools/vel_dist and its hand-off to md-sim:
#  1. a 200000-particle draw reproduces its targets within 5 noise units;
#  2. a 4000-particle draw loaded into md_sim (init_mode=fortran_dump, 0 steps)
#     gives, in md-sim's own M<l><k>.csv files, exactly the moments vel_dist
#     reported -- the two programs agree on every definition.
set -e
D=output/_vel_dist_test
rm -rf $D && mkdir -p $D

cat > $D/big.in << IN
output=$D/big_vel.csv
seed=11
num_species=1
species0_count=200000
species0_vT=1.0
species0_M02=0.1
species0_M11=0.1,0,0
species0_M20=xx:0.1, yy:-0.05, zz:-0.05
species0_M30=xxx:0.05, xyy:-0.05
IN
./vel_dist $D/big.in > $D/big.log
worst=$(grep "worst |z|" $D/big.log | awk '{print $NF}')
echo "vel_dist N=200000: worst |z| over all checked moments = $worst"
awk -v w="$worst" 'BEGIN{exit !(w < 5.0)}' || { echo "FAIL: vel_dist misses its targets"; exit 1; }

cat > $D/small.in << IN
output=$D/small_vel.csv
seed=5
num_species=2
species0_count=2000
species0_temperature=1.0
species0_M20=xx:0.1, zz:-0.1
species0_M30=xxx:0.05, xyy:-0.05
species1_count=2000
species1_temperature=1.0
species1_M02=0.1
species1_drift=0.5,0,0
IN
./vel_dist $D/small.in > $D/small.log
# positions: anything inside the gamma-mode box L = N^(1/3)
awk 'BEGIN{srand(3); L=4000^(1/3); for(i=1;i<=4000;i++) printf "%d,%25.10E,%25.10E,%25.10E\n", i, L*rand()*0.999, L*rand()*0.999, L*rand()*0.999}' > $D/small_pos.csv
cat > $D/md.in << IN
run_dir=off
output_file=$D/md/timeseries.csv
progress_seconds=-1
run_mode=gamma
coupling_gamma=0.1
num_steps=0
output_interval=1
moments=M02 M11 M20 M30
init_mode=fortran_dump
fortran_pos_file=$D/small_pos.csv
fortran_vel_file=$D/small_vel.csv
num_species=2
species0_count=2000
species1_count=2000
species0_mass=1
species1_mass=1
IN
mkdir -p $D/md
./md_sim $D/md.in > $D/md.log
python3 - "$D" << 'PY'
import sys, re
d = sys.argv[1]
# vel_dist report: "M20   xx   target measured noise z" for targeted moments
rep = {}
sp = None
for line in open(f"{d}/small.log"):
    m = re.match(r"species (\d+):", line)
    if m: sp = int(m.group(1)); continue
    m = re.match(r"\s+M(\d)(\d)\s+(\S+)\s+(\S+)\s+(\S+)", line)
    if m and sp is not None:
        rep[(sp, "M"+m.group(1)+m.group(2), m.group(3))] = float(m.group(5))
worst = 0.0; n = 0
for name in ("M02", "M11", "M20", "M30"):
    rows = open(f"{d}/md/{name}.csv").read().splitlines()
    hdr, val = rows[0].split(","), rows[1].split(",")
    for h, v in zip(hdr[2:], val[2:]):
        if h.startswith("all"): continue
        g, _, comp = h.partition("_")
        key = (int(g[1:]), name, comp if comp else "-")
        if key in rep:
            worst = max(worst, abs(rep[key] - float(v))); n += 1
print(f"md-sim moments vs vel_dist report: {n} components compared, max |diff| = {worst:.2e}")
sys.exit(0 if n >= 10 and worst < 5e-6 else 1)
PY
echo "PASS: vel_dist reproduces its targets and md-sim measures the same moments"
