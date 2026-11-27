#!/bin/sh
# Runs input/params_backend_check.in (or the input given as $1) through ./md_sim (backend=cpu) and
# ./md_sim_gpu (backend=gpu) and compares every numeric column of the two
# output CSVs.
#
# What agreement to expect: the two backends use the same force math
# (force_core.h) and the same integrator (velocity Verlet; the GPU uses its
# kick-drift-kick form), so they differ only in floating-point summation
# order. Over 200 short steps that roundoff has not had time to grow, so the
# CSVs should agree to many significant figures. A real bug -- wrong
# indexing, a missed transfer, a stale force -- shows up as a large
# relative difference immediately.
set -e
cd "$(dirname "$0")/.."

IN=${1:-input/params_backend_check.in}
mkdir -p output
sed -e 's/^backend=.*/backend=cpu/' -e 's#^output_file=.*#output_file=output/backend_cpu.csv#' $IN > output/_cpu.in
sed -e 's/^backend=.*/backend=gpu/' -e 's#^output_file=.*#output_file=output/backend_gpu.csv#' $IN > output/_gpu.in

./md_sim     output/_cpu.in
./md_sim_gpu output/_gpu.in

# Compare column by column. For each column report the largest relative
# difference |a-b| / max(|a|,|b|, 1e-12). Columns: step,time,temperature,
# flux_x,flux_y,flux_z,T_species0..,energy,energy_health
awk -F, -v TOL=1e-7 '
    NR == FNR { if (FNR > 1) for (c = 1; c <= NF; c++) a[FNR, c] = $c; else for (c = 1; c <= NF; c++) name[c] = $c; ncol = NF; nrow = FNR; next }
    FNR > 1   { for (c = 1; c <= NF; c++) b[FNR, c] = $c }
    END {
        bad = 0
        for (c = 3; c <= ncol; c++) {
            worst = 0
            for (r = 2; r <= nrow; r++) {
                x = a[r, c]; y = b[r, c]
                d = x - y; if (d < 0) d = -d
                m = (x < 0 ? -x : x); my = (y < 0 ? -y : y); if (my > m) m = my
                # flux is ~0 by momentum conservation, so judge it absolutely
                if (name[c] ~ /^flux/) rel = d; else rel = (m > 1e-12) ? d / m : d
                if (rel > worst) worst = rel
            }
            flag = (worst > TOL) ? "  <-- MISMATCH" : ""
            if (worst > TOL) bad = 1
            printf "  %-16s max diff %.3e%s\n", name[c], worst, flag
        }
        if (bad) { print "\nFAIL: cpu and gpu backends disagree beyond roundoff"; exit 1 }
        print "\nPASS: cpu and gpu backends agree to roundoff over the comparison window"
    }' output/backend_cpu.csv output/backend_gpu.csv
