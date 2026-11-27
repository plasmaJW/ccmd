#!/bin/sh
# md_sim with force_method=fmm (CPU reference backend) against force_method=ewald
# on the same short run (N = 1024, 40 steps): the two solve the same periodic
# problem, so temperatures and energy agree to the FMM accuracy (p = 8, ws = 2:
# relative force error ~1e-7). Also checks that an fmm input with a typo in an
# fmm_* value is refused by the strict parser.
set -e
cd "$(dirname "$0")/.."
mkdir -p output
B=input/params_backend_check_fmm.in
sed -e 's/^num_steps=.*/num_steps=40/' -e 's#^output_file=.*#output_file=output/fmm_md_fmm.csv#' $B > output/_fmm_md_fmm.in
sed -e 's/^num_steps=.*/num_steps=40/' -e 's/^force_method=fmm/force_method=ewald\newald_tol=1e-12/' -e '/^fmm_/d' \
    -e 's#^output_file=.*#output_file=output/fmm_md_ewald.csv#' $B > output/_fmm_md_ewald.in
./md_sim output/_fmm_md_fmm.in   > output/_fmm_md_fmm.log
./md_sim output/_fmm_md_ewald.in > output/_fmm_md_ewald.log
grep -q "FMM (CPU reference): p=8 ws=2" output/_fmm_md_fmm.log || { echo "FAIL: fmm run did not report the FMM setup"; exit 1; }
awk -F, -v TOL=2e-6 '
    NR == FNR { if (FNR > 1) for (c = 1; c <= NF; c++) a[FNR, c] = $c; else for (c = 1; c <= NF; c++) name[c] = $c; ncol = NF; nrow = FNR; next }
    FNR > 1   { for (c = 1; c <= NF; c++) b[FNR, c] = $c }
    END {
        bad = 0
        for (c = 3; c <= ncol; c++) {
            if (name[c] !~ /^(temperature|T_species|energy$)/) continue
            worst = 0
            for (r = 2; r <= nrow; r++) {
                x = a[r, c]; y = b[r, c]; d = x - y; if (d < 0) d = -d
                m = (x < 0 ? -x : x); my = (y < 0 ? -y : y); if (my > m) m = my
                rel = (m > 1e-12) ? d / m : d; if (rel > worst) worst = rel
            }
            if (worst > TOL) bad = 1
            printf "  %-16s fmm vs ewald max rel diff %.3e%s\n", name[c], worst, (worst > TOL) ? "  <-- MISMATCH" : ""
        }
        if (bad) { print "FAIL: force_method=fmm and ewald disagree"; exit 1 }
    }' output/fmm_md_fmm.csv output/fmm_md_ewald.csv
sed -e 's/^fmm_ws=2/fmm_ws=two/' output/_fmm_md_fmm.in > output/_fmm_md_bad.in
if ./md_sim output/_fmm_md_bad.in > /dev/null 2>&1; then echo "FAIL: fmm_ws=two was accepted"; exit 1; fi
rm -f output/_fmm_md_* output/fmm_md_*.csv
echo "PASS: md_sim force_method=fmm (cpu) == force_method=ewald over 40 steps (T, energy), bad fmm_* value refused"
