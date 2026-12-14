#!/bin/sh
# md-sim-79: species_energy in one FP64 pass over the pairs on the GPU (gpu_potential_species) against
# the masked potential calls (MD_SPECIES_PE_MASK=1) and against the CPU run; and the output cost.
#   1. two species (Z 1 and 2, masses 1 and 4) and three species (Z 1, 1, 2), N 1536, 20 steps, a row every
#      5 steps; force_method allpairs and ewald, Coulomb and Yukawa (kappa r0 1), pair_precision fp64 and
#      mixed (the potential stays FP64):
#        one pass == masked calls: every species_energy column, and energy in timeseries.csv, to 2e-10
#        (relative to the largest |u_st| of the row; the trajectory is the same and only the order of the
#        additions differs, ~1e-15; the limit is the 11 printed digits of the CSV columns)
#        GPU fp64 == CPU (masked) to 1e-9
#      and FMM (masked calls; for two species 3 evaluations per row since md-sim-79) == CPU to 1e-9
#   2. the start-of-run line says which path is used; with MD_SPECIES_PE_MASK=1 the masked one
#   3. timing (printed, not checked): N 40960 two species, Yukawa allpairs mixed, 64 steps, a row every
#      16 steps, one pass and masked: the "Outside the steps" line of both
# usage: sh tests/test_species_pe_gpu.sh ./md_sim ./md_sim_gpu      (make gpu-species-pe-test)
set -e
cd "$(dirname "$0")/.."
CPU=${1:-./md_sim}
GPU=${2:-./md_sim_gpu}
D=output/_species_pe_gpu${SLURM_JOB_ID:+_$SLURM_JOB_ID}
rm -rf $D && mkdir -p $D
fail() { echo "FAIL: $*"; exit 1; }
mk() {   # name, nspecies (2|3), N per species, key=value ...
    nm=$1; ns=$2; nper=$3; shift 3
    { echo run_mode=gamma; echo coupling_gamma=1.0; echo dt=0.001; echo rmin2=0.0001
      echo num_steps=${NSTEPS:-20}; echo output_interval=${OUTI:-5}; echo init_mode=random; echo random_seed=4242
      echo num_species=$ns
      echo species0_count=$nper; echo species0_mass=1.0; echo species0_charge=1.0; echo species0_temperature=2.0
      echo species1_count=$nper; echo species1_mass=4.0; echo species1_temperature=1.0
      if [ "$ns" = 3 ]; then echo species1_charge=1.0
          echo species2_count=$nper; echo species2_mass=2.0; echo species2_charge=2.0; echo species2_temperature=1.5
      else echo species1_charge=2.0; fi
      echo species_energy=on; echo moments=none; echo dump_interval=0; echo progress_seconds=-1
      echo run_root=$D; echo run_name=$nm
      for x in "$@"; do echo "$x"; done; } > $D/$nm.in
}
cmp_se() {   # dir a, dir b, limit, label
    python3 - $D/$1/$1Data $D/$2/$2Data $3 "$4" <<'PY' || fail "$4"
import sys, math
a, b, lim, lab = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
def rows(f):
    L = [l.rstrip("\n").split(",") for l in open(f)]
    return L[0], L[1:]
ha, ra = rows(a + "/species_energy.csv"); hb, rb = rows(b + "/species_energy.csv")
assert ha == hb and len(ra) == len(rb) and len(ra) > 0, "species_energy.csv headers/rows differ"
uc = [i for i, h in enumerate(ha) if h.startswith("u_")]
worst = 0.0
for x, y in zip(ra, rb):
    assert x[0] == y[0]
    sc = max(abs(float(x[i])) for i in uc)
    for i in uc + [ha.index("e_total")]:
        worst = max(worst, abs(float(x[i]) - float(y[i])) / sc)
ta = [l.split(",") for l in open(a + "/timeseries.csv")][1:]
tb = [l.split(",") for l in open(b + "/timeseries.csv")][1:]
h = [l.strip() for l in open(a + "/timeseries.csv").readline().split(",")]
ie = h.index("energy")
we = max(abs(float(x[ie]) - float(y[ie])) / max(abs(float(x[ie])), 1e-300) for x, y in zip(ta, tb) if x[ie] != "nan")
assert worst < lim and we < lim, "%s: species_energy %.2e, energy %.2e (limit %.0e)" % (lab, worst, we, lim)
print("    %-44s u_st %.1e, energy %.1e (limit %.0e)" % (lab, worst, we, lim))
PY
}
note() { grep -q "species_energy: one FP64 pass" $D/log_$1.txt; }

for ns in 2 3; do
  for fm in allpairs ewald; do
    for yk in 0 1; do
      base=s${ns}_${fm}_y${yk}
      ex="force_method=$fm"; [ $yk = 1 ] && ex="$ex yukawa_kappa=1.0"
      mk c_$base $ns 512 backend=cpu $ex
      $CPU $D/c_$base.in > $D/log_c_$base.txt 2>&1 || { tail -n 5 $D/log_c_$base.txt; fail "CPU $base"; }
      for pp in fp64 mixed; do
        nm=g_${base}_$pp
        mk $nm $ns 512 backend=gpu pair_precision=$pp $ex
        $GPU $D/$nm.in > $D/log_$nm.txt 2>&1 || { tail -n 5 $D/log_$nm.txt; fail "GPU $nm"; }
        note $nm || fail "$nm: no one-pass line: $(grep species_energy: $D/log_$nm.txt)"
        mk m_${base}_$pp $ns 512 backend=gpu pair_precision=$pp $ex
        MD_SPECIES_PE_MASK=1 $GPU $D/m_${base}_$pp.in > $D/log_m_${base}_$pp.txt 2>&1 || fail "GPU masked $base $pp"
        note m_${base}_$pp && fail "MD_SPECIES_PE_MASK=1 still one pass ($base $pp)"
        cmp_se $nm m_${base}_$pp 2e-10 "one pass == masked ($ns sp, $fm, yukawa $yk, $pp)"
      done
      cmp_se g_${base}_fp64 c_$base 1e-9 "GPU fp64 one pass == CPU ($ns sp, $fm, yukawa $yk)"
    done
  done
  mk c_s${ns}_fmm $ns 512 backend=cpu force_method=fmm fmm_level=1
  $CPU $D/c_s${ns}_fmm.in > $D/log_c_s${ns}_fmm.txt 2>&1 || fail "CPU fmm $ns"
  mk g_s${ns}_fmm $ns 512 backend=gpu force_method=fmm pair_precision=fp64 fmm_level=1
  $GPU $D/g_s${ns}_fmm.in > $D/log_g_s${ns}_fmm.txt 2>&1 || fail "GPU fmm $ns"
  grep -q "species_energy: $([ $ns = 2 ] && echo 3 || echo 7) FP64 potential evaluations" $D/log_g_s${ns}_fmm.txt \
      || fail "fmm $ns: $(grep species_energy: $D/log_g_s${ns}_fmm.txt)"
  cmp_se g_s${ns}_fmm c_s${ns}_fmm 1e-9 "GPU FMM (masked) == CPU FMM ($ns sp)"
done

echo "  timing (N 40960, two species, Yukawa allpairs mixed, 64 steps, a row every 16):"
for how in one mask; do
  NSTEPS=64 OUTI=16 mk t_$how 2 20480 backend=gpu pair_precision=mixed force_method=allpairs yukawa_kappa=0.645
  if [ $how = mask ]; then MD_SPECIES_PE_MASK=1 $GPU $D/t_$how.in > $D/log_t_$how.txt 2>&1 || fail "timing $how"
  else $GPU $D/t_$how.in > $D/log_t_$how.txt 2>&1 || fail "timing $how"; fi
  echo "    $how: $(grep '^Stepping only' $D/log_t_$how.txt)"
  echo "    $how: $(grep '^Outside the steps' $D/log_t_$how.txt)"
done
cmp_se t_one t_mask 2e-10 "timing runs: one pass == masked"
echo "PASS: species_energy one pass on the GPU == masked calls (2e-10, the printed digits) == CPU (1e-9); allpairs/ewald, Coulomb/Yukawa, 2 and 3 species; FMM masked"
