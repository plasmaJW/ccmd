#!/bin/sh
# md-sim-55/58: one run over several GPUs, replicated data (docs/MULTI_GPU.txt): stage A all-pairs
# (md-sim-55), stage B1 FMM (md-sim-58). gpu_count=G must give EXACTLY the single-GPU run: every value
# is computed by the same function in the same order whichever GPU computes it.
#  1. all-pairs fp64, all-pairs mixed, explicit images: timeseries.csv, moment files and the final
#     state file of gpu_count=G are byte-identical to gpu_count=1
#  2. N not a multiple of the block size, and a small block size (ranges end inside a block)
#  3. a chain of gpu_count=G segments (stop every 37 steps) == the straight gpu_count=1 run;
#     run_info.txt records gpu_count_used
#  4. gpu_count=G with force_method=ewald, and with backend=cpu: input error
#  6. FMM (md-sim-58): fp64 and mixed at a small-box level (2) and a normal level (3), big leaves
#     (level 1; md-sim-61 P2P target split), with
#     species_energy and stress, a chain on G GPUs == the straight run on one, the level tune on G GPUs
#  5. more GPUs than visible: md_sim stops with a message
# usage: [G=2] sh tests/test_multi_gpu.sh [binary]      (make gpu-multi-test)
# With fewer than G visible GPUs the test prints SKIP and exits 0.
set -e
cd "$(dirname "$0")/.."
BIN=${1:-./md_sim_gpu}
G=${G:-2}
D=output/_multi_gpu_test
rm -rf $D && mkdir -p $D
fail() { echo "FAIL: $*"; exit 1; }
ngpu=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then ngpu=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .); fi
if [ "${ngpu:-0}" -lt "$G" ]; then
    echo "SKIP: multi-GPU test needs $G visible GPUs (found ${ngpu:-0})"; exit 0
fi
base() { sed -e '/^num_steps=/d' -e '/^output_file=/d' -e '/^run_dir=/d' -e '/^output_interval=/d' -e '/^backend=/d' \
             -e '/^force_method=/d' -e '/^pair_precision=/d' input/params_backend_check.in
         echo output_interval=10; echo moment_interval=20; echo moments=M02 M11 M20
         echo species0_drift=0.3,0,0; echo species1_drift=-0.3,0,0
         echo run_root=$D; echo dump_interval=0; echo progress_seconds=-1; echo backend=gpu; }
same() {   # run a, run b, label
    for f in timeseries.csv M02.csv M11.csv M20.csv moments_ref.csv; do
        cmp -s $D/$1/${1}Data/$f $D/$2/${2}Data/$f || { diff $D/$1/${1}Data/$f $D/$2/${2}Data/$f | head -4; fail "$3: $f differs (gpu_count=1 vs $G)"; }
    done
    fa=$(ls $D/$1/dump/state_step*.in | sort | tail -1); fb=$(ls $D/$2/dump/state_step*.in | sort | tail -1)
    cmp -s "$fa" "$fb" || fail "$3: final state differs (gpu_count=1 vs $G)"
}
mk() {     # file, key=value ...: base input with these keys replaced or added
    out=$1; shift
    base > $out.tmp
    for l in "$@"; do k=${l%%=*}; sed -i "/^$k=/d" $out.tmp; echo "$l" >> $out.tmp; done
    mv $out.tmp $out
}
pair() {   # name, key=value ...: runs name_1 (gpu_count=1) and name_G
    nm=$1; shift
    mk $D/${nm}_1.in "$@" run_name=${nm}_1 gpu_count=1
    mk $D/${nm}_G.in "$@" run_name=${nm}_G gpu_count=$G
    $BIN $D/${nm}_1.in > $D/log_${nm}_1.txt || { tail -5 $D/log_${nm}_1.txt; fail "$nm: gpu_count=1 run"; }
    $BIN $D/${nm}_G.in > $D/log_${nm}_G.txt || { tail -5 $D/log_${nm}_G.txt; fail "$nm: gpu_count=$G run"; }
    grep -q "^Multi-GPU: $G GPUs" $D/log_${nm}_G.txt || fail "$nm: the gpu_count=$G run did not report $G GPUs"
    same ${nm}_1 ${nm}_G "$nm"
}

# ---- 1. the three all-pairs kernels ---------------------------------------------------------------
pair ap64 force_method=allpairs num_steps=300
pair apmx force_method=allpairs pair_precision=mixed num_steps=300
pair img  force_method=images rmax_box=1.5 num_steps=60
echo "  all-pairs fp64, all-pairs mixed, images: gpu_count=$G == gpu_count=1 (CSVs and final state, byte for byte)"
grep "^  GPU [0-9]*:" $D/log_ap64_G.txt | sed 's/^/  /'

# ---- 2. ragged sizes -------------------------------------------------------------------------------
pair rag  force_method=allpairs pair_precision=mixed num_steps=100 species0_count=777 species1_count=1000 gpu_block_size=64
echo "  N = 1777, block 64 (last block partly filled): identical"

# ---- 3. chain on G GPUs == straight on one ----------------------------------------------------------
mk $D/chain.in force_method=allpairs pair_precision=mixed num_steps=300 run_name=chain gpu_count=$G
set +e
MD_TEST_STOP_EVERY=37 $BIN $D/chain.in > $D/log_chain_1.txt; rc=$?
n=1
while [ $rc -eq 3 ]; do
    n=$((n+1))
    MD_TEST_STOP_EVERY=37 $BIN $D/chain/chainData/restart.in > $D/log_chain_$n.txt; rc=$?
    [ $n -gt 50 ] && break
done
set -e
[ $rc -eq 0 ] || fail "chain did not finish (rc=$rc) after $n segments"
grep -q "^gpu_count=$G" $D/chain/chainData/restart.in || fail "restart.in does not carry gpu_count=$G"
grep -q "^gpu_count_used *$G" $D/chain/chainData/run_info.txt || fail "run_info.txt does not record gpu_count_used $G"
same apmx_1 chain "chain"
echo "  chain of $n segments on $G GPUs == straight run on one GPU; run_info.txt records gpu_count_used"

# ---- 4. input errors --------------------------------------------------------------------------------
for fm in ewald; do
    mk $D/bad_$fm.in force_method=$fm num_steps=5 run_name=bad_$fm gpu_count=$G
    if $BIN $D/bad_$fm.in > $D/log_bad_$fm.txt 2>&1; then fail "gpu_count=$G with force_method=$fm was accepted"; fi
    grep -q "gpu_count > 1 needs force_method=fmm, allpairs or images" $D/log_bad_$fm.txt || fail "no message for gpu_count=$G with $fm"
done
mk $D/bad_cpu.in backend=cpu force_method=allpairs num_steps=5 run_name=bad_cpu gpu_count=$G
if $BIN $D/bad_cpu.in > $D/log_bad_cpu.txt 2>&1; then fail "gpu_count=$G with backend=cpu was accepted"; fi
grep -q "needs backend=gpu" $D/log_bad_cpu.txt || fail "no message for gpu_count=$G with backend=cpu"
echo "  gpu_count=$G with ewald, backend=cpu: input error"

# ---- 5. more GPUs than visible ------------------------------------------------------------------------
if [ "$ngpu" -lt 8 ]; then
    mk $D/many.in force_method=allpairs num_steps=5 run_name=many gpu_count=$((ngpu + 1))
    if $BIN $D/many.in > $D/log_many.txt 2>&1; then fail "gpu_count=$((ngpu + 1)) on $ngpu GPUs was accepted"; fi
    grep -q "but only $ngpu GPU" $D/log_many.txt || { tail -3 $D/log_many.txt; fail "no message for gpu_count > visible GPUs"; }
    echo "  gpu_count=$((ngpu + 1)) on $ngpu GPUs: stops with a message"
fi

# ---- 6. FMM over G GPUs (md-sim-58, stage B1) ----------------------------------------------------------
FM="force_method=fmm fmm_p=8 fmm_ws=2"
pair fm2d $FM fmm_level=2 num_steps=120
pair fm2m $FM fmm_level=2 pair_precision=mixed num_steps=120
pair fm3m $FM fmm_level=3 pair_precision=mixed num_steps=80 species0_count=2048 species1_count=2048
echo "  FMM fp64 level 2, mixed level 2 (small box), mixed level 3 (N 4096): gpu_count=$G == gpu_count=1"
# md-sim-61: big leaves (level 1, 512 particles = 4 target tiles per leaf): the P2P target split R is
# chosen per GPU (it differs between 1 and G GPUs) and must not change anything; R forced to 1 likewise
pair fm1m $FM fmm_level=1 pair_precision=mixed num_steps=40 species0_count=2048 species1_count=2048
mk $D/fm1r.in $FM fmm_level=1 pair_precision=mixed num_steps=40 species0_count=2048 species1_count=2048 run_name=fm1r gpu_count=1
MD_FMM_P2P_TSPLIT=1 $BIN $D/fm1r.in > $D/log_fm1r.txt || { tail -5 $D/log_fm1r.txt; fail "FMM with P2P target split forced to 1"; }
same fm1m_G fm1r "FMM P2P target split (G GPUs, automatic R) vs (1 GPU, R = 1)"
echo "  FMM level 1 (512 particles per leaf): automatic P2P target split on 1 and $G GPUs == R forced to 1"
grep "^GPU FMM" $D/log_fm3m_G.txt | head -1 | sed 's/^/    /'
pair fmdg $FM fmm_level=3 pair_precision=mixed num_steps=60 species0_count=2048 species1_count=2048 \
     output_interval=3 species_energy=on stress=on
for f in species_energy.csv stress.csv; do
    cmp -s $D/fmdg_1/fmdg_1Data/$f $D/fmdg_G/fmdg_GData/$f || { diff $D/fmdg_1/fmdg_1Data/$f $D/fmdg_G/fmdg_GData/$f | head -4; fail "FMM: $f differs (gpu_count=1 vs $G)"; }
done
echo "  FMM mixed with species_energy (charge-masked potentials) and stress, output every 3 steps: identical"
mk $D/fchain.in $FM fmm_level=2 pair_precision=mixed num_steps=120 run_name=fchain gpu_count=$G
set +e
MD_TEST_STOP_EVERY=37 $BIN $D/fchain.in > $D/log_fchain_1.txt; rc=$?
n=1
while [ $rc -eq 3 ]; do
    n=$((n+1))
    MD_TEST_STOP_EVERY=37 $BIN $D/fchain/fchainData/restart.in > $D/log_fchain_$n.txt; rc=$?
    [ $n -gt 50 ] && break
done
set -e
[ $rc -eq 0 ] || fail "FMM chain did not finish (rc=$rc) after $n segments"
same fm2m_1 fchain "FMM chain"
echo "  FMM chain of $n segments on $G GPUs == straight run on one GPU"
mk $D/ftune.in $FM pair_precision=mixed num_steps=10 run_name=ftune gpu_count=$G fmm_level_select=tune species0_count=2048 species1_count=2048
sed -i '/^fmm_level=/d' $D/ftune.in
$BIN $D/ftune.in > $D/log_ftune.txt || { tail -5 $D/log_ftune.txt; fail "FMM level tune on $G GPUs"; }
grep -q "FMM leaf level by timing" $D/log_ftune.txt || fail "FMM level tune on $G GPUs did not run"
echo "  FMM level tune on $G GPUs: $(grep -c '^  level' $D/log_ftune.txt) levels timed, ran"
echo "PASS: multi-GPU (replicated data): gpu_count=$G == gpu_count=1 exactly (all-pairs fp64/mixed/images, ragged N, chain; FMM fp64/mixed, small box, diagnostics, chain, tune), input checks"
