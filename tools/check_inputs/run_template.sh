#!/bin/bash
# ------------------------------------------------------------------
#  Unattended run script template.
#  The first command checks THIS script (every input it runs, the
#  checkpoints later runs restart from, disk space, ...) and stops
#  before anything runs if something is wrong.
#     bash tools/check_inputs/run_template.sh      (or copy it to the top folder)
# ------------------------------------------------------------------
set -e                                   # a failed run stops the script
cd "$(dirname "$0")/../.."               # md-sim top folder (adjust if you move this file)
export CUDA_DEVICE_ORDER=PCI_BUS_ID      # md-sim-86: GPU ids as nvidia-smi lists them (CUDA_VISIBLE_DEVICES)

python3 tools/check_inputs/md_check.py "$0" || exit 1

# 1) the u=2 flow relaxation run, then its continuation from the last checkpoint
./md_sim_gpu input/flow_relax/flow_u2.0.in      > log_flow_u2.0.txt 2>&1
./md_sim_gpu input/flow_relax/flow_u2.0_cont.in > log_flow_u2.0_cont.txt 2>&1

# 2) a loop is fine too -- each pass is checked with its own value
# for u in 1.0 0.5 0.1; do
#     ./md_sim_gpu input/flow_relax/flow_u${u}.in > log_flow_u${u}.txt 2>&1
# done
