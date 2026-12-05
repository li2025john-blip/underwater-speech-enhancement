#!/usr/bin/env bash
# Post-freeze (user 2026-12-04 ~11:40): seeds 231/232 of whisper_lora_array_v2_2k (_s2/_s3), identical except the seed.
# The configured training_cutoff (2026-12-04 07:45) is overridden on the command line only, as the user requested this run.
set -u
cd "$(dirname "$0")/../.."
source "${VENV:-$HOME/cs230env}/bin/activate"
source scripts/runs/overnight_lib.sh
S=whisper_lora_array_v2_2k
for s in 2 3; do
  seed=$((229 + s))
  echo "=== $S seed $seed -> checkpoints/${S}_s$s  $(date)"
  A="--section $S --set seed=$seed --set checkpoints=checkpoints/${S}_s$s --set training_cutoff=\"2026-12-05 23:59\""
  eval train_retry $A || { echo "FAILED $S s$s"; continue; }
  eval python -u $T $A --controls || echo "CONTROLS FAILED $S s$s"
done
echo "=== all done $(date)"
