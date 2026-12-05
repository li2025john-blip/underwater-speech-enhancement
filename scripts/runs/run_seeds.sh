#!/usr/bin/env bash
# Seed repeats (user 2026-12-03): whisper_lora_enc_2k, whisper_lora_array_2k, whisper_lora_enc_das_2k with
# seeds 231 (_s2) and 232 (_s3); everything else identical (seed 230 = the original runs). Waits for the
# whisper_lora_enc_das_2k tmux session to end first. Array runs also get the val controls.
set -u
cd "$(dirname "$0")/../.."
source "${VENV:-$HOME/cs230env}/bin/activate"
while tmux has-session -t whisper_lora_enc_das_2k 2>/dev/null; do sleep 30; done
for s in 2 3; do
  seed=$((229 + s))          # _s2 -> 231, _s3 -> 232 (230 = the original runs)
  for sec in whisper_lora_enc_2k whisper_lora_array_2k whisper_lora_enc_das_2k; do
    ck=checkpoints/${sec}_s${s}
    echo "=== $sec seed $seed -> $ck  $(date)"
    python -u scripts/train_whisper_lora.py --section $sec --set seed=$seed --set checkpoints=$ck || echo "FAILED $sec s$s"
    if [ "$sec" = whisper_lora_array_2k ]; then
      python -u scripts/train_whisper_lora.py --section $sec --set seed=$seed --set checkpoints=$ck --controls || echo "FAILED controls $sec s$s"
    fi
  done
done
echo "=== all seed runs done $(date)"
