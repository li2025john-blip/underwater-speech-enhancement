#!/usr/bin/env bash
# (user 2026-12-03/04) whisper_lora_array_dasanchor_2k: fairness -> pilot (500 utt, 93 steps, WER on 50 val) -> full
# run -> val controls -> seeds 231/232 (_s2/_s3, with controls); then whisper_lora_cascade_m4a_2k seeds 231/232
# (identical to the AWS run except the seed; inputs data/scratch/m4a rsynced from AWS). Stops if fairness fails.
set -u
cd "$(dirname "$0")/../.."
source "${VENV:-$HOME/cs230env}/bin/activate"
S=whisper_lora_array_dasanchor_2k
T=scripts/train_whisper_lora.py
if [ "${RESUME_FULL:-0}" != 1 ]; then     # RESUME_FULL=1: fairness and pilot already passed; train() resumes latest.pt
  echo "=== fairness $(date)"
  python -u $T --section $S --fairness || { echo "FAIRNESS FAILED"; exit 1; }
  echo "=== pilot $(date)"
  python -u $T --section ${S}_pilot --train-limit 500 --max-steps 93 || { echo "PILOT FAILED"; exit 1; }
fi
echo "=== full run $(date)"
python -u $T --section $S || { echo "FULL FAILED"; exit 1; }
echo "=== controls $(date)"
python -u $T --section $S --controls || echo "CONTROLS FAILED"
for s in 2 3; do
  seed=$((229 + s))
  echo "=== $S seed $seed -> checkpoints/${S}_s$s  $(date)"
  python -u $T --section $S --set seed=$seed --set checkpoints=checkpoints/${S}_s$s || { echo "FAILED $S s$s"; continue; }
  python -u $T --section $S --set seed=$seed --set checkpoints=checkpoints/${S}_s$s --controls || echo "CONTROLS FAILED $S s$s"
done
C=whisper_lora_cascade_m4a_2k
for s in 2 3; do
  seed=$((229 + s))
  echo "=== $C seed $seed -> checkpoints/${C}_s$s  $(date)"
  python -u $T --section $C --set seed=$seed --set checkpoints=checkpoints/${C}_s$s || echo "FAILED $C s$s"
done
echo "=== all done $(date)"
