#!/usr/bin/env bash
# Overnight queue part A (user 2026-12-04): after run_dasanchor.sh (dasanchor + cascade_m4a seeds) ends:
# cascade_m4a seeds: fairness (seed-independent: adapter disabled / zero-B fresh adapter) + reload checks;
# then whisper_lora_das_2k: fairness -> full run -> reload check. No new training run after 06:45 PT.
set -u
cd "$(dirname "$0")/../.."
source "${VENV:-$HOME/cs230env}/bin/activate"
source scripts/runs/overnight_lib.sh
while tmux has-session -t whisper_lora_dasanchor 2>/dev/null; do sleep 30; done
C=whisper_lora_cascade_m4a_2k
echo "=== $C fairness (laptop) $(date)"
python -u $T --section $C --fairness --set checkpoints=checkpoints/${C}_s2 && cp checkpoints/${C}_s2/fairness.json checkpoints/${C}_s3/fairness.json || echo "FAIRNESS FAILED $C"
for s in 2 3; do
  echo "=== $C s$s reload check $(date)"
  python -u $T --section $C --set seed=$((229 + s)) --set checkpoints=checkpoints/${C}_s$s --reload-check || echo "RELOAD FAILED $C s$s"
done
D=whisper_lora_das_2k
echo "=== $D fairness $(date)"
python -u $T --section $D --fairness || { echo "FAIRNESS FAILED $D"; exit 1; }
late && { echo "=== past 06:45, not starting $D"; exit 0; }
echo "=== $D full run $(date)"
train_retry --section $D || { echo "FULL FAILED $D"; exit 1; }
echo "=== $D reload check $(date)"
python -u $T --section $D --reload-check || echo "RELOAD FAILED $D"
echo "=== part A done $(date)"
