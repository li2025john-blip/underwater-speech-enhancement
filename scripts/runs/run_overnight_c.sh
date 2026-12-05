#!/usr/bin/env bash
# Overnight queue part C (user 2026-12-04; replaces item 6): whisper_lora_cbf_2k after part B.
# fairness (exact identities; WER vs delay_and_sum reported) -> pilot -> full -> controls. No start after 06:45 PT.
set -u
cd "$(dirname "$0")/../.."
source "${VENV:-$HOME/cs230env}/bin/activate"
source scripts/runs/overnight_lib.sh
while tmux has-session -t overnight_b 2>/dev/null; do sleep 30; done
S=whisper_lora_cbf_2k
late && { echo "=== past 06:45, not starting $S"; exit 0; }
echo "=== $S fairness $(date)"
python -u $T --section $S --fairness || { echo "FAIRNESS FAILED $S"; exit 1; }
late && { echo "=== past 06:45, not starting $S pilot"; exit 0; }
echo "=== $S pilot $(date)"
train_retry --section ${S}_pilot --train-limit 500 --max-steps 93 || { echo "PILOT FAILED $S"; exit 1; }
late && { echo "=== past 06:45, not starting $S full run"; exit 0; }
echo "=== $S full run $(date)"
train_retry --section $S || { echo "FULL FAILED $S"; exit 1; }
echo "=== $S controls $(date)"
python -u $T --section $S --controls || echo "CONTROLS FAILED $S"
echo "=== part C done $(date)"
