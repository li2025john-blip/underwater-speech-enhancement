#!/usr/bin/env bash
# whisper_lora_array_das_2k (user 2026-12-03, item 2): waits for the seed repeats, then fairness -> pilot
# (500 utterances, 93 steps, WER on 50 val) -> full run -> val controls. Stops if fairness fails.
set -u
cd "$(dirname "$0")/../.."
source "${VENV:-$HOME/cs230env}/bin/activate"
while tmux has-session -t whisper_lora_seeds 2>/dev/null; do sleep 30; done
S=whisper_lora_array_das_2k
echo "=== fairness $(date)"
python -u scripts/train_whisper_lora.py --section $S --fairness || { echo "FAIRNESS FAILED"; exit 1; }
echo "=== pilot $(date)"
python -u scripts/train_whisper_lora.py --section whisper_lora_array_2k_pilot --train-limit 500 --max-steps 93 \
  --set append_input_root=data/scratch/das/delay_and_sum --set checkpoints=checkpoints/${S}_pilot || exit 1
echo "=== full run $(date)"
python -u scripts/train_whisper_lora.py --section $S || exit 1
echo "=== controls $(date)"
python -u scripts/train_whisper_lora.py --section $S --controls
echo "=== done $(date)"
