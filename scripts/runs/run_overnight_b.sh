#!/usr/bin/env bash
# Overnight queue part B (user 2026-12-04), after part A:
#  4. whisper_lora_array_v2_2k: fairness -> pilot (+ gate/selection stats) -> full -> controls (+ stats by SNR)
#  5. fusion branch (user's rule): v2 "works" iff best val WER <= dasanchor's 20.61% - 1.0 point AND
#     (hydrophones 1-3 -> delay_and_sum copies) raises it by >= 0.8 points -> whisper_lora_fusion_v2_2k, else
#     whisper_lora_fusion_2k; fairness -> pilot -> full -> controls
#  (item 6, whisper_lora_enc_das_v2, was replaced by whisper_lora_cbf_2k: user 2026-12-04 ~00:55; run_overnight_c.sh)
# No new training run after 06:45 PT; failed runs resume from latest.pt (overnight_lib.sh).
set -u
cd "$(dirname "$0")/../.."
source "${VENV:-$HOME/cs230env}/bin/activate"
source scripts/runs/overnight_lib.sh
while tmux has-session -t overnight_a 2>/dev/null; do sleep 30; done

pipeline() {   # section: fairness -> pilot -> pilot stats (v2) -> full -> controls
  local S=$1 v2=$2
  echo "=== $S fairness $(date)"
  python -u $T --section $S --fairness || { echo "FAIRNESS FAILED $S"; return 1; }
  late && { echo "=== past 06:45, not starting $S pilot"; return 1; }
  echo "=== $S pilot $(date)"
  train_retry --section ${S}_pilot --train-limit 500 --max-steps 93 || { echo "PILOT FAILED $S"; return 1; }
  [ "$v2" = 1 ] && { echo "=== $S pilot frontend stats (init: gate 0, weights 0.2 each)"; python -u $T --section ${S}_pilot --frontend-stats; }
  late && { echo "=== past 06:45, not starting $S full run"; return 1; }
  echo "=== $S full run $(date)"
  train_retry --section $S || { echo "FULL FAILED $S"; return 1; }
  echo "=== $S controls $(date)"
  python -u $T --section $S --controls || echo "CONTROLS FAILED $S"
}

pipeline whisper_lora_array_v2_2k 1
F=$(python - <<'PY'
import json
try:
    c = json.load(open("checkpoints/whisper_lora_array_v2_2k/controls.json"))
except FileNotFoundError:
    print("whisper_lora_fusion_2k"); raise SystemExit
best, das123 = c["normal"], c["copy_4_to_123"]
i = 0.20609657404909631 - best >= 0.010 - 1e-9
ii = das123 - best >= 0.008 - 1e-9
d = {"v2_best": best, "v2_das123": das123, "dasanchor_s230": 0.20609657404909631, "cond_i": i, "cond_ii": ii,
     "branch": "whisper_lora_fusion_v2_2k" if i and ii else "whisper_lora_fusion_2k"}
json.dump(d, open("logs/fusion_branch.json", "w"), indent=2)
print(d["branch"])
PY
)
echo "=== fusion branch: $F $(cat logs/fusion_branch.json 2>/dev/null)"
if [ "$F" = whisper_lora_fusion_v2_2k ]; then pipeline $F 1; else pipeline $F 0; fi

echo "=== part B done $(date)"
