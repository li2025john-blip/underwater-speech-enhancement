#!/usr/bin/env bash
# P0 driver (laptop): regenerate each split with chirps into data/processed_v2/, verify it against
# data/processed/ (read-only), and rsync it to AWS only after it verifies. Stops at the first failure.
# Resumable: make_dataset.py skips examples already in metadata.csv. Usage: scripts/run_p0.sh [splits...]
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${REMOTE:?set REMOTE to the ssh host (or alias) that receives the data}"
source "${VENV:-$HOME/cs230env}/bin/activate"
WORKERS=${WORKERS:-6}
SPLITS=${*:-test_seen test_unseen val train}
mkdir -p data/processed_v2
[ -e data/processed_v2/chirp.npy ] || cp -p data/processed/chirp.npy data/processed_v2/chirp.npy
ssh "$REMOTE" 'mkdir -p ~/data/processed_v2'
rsync -a data/processed_v2/chirp.npy $REMOTE:~/data/processed_v2/
for s in $SPLITS; do
  echo "=== $(date '+%F %T') generate $s"
  python scripts/make_dataset.py --split "$s" --workers "$WORKERS" --out data/processed_v2
  echo "=== $(date '+%F %T') verify $s"
  python scripts/runs/verify_regenerated.py --split "$s" | tee "logs/p0_verify_$s.txt" | tail -20
  echo "=== $(date '+%F %T') rsync $s"
  rsync -a --partial --stats "data/processed_v2/$s/" "$REMOTE:~/data/processed_v2/$s/" | grep -E "Number of (regular )?files|Total file size"
  ssh "$REMOTE" "ls ~/data/processed_v2/$s | wc -l; tail -n +2 ~/data/processed_v2/$s/metadata.csv | wc -l" | paste -sd' ' | sed "s/^/=== remote $s: files, rows: /"
  echo "=== $(date '+%F %T') DONE $s"
done
echo "=== $(date '+%F %T') P0 ALL DONE"
