#!/usr/bin/env bash
# P0+ driver (laptop): for each extra-train batch, append it to manifests/train.csv, resume the train
# split into data/processed_v2/ (only the new ids are generated), verify that the original 2000 are
# still byte-identical to data/processed/train and the new ones are complete, then rsync to AWS.
# Requires P0's train split to be verified first. Usage: scripts/run_p0plus.sh [batches...]
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${REMOTE:?set REMOTE to the ssh host (or alias) that receives the data}"
source "${VENV:-$HOME/cs230env}/bin/activate"
WORKERS=${WORKERS:-6}
BATCHES=${*:-1 2 3}
grep -q "VERIFY PASS" logs/p0_verify_train.txt || { echo "P0 train not verified; stop"; exit 1; }
[ -e manifests/train_extra.csv ] || python scripts/extend_train_manifest.py --plan
for b in $BATCHES; do
  echo "=== $(date '+%F %T') append batch $b"
  python scripts/extend_train_manifest.py --append-batch "$b"
  echo "=== $(date '+%F %T') generate train (batch $b)"
  python scripts/make_dataset.py --split train --workers "$WORKERS" --out data/processed_v2
  echo "=== $(date '+%F %T') verify train (batch $b)"
  python scripts/runs/verify_regenerated.py --split train --allow-extra --max-chirp-clip-frac 0.01 | tee "logs/p0plus_verify_batch$b.txt" | tail -20
  echo "=== $(date '+%F %T') rsync train (batch $b)"
  rsync -a --partial --stats data/processed_v2/train/ $REMOTE:~/data/processed_v2/train/ | grep -E "Number of (regular )?files|Total file size"
  ssh "$REMOTE" "ls ~/data/processed_v2/train | wc -l; tail -n +2 ~/data/processed_v2/train/metadata.csv | wc -l" | paste -sd' ' | sed "s/^/=== remote train: files, rows: /"
  echo "=== $(date '+%F %T') DONE batch $b"
done
echo "=== $(date '+%F %T') P0+ ALL DONE"
