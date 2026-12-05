# Shared helpers for the overnight queues (user 2026-12-04).
T=scripts/train_whisper_lora.py
# past the 06:45 PT start cutoff (morning hours only)
late() { [ "$(date +%H%M)" -ge 0645 ] && [ "$(date +%H%M)" -lt 1200 ]; }
# train with up to 2 automatic resumes: train() resumes latest.pt (saved at every epoch-boundary eval),
# e.g. after the sticky cudaErrorUnknown seen on 2026-12-04 00:05. Each resume is logged as "=== RESUMED".
train_retry() {
  local n
  for n in 0 1 2; do
    python -u $T "$@" && return 0
    late && { echo "=== past 06:45 after a failure; not resuming: $*"; return 1; }
    echo "=== RESUMED after failure (attempt $((n + 1))): $* $(date)"; sleep 20
  done
  return 1
}
