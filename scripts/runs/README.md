# scripts/runs/: one-off drivers

These are the shell queues and helpers that actually ran the reported experiments. They are kept as a record of
what ran, in what order. To reproduce a result you don't need them: the core commands are in the top-level
`README.md`. Each driver `cd`s to the repository root, then activates the virtualenv at `$VENV`
(default `~/cs230env`). Drivers that copied data to the remote training machine require `REMOTE` (an ssh host or alias).

Several queues wait for the previous queue's tmux session to end (`tmux has-session -t ...`). They also refuse to
start training after the training cutoff in `configs/data.yaml`. The post-freeze drivers override that cutoff on
the command line only.

| file | what it ran | what it produced |
|---|---|---|
| `run_p0.sh` | Regenerated test_seen, test_unseen, val and the original 2000 train examples with received chirps saved (`make_dataset.py --out data/processed_v2`), verified each split, then rsynced it to `$REMOTE` | `data/processed_v2/{split}/`; `logs/p0_verify_{split}.txt` (all VERIFY PASS: rx/gap/clean byte-identical to `data/processed`) |
| `run_p0plus.sh` | Extra training utterances in batches (`extend_train_manifest.py`, `make_dataset.py`, verify, rsync) | `manifests/train_extra.csv`; rows appended to `manifests/train.csv`; `data/processed_v2/train` grown to 7138 examples |
| `verify_regenerated.py` | Bit-identity check used by both P0 drivers | the verify logs above |
| `run_seeds.sh` | Seeds 231/232 (`_s2`, `_s3`) of `whisper_lora_enc_2k`, `whisper_lora_array_2k`, `whisper_lora_enc_das_2k`, with array controls | `checkpoints/<section>_s{2,3}/` |
| `run_array_das.sh` | `whisper_lora_array_das_2k`: fairness → pilot → full → controls | `checkpoints/whisper_lora_array_das_2k/` |
| `run_dasanchor.sh` | `whisper_lora_array_dasanchor_2k` (fairness → pilot → full → controls → seeds 231/232); then `whisper_lora_cascade_m4a_2k` seeds 231/232 | `checkpoints/whisper_lora_array_dasanchor_2k{,_s2,_s3}/`, `checkpoints/whisper_lora_cascade_m4a_2k_s{2,3}/` |
| `overnight_lib.sh` | Shared helpers for the overnight queues: `train_retry` (resumes `latest.pt` after a failure) and the morning start guard `late` | — |
| `run_overnight_a.sh` | Cascade seed fairness/reload checks; `whisper_lora_das_2k` (DAS → encoder + decoder LoRA) | `checkpoints/whisper_lora_das_2k/` |
| `run_overnight_b.sh` | `whisper_lora_array_v2_2k` (the in-Whisper array: fairness → pilot → full → controls); then the fusion branch picked by the pre-registered rule (experimental) | `checkpoints/whisper_lora_array_v2_2k/`, `checkpoints/whisper_lora_fusion_2k/`, `logs/fusion_branch.json` |
| `run_overnight_c.sh` | `whisper_lora_cbf_2k`, the learned complex beamformer (experimental) | `checkpoints/whisper_lora_cbf_2k/` |
| `run_v2_seeds.sh` | **Post-freeze:** `whisper_lora_array_v2_2k` seeds 231/232 with controls (training cutoff overridden on the CLI) | `checkpoints/whisper_lora_array_v2_2k_s{2,3}/` |
| `qa_extra_split.py` | **Post-freeze:** QA of the extra test split `test_unseen_pink` (SNR accuracy, alignment, clipping) | `results/post_freeze/qa_test_unseen_pink.json` |

Checkpoints, logs and data are not in the repository (`.gitignore`). Test-set scoring of every checkpoint was done
with `scripts/evaluate.py`, as described in the top-level README.
