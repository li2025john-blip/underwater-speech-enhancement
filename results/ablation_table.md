# Ablation: from raw hydrophone 0 to learned array front ends and fusion

Test WER (%), families combined. Single seed: WER [95% CI]; multi-seed: mean ± SD (n seeds). Stages build up as in the report; paired differences are in `final_notes.md` and `compare_*.csv`.

| stage | method | what | seen 0 dB | seen 5 dB | seen 10 dB | seen 20 dB | unseen 0 dB | unseen 5 dB | unseen 10 dB | unseen 20 dB |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 raw | raw | hydrophone 0, plain small.en | 74.0 [70.4, 77.7] | 45.5 [41.6, 49.2] | 24.0 [20.9, 27.1] | 9.3 [7.8, 10.8] | 72.2 [62.2, 85.2] | 34.1 [31.3, 37.0] | 17.5 [15.4, 19.9] | 7.4 [6.2, 8.7] |
| 2 array baselines | delay_and_sum | lag + per-250 ms carrier-phase alignment, mean of 4 | 61.0 [53.9, 69.9] | 32.7 [29.2, 36.3] | 19.3 [16.6, 22.4] | 7.8 [6.5, 9.1] | 45.1 [41.7, 48.8] | 24.1 [21.5, 26.8] | 12.3 [10.6, 14.1] | 6.4 [5.2, 7.5] |
| 2 array baselines | best_single_hydrophone | oracle: per example, the hydrophone with fewest errors | 59.1 [56.2, 62.0] | 31.5 [28.5, 34.4] | 15.0 [12.9, 17.2] | 5.7 [4.6, 6.7] | 47.2 [44.2, 50.2] | 23.3 [20.8, 26.0] | 11.0 [9.3, 13.0] | 5.4 [4.3, 6.6] |
| 3 learned enhancers (h0) | demucs_ft_wer | dns64 fine-tuned, STFT loss (milestone) | 90.1 [84.0, 97.3] | 58.6 [54.6, 62.3] | 32.2 [28.7, 35.7] | 10.2 [8.7, 11.7] | 77.2 [73.9, 80.4] | 45.6 [42.0, 49.5] | 22.8 [20.3, 25.7] | 7.6 [6.2, 9.1] |
| 3 learned enhancers (h0) | demucs_asr | + ASR-aware loss (P1a) | 71.8 [68.2, 75.5] | 43.5 [40.0, 46.9] | 25.1 [22.3, 27.9] | 8.9 [7.5, 10.4] | 60.8 [55.0, 67.7] | 32.0 [29.3, 34.9] | 17.5 [15.0, 20.0] | 7.0 [5.8, 8.1] |
| 3 learned enhancers (h0) | demucs_film_noise | + noise-gap FiLM (P1b) | 68.9 [65.5, 72.3] | 42.2 [38.9, 45.3] | 23.8 [21.0, 26.6] | 8.9 [7.5, 10.4] | 64.6 [56.2, 75.3] | 32.2 [29.4, 35.4] | 16.3 [14.2, 18.4] | 7.2 [6.0, 8.5] |
| 3 learned enhancers (array) | demucs_m4 | dns64, 4 hydrophones in (P3a) | 60.9 [54.2, 70.4] | 34.1 [30.2, 37.6] | 18.0 [15.5, 20.6] | 7.9 [6.6, 9.1] | 101.1 [92.8, 111.6] | 95.8 [84.4, 109.5] | 67.6 [62.7, 72.9] | 32.8 [27.9, 37.7] |
| 3 learned enhancers (array) | demucs_m4_aligned | same model, channels aligned onto h0 first | 53.7 [49.4, 58.0] | 31.2 [27.7, 34.8] | 16.4 [13.9, 18.9] | 7.3 [6.1, 8.7] | 40.7 [37.5, 43.9] | 21.5 [19.0, 24.1] | 10.7 [9.0, 12.4] | 5.8 [4.8, 6.8] |
| 4 recognizer adaptation | whisper_lora_2k | enc+dec LoRA on raw h0, 2000 utts | 64.2 [60.7, 67.6] | 37.6 [34.4, 40.6] | 21.0 [18.3, 23.6] | 8.7 [7.2, 10.4] | 53.2 [49.7, 56.8] | 28.2 [25.6, 30.9] | 15.9 [14.0, 18.2] | 6.7 [5.6, 7.9] |
| 4 recognizer adaptation | whisper_lora_enc_2k | encoder-only LoRA on raw h0, 2000 utts | 65.1 ± 0.6 (n=3) | 37.6 ± 0.7 (n=3) | 21.3 ± 0.3 (n=3) | 8.8 ± 0.3 (n=3) | 53.4 ± 2.4 (n=3) | 29.2 ± 0.8 (n=3) | 15.7 ± 0.3 (n=3) | 7.1 ± 0.1 (n=3) |
| 4 recognizer adaptation | whisper_lora | enc+dec LoRA on raw h0, 7133 utts | 61.8 [58.0, 65.4] | 36.7 [33.3, 40.2] | 18.6 [16.3, 21.0] | 8.2 [6.9, 9.6] | 50.9 [47.8, 54.1] | 26.7 [24.1, 29.4] | 13.9 [12.2, 15.7] | 6.3 [5.2, 7.4] |
| 5 cascades | delay_and_sum+whisper_lora_2k | DAS -> raw-trained enc+dec LoRA | 50.3 [46.4, 54.4] | 27.1 [24.1, 30.4] | 15.0 [12.7, 17.2] | 7.3 [6.0, 8.5] | 36.7 [33.6, 39.8] | 18.4 [16.4, 20.6] | 11.1 [9.6, 12.8] | 6.2 [4.8, 8.0] |
| 5 cascades | delay_and_sum+whisper_lora_enc_2k | DAS -> raw-trained encoder LoRA | 53.7 [45.3, 66.2] | 27.7 [24.7, 30.9] | 16.2 [14.0, 18.6] | 7.9 [6.6, 9.3] | 37.4 [34.4, 40.4] | 19.3 [17.2, 21.6] | 11.5 [10.0, 13.3] | 6.1 [5.2, 7.2] |
| 5 cascades | delay_and_sum+whisper_lora_enc_das_2k | DAS -> encoder LoRA trained on DAS (matched) | 50.6 ± 1.8 (n=3) | 28.5 ± 0.3 (n=3) | 15.7 ± 0.2 (n=3) | 7.7 ± 0.4 (n=3) | 38.0 ± 0.3 (n=3) | 19.8 ± 0.7 (n=3) | 10.7 ± 0.6 (n=3) | 5.7 ± 0.1 (n=3) |
| 5 cascades | delay_and_sum+whisper_lora_das_2k | DAS -> enc+dec LoRA trained on DAS (matched) | 49.8 [45.9, 53.9] | 28.3 [25.1, 31.9] | 15.4 [13.2, 17.6] | 7.3 [6.1, 8.5] | 36.7 [33.6, 39.9] | 19.2 [17.1, 21.5] | 10.8 [9.3, 12.4] | 5.5 [4.5, 6.5] |
| 5 cascades | demucs_m4_aligned+whisper_lora_2k | m4_aligned -> raw-trained enc+dec LoRA | 53.0 [49.0, 57.1] | 29.4 [26.1, 33.0] | 16.3 [13.8, 19.0] | 7.6 [6.4, 9.0] | 38.9 [35.8, 42.2] | 20.4 [18.3, 22.7] | 11.0 [9.6, 12.6] | 5.5 [4.5, 6.4] |
| 5 cascades | demucs_m4_aligned+whisper_lora_cascade_m4a_2k | m4_aligned -> enc+dec LoRA trained on it (matched) | 48.4 ± 0.5 (n=3) | 26.9 ± 0.6 (n=3) | 14.6 ± 0.6 (n=3) | 7.8 ± 0.2 (n=3) | 33.4 ± 0.5 (n=3) | 17.7 ± 0.2 (n=3) | 9.7 ± 0.4 (n=3) | 5.4 ± 0.1 (n=3) |
| 6 learned array front ends | whisper_lora_array_2k | attention over 4 log-mels, residual on h0 + encoder LoRA | 56.8 ± 1.0 (n=3) | 32.0 ± 0.5 (n=3) | 17.9 ± 0.2 (n=3) | 8.3 ± 0.2 (n=3) | 46.5 ± 1.1 (n=3) | 26.2 ± 0.3 (n=3) | 14.2 ± 0.2 (n=3) | 6.9 ± 0.1 (n=3) |
| 6 learned array front ends | whisper_lora_array_das_2k | + DAS as 5th token, residual on h0 | 55.6 [52.1, 58.7] | 33.6 [30.6, 37.0] | 18.1 [15.9, 20.4] | 8.7 [7.3, 10.1] | 46.5 [43.3, 49.7] | 26.3 [23.8, 29.1] | 14.3 [12.4, 16.3] | 7.0 [6.0, 8.2] |
| 6 learned array front ends | whisper_lora_array_dasanchor_2k | + DAS as 5th token, residual on DAS | 50.1 ± 1.8 (n=3) | 27.9 ± 0.4 (n=3) | 15.4 ± 0.5 (n=3) | 8.1 ± 0.3 (n=3) | 37.0 ± 0.1 (n=3) | 19.6 ± 0.2 (n=3) | 11.1 ± 0.3 (n=3) | 5.8 ± 0.1 (n=3) |
| 6 learned array front ends | whisper_lora_array_v2_2k | dasanchor + shared norm, context, gated selection | 44.4 [40.9, 47.7] | 24.7 [22.1, 27.5] | 13.1 [11.4, 14.8] | 8.3 [6.7, 10.3] | 36.7 [33.7, 39.9] | 19.6 [17.5, 21.9] | 11.2 [9.7, 12.8] | 5.4 [4.5, 6.4] |
| 6 learned array front ends | whisper_lora_cbf_2k | learned complex beamformer over aligned hydrophones | 48.6 [44.5, 52.7] | 27.5 [24.3, 30.9] | 14.6 [12.7, 16.7] | 7.8 [6.6, 9.1] | 37.0 [34.1, 40.2] | 20.3 [18.1, 22.7] | 10.4 [9.0, 11.9] | 6.2 [5.2, 7.2] |
| 7 fusion | whisper_lora_fusion_2k | dasanchor + demucs_m4_aligned as 6th source | 48.6 [44.6, 53.1] | 26.8 [23.8, 30.2] | 15.5 [13.3, 17.7] | 7.2 [6.1, 8.4] | 36.5 [33.5, 39.6] | 19.0 [16.8, 21.2] | 10.8 [9.4, 12.3] | 5.7 [4.8, 6.6] |

## What each step buys (paired bootstrap, 1000 utterance resamples; * = 95% CI excludes 0)

All differences are in WER points. Full CSVs are in `compare_*.csv`; the narrative is in `final_notes.md`.

1. **Array baselines vs raw h0:** delay_and_sum is better than raw at every point (0 dB: −13.0 seen, −27.1 unseen).
   - best_single_hydrophone is an oracle (fewest errors per example), so it is optimistically biased.
2. **Learned enhancers:**
   - On h0 alone, the dns64 fine-tunes give little (demucs_asr is the best h0 enhancer).
   - `demucs_m4` fails on the held-out array: 101% at unseen 0 dB, caused by the black array's alternating polarity.
   - Channel alignment repairs it: demucs_m4_aligned beats delay_and_sum at all unseen SNRs.
   - **The alignment was designed after seeing test_unseen.**
3. **Recognizer adaptation (LoRA on raw h0):**
   - whisper_lora_2k vs raw: −9.8 / −19.0 at 0 dB (seen / unseen).
   - Encoder-only and encoder + decoder adapters are tied.
   - 7133 utterances help a little over 2000.
4. **Cascades:**
   - Retraining the adapter on the enhancer's own output pays: cascade_m4a_2k vs m4_aligned + lora_2k is significant at seen 0/10 and unseen 0/5 dB.
   - **The key comparison:** cascade_m4a_2k vs DAS + enc_das_2k, 3 seeds:
     - mean −4.6 / −2.1 at unseen 0 / 5 dB, significant on every seed;
     - −2.2 / −1.6 / −1.0 at seen 0 / 5 / 10 dB.
   - With matched adapter types (DAS + das_2k, encoder + decoder, 1 seed), unseen 0 dB is −3.2*.
5. **Learned array front ends** (all with an encoder LoRA, all fed the array):
   - **array_2k** (attention over 4 log-mels, residual on h0) is worse than DAS + enc_das_2k on all 3 seeds (unseen 0 dB +7.0 to +9.7*).
   - **array_das_2k** adds a DAS token but keeps the h0 anchor: no gain.
   - **dasanchor** (residual on the DAS log-mel) ties DAS + enc_das_2k on 3 seeds, and its hydrophone tokens are unused.
   - **array_v2** is best on test_seen (44.4 at 0 dB; −5.0* vs DAS + enc_das_2k, −3.9* vs the cascade).
     - It has no gain on test_unseen; its controls show the hydrophone selection does not transfer to the held-out array.
   - **cbf** (complex beamformer): its learned weights equal the 1/4 initialization; it ties DAS + enc_das_2k.
6. **Fusion** (dasanchor + a demucs_m4_aligned token):
   - It uses the Demucs token (demucs2das control +2.6* at unseen 0 dB).
   - It stays behind the plain cascade on test_unseen (+3.0* at 0 dB).

Seeds: `_s2` / `_s3` repeats exist for enc_2k, array_2k, enc_das_2k, dasanchor and cascade_m4a_2k; everything else is single-seed (230).
