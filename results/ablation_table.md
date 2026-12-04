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
| 4 recognizer adaptation | whisper_lora_enc_2k | encoder-only LoRA on raw h0, 2000 utts | 64.5 [60.8, 67.8] | 36.9 [33.9, 40.1] | 21.5 [18.6, 24.3] | 8.9 [7.4, 10.5] | 51.8 [48.6, 55.2] | 28.9 [26.3, 31.7] | 16.0 [14.0, 18.1] | 7.1 [6.0, 8.3] |
| 4 recognizer adaptation | whisper_lora | enc+dec LoRA on raw h0, 7133 utts | 61.8 [58.0, 65.4] | 36.7 [33.3, 40.2] | 18.6 [16.3, 21.0] | 8.2 [6.9, 9.6] | 50.9 [47.8, 54.1] | 26.7 [24.1, 29.4] | 13.9 [12.2, 15.7] | 6.3 [5.2, 7.4] |
| 5 cascades | delay_and_sum+whisper_lora_2k | DAS -> raw-trained enc+dec LoRA | 50.3 [46.4, 54.4] | 27.1 [24.1, 30.4] | 15.0 [12.7, 17.2] | 7.3 [6.0, 8.5] | 36.7 [33.6, 39.8] | 18.4 [16.4, 20.6] | 11.1 [9.6, 12.8] | 6.2 [4.8, 8.0] |
| 5 cascades | delay_and_sum+whisper_lora_enc_2k | DAS -> raw-trained encoder LoRA | 53.7 [45.3, 66.2] | 27.7 [24.7, 30.9] | 16.2 [14.0, 18.6] | 7.9 [6.6, 9.3] | 37.4 [34.4, 40.4] | 19.3 [17.2, 21.6] | 11.5 [10.0, 13.3] | 6.1 [5.2, 7.2] |
| 5 cascades | delay_and_sum+whisper_lora_enc_das_2k | DAS -> encoder LoRA trained on DAS (matched) | 49.4 [45.4, 53.4] | 28.8 [25.7, 32.1] | 15.7 [13.6, 17.9] | 7.5 [6.3, 8.8] | 38.0 [35.0, 41.3] | 19.9 [17.7, 22.2] | 10.4 [8.9, 11.9] | 5.8 [4.9, 6.8] |
| 5 cascades | demucs_m4_aligned+whisper_lora_2k | m4_aligned -> raw-trained enc+dec LoRA | 53.0 [49.0, 57.1] | 29.4 [26.1, 33.0] | 16.3 [13.8, 19.0] | 7.6 [6.4, 9.0] | 38.9 [35.8, 42.2] | 20.4 [18.3, 22.7] | 11.0 [9.6, 12.6] | 5.5 [4.5, 6.4] |
| 5 cascades | demucs_m4_aligned+whisper_lora_cascade_m4a_2k | m4_aligned -> enc+dec LoRA trained on it (matched) | 48.2 [44.4, 52.1] | 27.5 [24.2, 31.0] | 14.0 [11.9, 16.2] | 7.5 [6.3, 8.9] | 33.5 [30.7, 36.3] | 17.9 [15.8, 20.0] | 10.2 [8.7, 11.7] | 5.4 [4.4, 6.3] |
| 6 learned array front ends | whisper_lora_array_2k | attention over 4 log-mels, residual on h0 + encoder LoRA | 57.8 [54.1, 61.3] | 32.3 [29.4, 35.3] | 18.1 [15.8, 20.3] | 8.2 [6.8, 9.5] | 46.7 [43.6, 49.9] | 25.9 [23.4, 28.7] | 14.1 [12.2, 16.1] | 6.7 [5.7, 7.9] |
