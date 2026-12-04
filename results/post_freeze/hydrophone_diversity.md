| family | corr h0–h1..3, zero lag (all SNR / 20 dB) | corr h0–h1..3, lag+phase aligned (all SNR / 20 dB) | oracle − DAS, 0 dB (pts) | oracle − DAS, 5 dB (pts) | oracle − DAS, 10 dB (pts) | oracle − DAS, 20 dB (pts) |
|---|---|---|---|---|---|---|
| purple | 0.408 / 0.412 | 0.493 / 0.531 | -18.9 (65.2 vs 84.2) | -11.7 (36.5 vs 48.2) | -10.4 (18.2 vs 28.6) | -3.3 (6.1 vs 9.4) |
| yellow | 0.619 / 0.697 | 0.731 / 0.846 | +2.9 (52.4 vs 49.5) | +3.2 (26.9 vs 23.8) | -2.9 (12.1 vs 15.0) | -2.0 (7.0 vs 9.0) |
| blue | 0.427 / 0.536 | 0.688 / 0.879 | +14.9 (57.9 vs 43.0) | +7.5 (29.5 vs 22.0) | +1.9 (13.7 vs 11.8) | -0.6 (3.9 vs 4.5) |
| test_seen (3 families) | 0.476 / 0.536 | 0.626 / 0.737 | -1.9 (59.1 vs 61.0) | -1.3 (31.5 vs 32.7) | -4.3 (15.0 vs 19.3) | -2.1 (5.7 vs 7.8) |
| black (test_unseen) | 0.826 / 0.939 | 0.858 / 0.985 | +2.0 (47.2 vs 45.1) | -0.8 (23.3 vs 24.1) | -1.3 (11.0 vs 12.3) | -1.0 (5.4 vs 6.3) |
| pink (test_unseen_pink) | 0.296 / 0.377 | 0.472 / 0.599 | +4.0 (69.2 vs 65.3) | +0.1 (38.1 vs 38.0) | -2.6 (19.8 vs 22.3) | -2.4 (7.3 vs 9.7) |

Post-freeze, exploratory. Correlation: mean over hydrophones 1-3 of |corr(h0, hk)| on each example's received speech (`_rx.flac`, 16 kHz), then over examples; *aligned* = peak |normalized complex cross-correlation| of the analytic signals within +-10 ms (best integer lag + one carrier phase per utterance, as in `align_channels`). Oracle - DAS: corpus WER of the best single hydrophone per example (fewest plain-Whisper errors against the reference, so an upper bound) minus delay-and-sum WER, plain Whisper small.en, in points; in brackets oracle vs DAS WER (%). Negative = selecting one whole hydrophone per utterance could beat delay-and-sum. n per SNR: 200 per test set; test_seen split by family = purple 76, yellow 59, blue 65 (column n_utts in the csv).
