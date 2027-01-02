# Experiments log

CV = (4250*CV_T + 450*CV_TR)/4700, Acc@2, local holdout.

| date | exp | config | cv_T | cv_TR | cv | train_time | notes |
|---|---|---|---|---|---|---|---|
| 2026-11-30 | baseline_lookup_freq | no training | 0.0000 | 0.0000 | 0.0000 | 0 | mean of 3 T-sim seeds; split_v1 |
| 2026-11-30 | baseline_lookup_ctx | no training | 0.0000 | 0.0000 | 0.0000 | 0 | mean of 3 T-sim seeds; split_v1 |
| 2026-11-30 | baseline_identity | no training | 0.0000 | 0.0000 | 0.0000 | 0 | mean of 3 T-sim seeds; split_v1 |
| 2026-11-30 | baseline_charsub | no training | 0.1000 | 0.1160 | 0.1015 | 0 | mean of 3 T-sim seeds; split_v1 |
| 2026-11-30 | e0_local_d384 step3000 | d384 L6 (10.7M) lr8e-4 tok12k, RTX4050, decode B beam2 | 0.3420 | 0.3350 | 0.3413 | 8 min | training-time eval subset (200 T-sim + 200 TR-sim); run crashed at ~5.6k steps (CUDA OOM from a parallel GPU job), last.pt @5272 resumable |
| 2026-11-30 | e0 s3000 · B beam2 | decode ablation | 0.3540 | 0.3400 | 0.3527 | - | holdout[300:400] + trsim[300:400], 600 queries (SE ~2 pts) |
| 2026-11-30 | e0 s3000 · B beam4 | decode ablation | 0.3800 | 0.3600 | 0.3781 | - | same subset; 0.07 s/machine |
| 2026-11-30 | e0 s3000 · A beam4 (full-sentence decode) | decode ablation | 0.3400 | 0.3700 | 0.3429 | - | same subset; 0.79 s/machine -> not used |
| 2026-11-30 | e0 s3000 · AB beam4 | decode ablation | 0.3760 | 0.3600 | 0.3745 | - | same subset |
| 2026-11-30 | e0 s3000 · B beam4 n_perm4 | self-consistency | 0.3660 | 0.3900 | 0.3683 | - | same subset; no gain -> n_perm=1 |
| 2026-11-30 | e0 s3000 · TTT 20 steps lr1e-4 | TTT | 0.4160 | 0.4600 | 0.4202 | - | same subset; 1.83 s/machine (local) -> CHOSEN |
| 2026-11-30 | e0 s3000 · TTT 20 steps lr3e-4 | TTT | 0.3740 | 0.4700 | 0.3832 | - | same subset |
| 2026-11-30 | e0 s3000 · TTT 50 steps lr1e-4 | TTT | 0.3840 | 0.4900 | 0.3941 | - | same subset; 4.63 s/machine |
| 2026-11-30 | v1 Colab (d512 L8, 6h T4) | training log | 0.7120 | 0.7750 | 0.7180 | 6.6h | subset 0-199 mode B beam4; CV plateau ~0.715 from step 20k, train loss 0.37->0.27 while val loss flat ~0.41 = overfitting (each machine ~35 epochs). best.pt = step 28000 (0.7249) |
| 2026-11-30 | v1 Colab REPORT | B beam4 + TTT20 | 0.7040 | 0.6900 | 0.7027 | - | holdout 300-399; **public LB 0.739** |
| 2026-11-30 | v1 best · B beam4 | holdout 400-699 (1800 q) | 0.7167 | 0.7200 | 0.7170 | - | local RTX4050 bf16 |
| 2026-11-30 | v1 last · B beam4 | same | 0.7187 | 0.7133 | 0.7182 | - | |
| 2026-11-30 | v1 best+last · B beam4 | same | 0.7313 | 0.7433 | 0.7325 | - | checkpoint ensemble +1.5 |
| 2026-11-30 | error analysis v1 best | holdout 400-699 T | | | | - | hit@1 0.56, hit@2 0.71, hit@4 0.825, in-beam 0.83 -> ranking is the bottleneck; 1-word queries 0.82, 7-word 0.60 |
| 2026-11-30 | v1 best · B beam8 | holdout 400-599 + TR 400-599 | 0.7250 | 0.6750 | 0.7202 | - | |
| 2026-11-30 | v1 best · A beam4 (full-sentence) | same | 0.7330 | 0.7350 | 0.7332 | - | mode A now better than B on the large model |
| 2026-11-30 | v1 best · A4 + B8 | same | 0.7590 | 0.7150 | 0.7548 | - | **+3.5** |
| 2026-11-30 | v1 best · (A4+B8) x 4 support orders | same | 0.7670 | 0.7100 | 0.7615 | - | 2x cost, +0.7 |
| 2026-11-30 | v1 best+last · A4+B8 | same | 0.7670 | 0.7450 | 0.7649 | - | ~2.1 s/machine local -> CHOSEN (+ model 2) |
| 2026-11-30 | v1 best x4 + last x2 · A+B | same | 0.7720 | 0.7200 | 0.7670 | - | |
| 2026-12-01 | exact rescoring (a8) | v1 best+last, top-8 union, exact mode-B log-prob x 4 support orders | 0.7440 | 0.7000 | 0.7398 | - | WORSE than beam-agg baseline 0.7658; combos <= baseline -> dropped |
| 2026-12-01 | aggregation geo/vote | same store | | | 0.7650/0.7667 | - | vs mean 0.7642: noise-level |
| 2026-12-01 | analysis | train | | | | - | (word, prevout) 93.9% consistent; global counters (vowel/consonant/char/word idx mod k) explain ~0 machines (1/3000: TR08504 every 5th vowel->q). 1-word query failures (15%): mostly 1-2 char 'noise' insertions/substitutions vs the clean rule, context dependent |
| 2026-12-01 | ensemble scaling (a9) | holdout 400-599 + TR 400-599, A4+B8 per model | | | | - | v1 best 0.755, m2 best 0.768, v1 b+l 0.765(wA1)/0.771(wA2)/0.775(wA4), v1 best+m2 best 0.790, v1 b+l+m2 b+l 0.792/0.794/0.801 (wA 1/2/4) -> independent runs >> last.pt; wA=4 chosen |
