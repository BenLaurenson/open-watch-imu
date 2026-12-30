# Kinetix hillclimb leaderboard

Written by `eval_e2e.py`. Do not edit by hand. What the columns mean is in [README.md](README.md).

## Full benchmark

| # | Tag | Score | Coverage | Gates | MM-Fit recall | ±1 rep | Top 1 | Push-up top 1 | RecoFit E2E | VGym 31 top 1 | Strict recall | Strict ±1 rep | False/h MM-Fit / RecoFit / everyday | Holds opened | Few-shot | MB / ms | Date (UTC) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | phaseg-bigthree100 | **96.05** | 100.0% | pass | 99.3% | 98.6% | 96.3% | 97.7% | 95.4% | 98.5% | 99.3% | 99.3% | 0.54 / 0.40 / 0.00 | 0.0% | 99.9% | 3.23 / 0.34 | 2026-12-26 19:55 | Phase G: 62 real Apple Watch lifters of BigThree100 (NON-COMMERCIAL, private use only) + Phase F curriculum, wide Res2TCN averaged with hc4, activity -0.15, null +0.4, incline +0.5. Velocity loss against fresh reps only |
| 2 | phasee-champion-hc4 | **95.50** | 100.0% | pass | 99.3% | 98.5% | 96.2% | 98.5% | 95.4% | 98.2% | 99.3% | 99.3% | 0.54 / 0.67 / 0.00 | 0.0% | 99.9% | 1.89 / 0.28 | 2026-12-25 22:45 | Phase E student (1.89 MB, 0.28 ms, real tremor + slow pull-up/row curriculum), activity +0.3 logit + co-tuned RepEnds |
| 3 | hc3-swift-exact-rep | **93.75** | 100.0% | pass | 99.5% | 98.8% | 94.5% | 98.5% | 95.0% | 98.7% | 99.3% | 98.6% | 0.54 / 1.47 / 0.00 | 0.0% | 99.8% | 2.44 / 0.33 | 2026-12-25 10:18 | Round 3 Swift pipeline on the Phase C champion, tuned on validation with real Apple Watch sets: both ends of a set checked against its own reps, lifts the model knows by one moment of the rep, a held bar rules out presses, sets no longer lost or halved when they end |
| 4 | hc2-swift-pipeline | **93.56** | 100.0% | pass | 99.5% | 98.5% | 94.5% | 98.5% | 94.1% | 98.8% | 99.3% | 98.6% | 0.54 / 1.47 / 0.00 | 0.0% | 99.8% | 2.44 / 0.33 | 2026-12-25 05:03 | Round 2 Swift pipeline: strict pull-up & 3-rep short-set breakthrough |
| 5 | phasec-champion | **91.67** | 100.0% | pass | 97.7% | 96.4% | 93.2% | 98.5% | 93.6% | 98.9% | 91.0% | 91.0% | 0.49 / 1.07 / 0.00 | 8.0% | 99.8% | 2.44 / 0.32 | 2026-12-25 00:51 | Phase C Champion: Conv-Conformer distilled from B1+B2+B3 with Wave 6B on real windows, taught runners, chosen on validation only. File: champion.pt |
| 6 | round0-wave6ab | **81.75** | 86.7% | pass | 97.1% | 92.5% | 96.2% | 99.2% | 88.6% | - | 87.5% | 87.5% | 0.59 / 2.68 / 4.51 | 20.0% | 100.0% | 0.58 / 0.16 | 2026-12-24 11:55 | Baseline Wave 6A Swift + Wave 6B CoreML |
| 7 | round0-vgym | **77.82** | 100.0% | not run: swift_tests, python_tests | 97.1% | 92.5% | 96.2% | 99.2% | 88.6% | 50.6% | 87.5% | 87.5% | 0.59 / 2.68 / 4.51 | 20.0% | 91.4% | 0.58 / 0.15 | 2026-12-24 12:50 | Round 0 baseline with 100% coverage (includes final 600-lifter MuJoCo VGym) |

## Validation only

For tuning. These runs never opened a test stream.

| # | Tag | Score | Coverage | Gates | RecoFit E2E | VGym 31 top 1 | Strict recall | Strict ±1 rep | False/h RecoFit / everyday | Holds opened | Few-shot | MB / ms | Date (UTC) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | phaseg-bigthree100 | **97.07** | 100.0% | not run: swift_tests, python_tests | 96.0% | 98.8% | 99.3% | 99.3% | 0.29 / 0.00 | 0.0% | 100.0% | 3.23 / 0.35 | 2026-12-26 19:39 | Phase G: 62 real Apple Watch lifters of BigThree100 (NON-COMMERCIAL, private use only) + Phase F curriculum, wide Res2TCN averaged with hc4, activity -0.15, null +0.4, incline +0.5. Velocity loss against fresh reps only |
| 2 | phasee-champion-hc4 | **97.03** | 100.0% | not run: swift_tests, python_tests | 96.0% | 98.5% | 99.3% | 99.3% | 0.29 / 0.00 | 0.0% | 100.0% | 1.89 / 0.28 | 2026-12-25 22:37 | Phase E student (1.89 MB, 0.28 ms, real tremor + slow pull-up/row curriculum), activity +0.3 logit + co-tuned RepEnds |
| 3 | phasee-res2tcn-candidate | **96.86** | 100.0% | not run: swift_tests, python_tests | 95.7% | 98.5% | 99.3% | 98.6% | 0.29 / 0.00 | 0.0% | 100.0% | 1.89 / 0.28 | 2026-12-25 20:28 | Phase E candidate, NOT shipped. A tie with hc3-swift-exact-rep and the best of 14 variants that were scored on validation without being recorded. The 13 others got 94.6 to 96.4. Physics SE-Res2TCN that knows a loaded arm, distilled from three families. Real Apple Watch: right name 89% to 97%, exact reps 71% to 67% until RepEnds is tuned again. File: phasee_candidate.pt |
| 4 | hc3-swift-exact-rep | **96.85** | 100.0% | not run: swift_tests, python_tests | 95.4% | 99.2% | 99.3% | 98.6% | 0.29 / 0.00 | 0.0% | 100.0% | 2.44 / 0.33 | 2026-12-25 10:04 | Round 3 Swift pipeline on the Phase C champion, tuned on validation with real Apple Watch sets: both ends of a set checked against its own reps, lifts the model knows by one moment of the rep, a held bar rules out presses, sets no longer lost or halved when they end |
| 5 | phasef-res2tcn-candidate | **96.63** | 100.0% | not run: swift_tests, python_tests | 96.0% | 99.0% | 99.3% | 99.3% | 0.38 / 0.00 | 0.0% | 100.0% | 3.23 / 0.35 | 2026-12-26 15:23 | Phase F candidate, NOT shipped. 70% student on corrected data, 30% phasee-champion-hc4. Best of 9 variants on repeated validation streams (96.67 against 96.57 for the champion) but below it here through one 3-rep false alarm that the champion raises in 2 of 6 repeats too. Hesitant heavy barbell sets 67% to 83%, look-alikes in the gym fixed, strict pull-ups without an activity shift. File: phasef_candidate.pt |
| 6 | hc2-swift-pipeline | **95.72** | 100.0% | not run: swift_tests, python_tests | 94.7% | 99.2% | 99.3% | 98.6% | 0.48 / 0.00 | 0.0% | 100.0% | 2.44 / 0.32 | 2026-12-25 05:01 | Round 2 Swift pipeline on the Phase C champion: hang seen against its own posture, one-sided tilt tells a pull-up from a swing, complete short sets open at once, halves of a rep merged, hopping rejected |
| 7 | phased-d1 | **95.25** | 100.0% | not run: swift_tests, python_tests | 94.4% | 99.0% | 99.3% | 99.3% | 0.57 / 0.00 | 0.0% | 100.0% | 2.44 / 0.33 | 2026-12-25 06:40 | Phase D: champion fine-tuned 3k steps on whole RecoFit workouts, drills, short sets, wrist bridge. Share of new weights:  |
| 8 | phased-d1-a6 | **95.19** | 100.0% | not run: swift_tests, python_tests | 94.7% | 99.2% | 98.6% | 98.6% | 0.57 / 0.00 | 0.0% | 100.0% | 2.44 / 0.33 | 2026-12-25 06:37 | Phase D: champion fine-tuned 3k steps on whole RecoFit workouts, drills, short sets, wrist bridge. Share of new weights: _a6 |
| 9 | phased-d1-a3 | **94.75** | 100.0% | not run: swift_tests, python_tests | 94.7% | 99.1% | 98.6% | 98.6% | 0.67 / 0.00 | 0.0% | 100.0% | 2.44 / 0.33 | 2026-12-25 06:34 | Phase D: champion fine-tuned 3k steps on whole RecoFit workouts, drills, short sets, wrist bridge. Share of new weights: _a3 |
| 10 | b2-conformer-v4-calibrated | **92.29** | 100.0% | not run: swift_tests, python_tests | 93.4% | 99.1% | 93.1% | 93.1% | 0.38 / 0.12 | 8.0% | 100.0% | 2.44 / 0.35 | 2026-12-24 18:50 | v4 with the activity logit lowered by 0.3, the range that did best on average over v1 to v4. File: b2_conformer.pt |
| 11 | phasec-conformer | **92.14** | 100.0% | not run: swift_tests, python_tests | 95.0% | 99.1% | 91.0% | 91.0% | 0.29 / 0.25 | 8.0% | 100.0% | 2.44 / 0.32 | 2026-12-24 22:49 | Conformer v6 distilled from B1+B2+B3 (Wave 6B on real windows): 70% v6 + 30% student v2, activity -0.3. RecoFit recall over all sets 92% to 94%. File: phasec_conformer.pt |
| 12 | b2-conformer-v6 | **91.65** | 100.0% | not run: swift_tests, python_tests | 94.7% | 99.2% | 91.0% | 91.0% | 0.38 / 0.25 | 8.0% | 100.0% | 2.44 / 0.33 | 2026-12-24 19:29 | v5 = v4 also taught that exercise without a class is not null. v6 = 35% v4 + 65% v5, activity -0.75, push-up over dip 0.4. RecoFit recall over all sets 82% to 92%. File: b2_conformer.pt |
| 13 | phasec-conformer-runner | **91.64** | 100.0% | not run: swift_tests, python_tests | 94.7% | 99.1% | 91.0% | 91.0% | 0.38 / 0.25 | 8.0% | 100.0% | 2.44 / 0.33 | 2026-12-25 00:42 | phasec-conformer took simulated running for a set and failed a Swift test, as b2-conformer-v6 does. This one also learned varied runners: 70% phasec-conformer + 30% student v3, null +0.8, bench over overhead press 0.5. File: phasec_conformer_runner.pt |
| 14 | b2-conformer-v2 | **91.57** | 100.0% | not run: swift_tests, python_tests | 94.4% | 99.2% | 95.1% | 95.1% | 0.38 / 0.12 | 16.0% | 100.0% | 2.44 / 0.34 | 2026-12-24 15:53 | v1 fine-tuned 5k steps: gravity-estimator augmentation, tilts down to 4 deg, hard mining from the first step, drop path 0.15, more push-ups than dips |
| 15 | b2-conformer-v4 | **91.56** | 100.0% | not run: swift_tests, python_tests | 93.7% | 99.0% | 94.4% | 94.4% | 0.48 / 0.12 | 12.0% | 100.0% | 2.44 / 0.35 | 2026-12-24 18:46 | Function matching: v1/v2 weight average distilled from v1+v3 on blends of windows. As good as the 3-model ensemble on RecoFit val windows |
| 16 | phasec-res2tcn | **91.28** | 100.0% | not run: swift_tests, python_tests | 93.7% | 99.1% | 91.0% | 90.3% | 0.38 / 0.25 | 8.0% | 100.0% | 1.83 / 0.26 | 2026-12-24 22:51 | Res2TCN v4 distilled from the same committee: half v4, half student v2. File: phasec_res2tcn.pt |
| 17 | b3-dual-branch-v5 | **91.20** | 100.0% | not run: swift_tests, python_tests | 93.1% | 99.0% | 93.8% | 93.8% | 0.48 / 0.12 | 12.0% | 100.0% | 1.64 / 0.23 | 2026-12-24 18:53 | B3 fine-tuned from v4: no mixup of planted hands, undecidable pauses left out (idea from B1), sways and shifting planks weighted up |
| 18 | b1-res2tcn-v4 | **90.99** | 100.0% | not run: swift_tests, python_tests | 94.1% | 99.1% | 92.4% | 92.4% | 0.57 / 0.25 | 8.0% | 100.0% | 1.83 / 0.25 | 2026-12-24 18:10 | B1 champion. From v3: near-motionless windows inside push-up, pull-up and dip sets (under 5 to 7.5 deg of tilt) left out of the loss |
| 19 | b1-res2tcn-v3 | **90.72** | 100.0% | not run: swift_tests, python_tests | 93.7% | 99.2% | 92.4% | 92.4% | 0.38 / 0.12 | 16.0% | 100.0% | 1.83 / 0.27 | 2026-12-24 16:54 | From v1: RecoFit rest no longer mined, holds may sway to 7 deg and reps stay above 9, more unclassed exercise |
| 20 | b1-res2tcn-v2 | **90.44** | 100.0% | not run: swift_tests, python_tests | 90.4% | 98.8% | 96.5% | 96.5% | 0.38 / 0.00 | 20.0% | 100.0% | 1.83 / 0.28 | 2026-12-24 15:37 | v1 + holds rescaled like reps, more RecoFit, mining on training nulls. Live detector; on v1's detector 90.44 against v1 89.06 and round0 82.47 |
| 21 | b3-dual-branch-v3 | **89.20** | 100.0% | not run: swift_tests, python_tests | 91.4% | 99.1% | 96.5% | 96.5% | 0.67 / 0.12 | 20.0% | 99.8% | 1.64 / 0.22 | 2026-12-24 16:20 | B3 lean dual-branch fine-tuned from v2: sets no shallower than 5.5 degrees, re-mined holds and false alarms from training people, class distillation from v1+v2, more RecoFit |
| 22 | b3-dual-branch-v4 | **89.18** | 100.0% | not run: swift_tests, python_tests | 92.4% | 99.0% | 95.8% | 95.1% | 0.48 / 0.12 | 24.0% | 99.8% | 1.64 / 0.22 | 2026-12-24 17:44 | B3 fine-tuned from v3: sways on the bar weighted up, capped hard-piece replay, more unlabelled exercise and RecoFit rest, real-first bench and overhead press |
| 23 | b2-conformer-v3 | **89.15** | 100.0% | not run: swift_tests, python_tests | 93.1% | 99.1% | 93.8% | 93.8% | 0.77 / 0.00 | 20.0% | 100.0% | 2.44 / 0.32 | 2026-12-24 18:42 | From scratch, seed 1: distilled from v1+v2, token mixup, stronger RecoFit augmentation. Worse alone, but diverse |
| 24 | b1-res2tcn-v1 | **89.06** | 100.0% | not run: swift_tests, python_tests | 91.4% | 98.9% | 99.3% | 99.3% | 0.38 / 0.00 | 32.0% | 100.0% | 1.83 / 0.41 | 2026-12-24 14:08 | Physics stem, SE-Res2TCN, attentive statistics pooling. VGym+RecoFit+WISDM+RealDISP+analytical, EMA, 6k steps |
| 25 | b3-dual-branch-v2 | **88.38** | 100.0% | not run: swift_tests, python_tests | 92.1% | 99.0% | 95.8% | 95.1% | 0.48 / 0.12 | 28.0% | 100.0% | 1.64 / 0.22 | 2026-12-24 15:04 | B3 lean dual-branch 740k from scratch: hold phases, unsettled holds, shallow sets, wavering augmentation, mined windows and false alarms from training people |
| 26 | b3-dual-branch-v1 | **81.91** | 100.0% | not run: swift_tests, python_tests | 92.7% | 98.7% | 98.6% | 98.6% | 0.48 / 0.12 | 68.0% | 100.0% | 2.14 / 0.45 | 2026-12-24 13:47 | B3 dual-branch micro+macro+rhythm, first round: VGym+RecoFit+WISDM+RealDISP+simulator train splits |
| 27 | round0-vgym | **72.20** | 100.0% | not run: swift_tests, python_tests | 93.1% | 50.9% | 87.5% | 87.5% | 0.57 / 3.12 | 20.0% | 83.3% | 0.58 / 0.15 | 2026-12-24 12:47 | Round 0 baseline with 100% coverage (includes final 600-lifter MuJoCo VGym) |
| 28 | round0-wave6ab | **75.43** | 73.8% | pass | 93.1% | - | 87.5% | 87.5% | 0.57 / 3.12 | 20.0% | - | 0.58 / 0.18 | 2026-12-24 11:45 | Baseline Wave 6A Swift + Wave 6B CoreML |
| 29 | b2-conformer-v1 | **91.55** | 100.0% | FAIL latency | 94.1% | 99.2% | 94.4% | 94.4% | 0.38 / 0.25 | 12.0% | 100.0% | 2.44 / 0.71 | 2026-12-24 14:38 | Conv-Conformer (3 blocks, 128 wide, 4 heads, relative bias, attentive pooling, cosine classifier). VGym+RecoFit+WISDM+RealDISP+analytical, SupCon, EMA, hard mining, 7k steps |

## Breakdown of phaseg-bigthree100

| Stream | Sets | Recall | Exact reps | ±1 rep | Rep MAE | Top 1 | Top 3 | False alarms | False/h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mmfit | 732 | 99.3% | 86.1% | 98.6% | 0.14 | 96.3% | 99.2% | 11 in 20.4 h | 0.54 |
| mmfit, with unknown exercises | 1230 | 96.1% | 79.4% | 95.1% | 0.20 | 96.3% | 99.2% |  |  |
| recofit_test | 73 | 98.6% | 80.8% | 95.9% | 0.24 | 91.8% | 98.6% | 3 in 7.5 h | 0.40 |
| recofit_test, with unknown exercises | 140 | 97.1% | 66.4% | 86.4% | 1.42 | 91.8% | 98.6% |  |  |
| openreal_test | 0 | - | - | - | - | - | - | 0 in 8.2 h | 0.00 |
| vgym_test | 2280 | 99.8% | 95.0% | 99.0% | 0.06 | 98.8% | 99.8% | 0 in 24.8 h | 0.00 |
| strict | 144 | 99.3% | 99.3% | 99.3% | 0.00 | 96.5% | 99.3% | 0 in 1.7 h | 0.00 |
| recofit_null | 0 | - | - | - | - | - | - | 4 in 7.4 h | 0.54 |

### mmfit

| Exercise | Sets | Recall | ±1 rep | Top 1 | Top 3 | Most often taken for |
| --- | --- | --- | --- | --- | --- | --- |
| dumbbell-bicep-curl | 118 | 100.0% | 100.0% | 90.7% | 100.0% | dumbbell-hammer-curl |
| dumbbell-lateral-raise | 112 | 100.0% | 100.0% | 94.6% | 100.0% | kettlebell-swing |
| dumbbell-lunge | 124 | 98.4% | 98.4% | 98.4% | 98.4% | - |
| dumbbell-overhead-tricep-extension | 128 | 100.0% | 100.0% | 96.9% | 100.0% | ez-bar-skull-crusher |
| dumbbell-shoulder-press | 120 | 100.0% | 100.0% | 99.2% | 99.2% | barbell-incline-bench-press |
| push-up | 130 | 97.7% | 93.8% | 97.7% | 97.7% | - |

### recofit_test

| Exercise | Sets | Recall | ±1 rep | Top 1 | Top 3 | Most often taken for |
| --- | --- | --- | --- | --- | --- | --- |
| barbell-bench-press | 2 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| barbell-overhead-press | 5 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| dumbbell-bicep-curl | 10 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| dumbbell-goblet-squat | 2 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| dumbbell-lateral-raise | 8 | 87.5% | 87.5% | 50.0% | 87.5% | dumbbell-rear-delt-fly |
| dumbbell-lunge | 7 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| dumbbell-overhead-tricep-extension | 4 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| dumbbell-rear-delt-fly | 8 | 100.0% | 87.5% | 87.5% | 100.0% | barbell-overhead-press |
| dumbbell-shoulder-press | 4 | 100.0% | 100.0% | 75.0% | 100.0% | barbell-overhead-press |
| dumbbell-single-arm-row | 2 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| dumbbell-tricep-kickback | 2 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| ez-bar-skull-crusher | 2 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| kettlebell-swing | 6 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| push-up | 7 | 100.0% | 85.7% | 100.0% | 100.0% | - |
| tricep-dip | 4 | 100.0% | 100.0% | 100.0% | 100.0% | - |

### vgym_test

| Exercise | Sets | Recall | ±1 rep | Top 1 | Top 3 | Most often taken for |
| --- | --- | --- | --- | --- | --- | --- |
| barbell-back-squat | 60 | 100.0% | 100.0% | 98.3% | 100.0% | pull-up |
| barbell-bench-press | 60 | 100.0% | 100.0% | 83.3% | 100.0% | barbell-incline-bench-press |
| barbell-bent-over-row | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| barbell-bicep-curl | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| barbell-deadlift | 60 | 100.0% | 98.3% | 100.0% | 100.0% | - |
| barbell-incline-bench-press | 60 | 100.0% | 100.0% | 98.3% | 100.0% | barbell-bench-press |
| barbell-overhead-press | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| barbell-romanian-deadlift | 60 | 98.3% | 98.3% | 98.3% | 98.3% | - |
| barbell-shrug | 60 | 100.0% | 98.3% | 100.0% | 100.0% | - |
| cable-face-pull | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| cable-rope-tricep-pushdown | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| dumbbell-bench-press | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| dumbbell-bicep-curl | 60 | 100.0% | 100.0% | 86.7% | 100.0% | barbell-bicep-curl |
| dumbbell-fly | 60 | 100.0% | 95.0% | 100.0% | 100.0% | - |
| dumbbell-front-raise | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| dumbbell-goblet-squat | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| dumbbell-hammer-curl | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| dumbbell-lateral-raise | 60 | 100.0% | 98.3% | 98.3% | 100.0% | dumbbell-rear-delt-fly |
| dumbbell-lunge | 60 | 98.3% | 91.7% | 98.3% | 98.3% | - |
| dumbbell-overhead-tricep-extension | 60 | 100.0% | 98.3% | 100.0% | 100.0% | - |
| dumbbell-rear-delt-fly | 60 | 98.3% | 96.7% | 98.3% | 98.3% | - |
| dumbbell-shoulder-press | 60 | 100.0% | 100.0% | 96.7% | 100.0% | dumbbell-bench-press |
| dumbbell-single-arm-row | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| dumbbell-tricep-kickback | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| ez-bar-skull-crusher | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| kettlebell-swing | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| lat-pulldown | 60 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| pull-up | 240 | 100.0% | 97.9% | 100.0% | 100.0% | - |
| push-up | 240 | 100.0% | 100.0% | 100.0% | 100.0% | - |
| seated-cable-row | 60 | 98.3% | 98.3% | 98.3% | 98.3% | - |
| tricep-dip | 120 | 99.2% | 98.3% | 99.2% | 99.2% | - |

### strict

| Exercise | Sets | Recall | ±1 rep | Top 1 | Top 3 | Most often taken for |
| --- | --- | --- | --- | --- | --- | --- |
| pull-up | 48 | 97.9% | 97.9% | 97.9% | 97.9% | - |
| push-up | 48 | 100.0% | 100.0% | 91.7% | 100.0% | tricep-dip |
| tricep-dip | 48 | 100.0% | 100.0% | 100.0% | 100.0% | - |

### openreal_test: what was taken for a set

| Activity | Bouts | Taken for a set | Hours | In the hourly rate |
| --- | --- | --- | --- | --- |
| arms frontal elevation | 10 | 10 | 0.06 | no |
| crouching | 10 | 10 | 0.08 | no |
| knees bend forward | 10 | 10 | 0.09 | no |
| arms lateral elevation | 10 | 9 | 0.07 | no |
| jumping jacks | 10 | 9 | 0.06 | no |
| unlabelled | 365 | 8 | 6.61 | no |
| reach heels backwards | 10 | 4 | 0.08 | no |
| jump up | 10 | 2 | 0.03 | no |
| jump front and back | 10 | 1 | 0.05 | no |
| knees to the breast | 11 | 1 | 0.02 | no |
| lateral bend, arm up | 20 | 1 | 0.07 | no |

### recofit_null: what was taken for a set

| Activity | Bouts | Taken for a set | Hours | In the hourly rate |
| --- | --- | --- | --- | --- |
| Dynamic Stretch (at your own pace) | 6 | 1 | 0.34 | yes |
| Jump Rope | 11 | 1 | 0.21 | yes |
| Non-Exercise | 264 | 1 | 3.68 | yes |

### Short sets (3 to 6 reps, not in the score)

| Short sets | Sets | Recall | ±1 rep | Exact reps | Top 1 | Hesitant model: recall | ±1 rep | Exact reps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short, all | 102 | 100.0% | 100.0% | 100.0% | 74.5% | 91.2% | 91.2% | 91.2% |
| short, with 3 reps | 34 | 100.0% | 100.0% | 100.0% | 76.5% | 91.2% | 91.2% | 91.2% |
| short, pull-up | 36 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| short, push-up | 24 | 100.0% | 100.0% | 100.0% | 79.2% | 100.0% | 100.0% | 100.0% |
| short, tricep-dip | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| short, barbell and others | 30 | 100.0% | 100.0% | 100.0% | 30.0% | 70.0% | 70.0% | 70.0% |
| short_real, all | 314 | 94.9% | 87.9% | 69.1% | 95.1% | 89.2% | 85.0% | 67.5% |
| short_real, with 3 reps | 88 | 89.8% | 83.0% | 69.3% | 90.6% | 80.7% | 76.1% | 68.2% |
| short_real, push-up | 13 | 100.0% | 100.0% | 76.9% | 100.0% | 76.9% | 76.9% | 53.8% |
| short_real, tricep-dip | 12 | 100.0% | 66.7% | 41.7% | 100.0% | 91.7% | 83.3% | 58.3% |
| short_real, barbell and others | 289 | 94.5% | 88.2% | 69.9% | 94.3% | 89.6% | 85.5% | 68.5% |

One or two reps logged as a set: 0 of 34. Swinging from the bar: shown as a set 2 of 16 times, logged 0 times.

### applewatch_gym_val (one person with a real Apple Watch, not in the score)

| Exercise | Sets | Recall | Known reps | Exact reps | ±1 rep | Rep MAE | Top 1 | Top 3 | Taken for |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **all sets** | 149 | 100.0% | 117 | 77.8% | 96.6% | 0.26 | 97.3% | 98.7% | - |
| **with a class** | 75 | 100.0% | 63 | 81.0% | 93.7% | 0.25 | 97.3% | 98.7% | - |
| barbell-incline-bench-press | 2 | 100.0% | 1 | 100.0% | 100.0% | 0.00 | 50.0% | 100.0% | barbell-bench-press |
| dumbbell-bicep-curl | 17 | 100.0% | 15 | 80.0% | 93.3% | 0.27 | 100.0% | 100.0% | - |
| dumbbell-lateral-raise | 2 | 100.0% | 2 | 50.0% | 50.0% | 1.00 | 100.0% | 100.0% | - |
| dumbbell-overhead-tricep-extension | 3 | 100.0% | 3 | 66.7% | 100.0% | 0.33 | 100.0% | 100.0% | - |
| dumbbell-shoulder-press | 5 | 100.0% | 4 | 100.0% | 100.0% | 0.00 | 100.0% | 100.0% | - |
| lat-pulldown | 7 | 100.0% | 7 | 85.7% | 85.7% | 0.29 | 100.0% | 100.0% | - |
| pull-up | 22 | 100.0% | 17 | 88.2% | 100.0% | 0.12 | 100.0% | 100.0% | - |
| seated-cable-row | 17 | 100.0% | 14 | 71.4% | 92.9% | 0.36 | 94.1% | 94.1% | dumbbell-bicep-curl |
| 30 Incline Dumbbell Bench Press (no class) | 14 | 100.0% | 9 | 55.6% | 100.0% | 0.44 | - | - | - |
| 45 Incline Dumbbell Bench Press (no class) | 3 | 100.0% | 2 | 100.0% | 100.0% | 0.00 | - | - | - |
| Close Grip Overhead Cable Tricep Ext (no class) | 1 | 100.0% | 1 | 0.0% | 100.0% | 1.00 | - | - | - |
| Dumbbell Wrist Curl (no class) | 4 | 100.0% | 4 | 75.0% | 100.0% | 0.25 | - | - | - |
| Machine Incline Bench Press (no class) | 3 | 100.0% | 3 | 100.0% | 100.0% | 0.00 | - | - | - |
| Machine Shoulder Press (no class) | 3 | 100.0% | 3 | 100.0% | 100.0% | 0.00 | - | - | - |
| Machine Tricep Extension (no class) | 10 | 100.0% | 7 | 100.0% | 100.0% | 0.00 | - | - | - |
| Mid Grip T bar rows (no class) | 4 | 100.0% | 4 | 75.0% | 100.0% | 0.25 | - | - | - |
| Preacher Curls (no class) | 6 | 100.0% | 6 | 66.7% | 100.0% | 0.33 | - | - | - |
| Single Arm Cable Lateral Raise (no class) | 12 | 100.0% | 7 | 42.9% | 100.0% | 0.57 | - | - | - |
| Single Arm Overhead Cable Tricep Ext (no class) | 14 | 100.0% | 8 | 87.5% | 100.0% | 0.12 | - | - | - |

### bigthree100_val (18 people, private use only, with a real Apple Watch, not in the score)

| Exercise | Sets | Recall | Known reps | Exact reps | ±1 rep | Rep MAE | Top 1 | Top 3 | Taken for |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **all sets** | 216 | 99.5% | 214 | 91.6% | 98.6% | 0.14 | 92.3% | 99.5% | - |
| **with a class** | 208 | 99.5% | 206 | 91.7% | 98.5% | 0.14 | 92.3% | 99.5% | - |
| barbell-back-squat | 72 | 100.0% | 70 | 97.1% | 98.6% | 0.04 | 94.4% | 100.0% | dumbbell-goblet-squat |
| barbell-bench-press | 72 | 100.0% | 72 | 90.3% | 98.6% | 0.26 | 100.0% | 100.0% | - |
| barbell-deadlift | 49 | 98.0% | 49 | 83.7% | 98.0% | 0.15 | 81.6% | 98.0% | barbell-romanian-deadlift |
| barbell-romanian-deadlift | 15 | 100.0% | 15 | 100.0% | 100.0% | 0.00 | 80.0% | 100.0% | barbell-deadlift |
| Deadlift, mixed (no class) | 8 | 100.0% | 8 | 87.5% | 100.0% | 0.12 | - | - | - |

### bigthree100_val_gym (18 people, private use only, with a real Apple Watch, not in the score)

| Exercise | Sets | Recall | Known reps | Exact reps | ±1 rep | Rep MAE | Top 1 | Top 3 | Taken for |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **all sets** | 216 | 100.0% | 214 | 91.1% | 98.1% | 0.21 | 92.3% | 100.0% | - |
| **with a class** | 208 | 100.0% | 206 | 91.3% | 98.1% | 0.22 | 92.3% | 100.0% | - |
| barbell-back-squat | 72 | 100.0% | 70 | 94.3% | 97.1% | 0.09 | 94.4% | 100.0% | dumbbell-goblet-squat |
| barbell-bench-press | 72 | 100.0% | 72 | 90.3% | 98.6% | 0.26 | 100.0% | 100.0% | - |
| barbell-deadlift | 49 | 100.0% | 49 | 85.7% | 98.0% | 0.41 | 81.6% | 100.0% | barbell-romanian-deadlift |
| barbell-romanian-deadlift | 15 | 100.0% | 15 | 100.0% | 100.0% | 0.00 | 80.0% | 100.0% | barbell-deadlift |
| Deadlift, mixed (no class) | 8 | 100.0% | 8 | 87.5% | 100.0% | 0.12 | - | - | - |

### bigthree100_test (18 people, private use only, with a real Apple Watch, not in the score)

| Exercise | Sets | Recall | Known reps | Exact reps | ±1 rep | Rep MAE | Top 1 | Top 3 | Taken for |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **all sets** | 215 | 100.0% | 214 | 88.8% | 96.7% | 0.30 | 89.7% | 100.0% | - |
| **with a class** | 204 | 100.0% | 203 | 89.2% | 96.6% | 0.31 | 89.7% | 100.0% | - |
| barbell-back-squat | 72 | 100.0% | 72 | 90.3% | 94.4% | 0.22 | 93.1% | 100.0% | dumbbell-goblet-squat |
| barbell-bench-press | 71 | 100.0% | 71 | 90.1% | 98.6% | 0.27 | 94.4% | 100.0% | barbell-incline-bench-press |
| barbell-deadlift | 45 | 100.0% | 45 | 84.4% | 95.6% | 0.58 | 88.9% | 100.0% | barbell-romanian-deadlift |
| barbell-romanian-deadlift | 16 | 100.0% | 15 | 93.3% | 100.0% | 0.07 | 56.2% | 100.0% | barbell-deadlift |
| Deadlift, mixed (no class) | 11 | 100.0% | 11 | 81.8% | 100.0% | 0.18 | - | - | - |

### bigthree100_test_gym (18 people, private use only, with a real Apple Watch, not in the score)

| Exercise | Sets | Recall | Known reps | Exact reps | ±1 rep | Rep MAE | Top 1 | Top 3 | Taken for |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **all sets** | 215 | 100.0% | 214 | 89.7% | 97.2% | 0.29 | 89.2% | 100.0% | - |
| **with a class** | 204 | 100.0% | 203 | 90.6% | 97.0% | 0.29 | 89.2% | 100.0% | - |
| barbell-back-squat | 72 | 100.0% | 72 | 91.7% | 95.8% | 0.19 | 93.1% | 100.0% | dumbbell-goblet-squat |
| barbell-bench-press | 71 | 100.0% | 71 | 90.1% | 98.6% | 0.27 | 95.8% | 100.0% | barbell-incline-bench-press |
| barbell-deadlift | 45 | 100.0% | 45 | 91.1% | 95.6% | 0.51 | 84.4% | 100.0% | barbell-romanian-deadlift |
| barbell-romanian-deadlift | 16 | 100.0% | 15 | 86.7% | 100.0% | 0.13 | 56.2% | 100.0% | barbell-deadlift |
| Deadlift, mixed (no class) | 11 | 100.0% | 11 | 72.7% | 100.0% | 0.27 | - | - | - |
