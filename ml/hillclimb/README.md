# Hillclimb benchmark

Streams recordings through the live Swift detector and the Core ML model, the way the watch runs them, and boils the
result down to one score. [LEADERBOARD.md](LEADERBOARD.md) ranks every run. The formula and the gates come from
[CONTRACT_V4_HILLCLIMB.md](../../docs/CONTRACT_V4_HILLCLIMB.md).

## Commands

Run them in `ml/`.

```sh
# Tuning. Never opens MM-Fit or another test stream. About a minute.
uv run python hillclimb/eval_e2e.py --tag my-idea --checkpoint checkpoints/my-idea.pt --mlpackage auto --val-only --skip-tests

# The full benchmark for a finished model, with the Swift and Python tests that its gates need.
uv run python hillclimb/eval_e2e.py --tag my-idea --checkpoint checkpoints/my-idea.pt --mlpackage auto --notes "What changed"

# A change to the Swift detector that is not in Packages/SharedCore yet.
uv run python hillclimb/eval_e2e.py --tag my-dsp --sharedcore /path/to/SharedCore --val-only --skip-tests
```

- `--mlpackage auto` converts the checkpoint in a temporary folder. Without it the package in the watch app is scored,
  and the run fails its gates if that is not the same model as the checkpoint.
- `--skip-tests` saves some minutes. A full run without tests cannot become champion, a validation run can.
- `--no-record` leaves the leaderboard alone.
- `--jobs 3` replays three recordings at once instead of one on every core. Slower, same result, and the Mac stays usable.
- Several agents may run it at once. Everything the detector reported is kept in `runs/<time>-<tag>/`.

**Choose with `--val-only` and confirm with a full run.** MM-Fit is about a third of the full score. Whoever tries ten models on
the full benchmark and keeps the best has picked that model with MM-Fit, which the contract forbids.

## Streams

`prepare_streams.py` builds them once into `streams/`. `eval_e2e.py` does it if they are missing.

| Stream | What | Hours | Sets with a class | Used by |
|---|---|---|---|---|
| `mmfit` | all 21 MM-Fit workouts, both wrists, rest included | 27.4 | 732 | full |
| `recofit_test` | whole workouts of the 14 RecoFit people train.py holds out | 9.8 | 73 | full |
| `recofit_null` | the same people's stretches without exercise | 7.5 | - | full, listed only |
| `openreal_test` | 11 people from WISDM and RealDISP: eating, typing, sport, cardio | 16.4 | - | full |
| `recofit_val`, `openreal_val` | other people of the same datasets | 14.0, 17.7 | 101, - | `--val-only` |
| `bigthree100_val`, `_val_gym` | 18 people of BigThree100 under a barbell, as recorded and with a walk up to the bar. Private, in `data/private_noncommercial/` | 4.0, 5.7 | 208 | both, listed only |
| `bigthree100_test`, `_test_gym` | 18 other people. `phaseg_streams.py --test` and then `--bigthree100-test`, once for a locked model | 4.2, 6.0 | 204 | full, listed only |
| `strict` | made-up strict push-ups, pull-ups and dips, holds, everyday motion | 2.7 | 144 | both |
| `vgym_test`, `vgym_val` | `data/virtual_gym/episodes_{test,val}` | | | once they exist |

- RecoFit comes cut at every label. The pieces join up without a gap, so these are real workouts with real pauses, not
  clips padded with silence as in Wave 6A.
- MM-Fit's bicep curls alternate between the arms and its labels count both, so each wrist is held to half of the
  label. `prepare_streams.py` has the evidence.
- **StrengthSense is not here.** Its data use agreement allows non-commercial research in Europe only. See
  `kinetix_ml/real_datasets.py`, which also lists the licence of what is used instead.
- `strict` is the same in both kinds of run, so it is not held out.

Another tool can add a stream by writing `<prefix>.f32` and `<prefix>.json`. The top of `corpus.py` has the format.

## Your own watch recordings

```sh
uv run python hillclimb/finetune_watch.py --watch-dir data/watch             # learn, check, report
uv run python hillclimb/finetune_watch.py --watch-dir data/watch --install   # and put it in the watch app if it passes
```

Copy the `kinetix-workout-*.csv` and `kinetix-imu-*.csv` files that the iPhone received into `ml/data/watch/` first. The
command starts from `checkpoints/encoder.pt`, replays windows of other people so that it forgets nothing, and compares
old and new with `--val-only`. It installs only what passes that, the Core ML gates and all Swift tests, and it keeps the
model it replaces. Its first run builds `replay/finetune.npz` from the training corpus, which takes about half an hour and
several gigabytes of memory when that corpus is not cached in `/tmp`. `--dry-run` only reads the files and takes ten steps.

## Training on the new real data

`load_all_extra_real(public_dir)` returns only people from the training split. Use `split="val"` to pick a checkpoint.
Do not pass the result through `split_by_group`, because it is already divided. `train.py` needs entries for `wisdm`
and `realdisp` in `SOURCE_WEIGHT`. Keep `--seed 0` for RecoFit: any other seed divides the people differently, puts
test people into training, and fails a gate.

## What the numbers mean

- **Recall.** A set is found when one event covers at least 40% of it. An event stands for one set at most.
- **±1 rep and top 1** are over *all* sets. A set that was missed is also counted wrong and named wrong.
- **RecoFit E2E** is the mean of recall, ±1 rep and top 1.
- **VGym 31 top 1** counts every exercise alike, however many sets of it there are.
- **False alarms** are events that stand for no set and lie mostly outside sets. The rate is per hour without sets. The
  score uses the mean of the rates for MM-Fit, RecoFit and everyday life.
- **Drills are left out of the everyday rate.** RealDISP is mostly bouts of 20 repetitions back to back, and a rate for
  that describes no hour of anybody's life. The breakdown lists how many the detector took for sets.
- **Holds opened** is the share of planks, hangs and supports in `strict` during which the watch showed a set in
  progress. The Virtual Gym's own holds are in the JSON.
- **Few-shot** is the accuracy of naming a set by one earlier set of the same person. It counts once 30 sets are behind
  it. RecoFit's held-out people have 5, each of which would move the score by a whole point, so theirs is only listed
  under `windows` in the JSON.
- **Coverage** is how much of the score has data behind it. The weight of what is missing goes to the rest. Runs with
  more coverage rank higher, so leaving out a stream never helps.
- **How much is a real difference?** One RecoFit set is worth 0.3 points and one MM-Fit set 0.04. Gains below about a
  point need a look at the breakdown before anybody believes them.
- **Gates**: package at most 3.5 MB, at most 0.5 ms a window (median, with copying in and out), within 0.01 of PyTorch,
  the watch's interface unchanged, no test people in training, Swift and Python tests pass.

## The Phase E champion (`phasee-champion-hc4`) - SHIPPED IN THIS REPOSITORY

`models/ExerciseEncoder.mlpackage` ships the commercially permissive **Phase E** physics SE-Res2TCN (`1.89 MB`, `0.28 ms`, max diff `0.003` vs PyTorch) trained strictly on our MuJoCo Virtual Gym, RecoFit (CDLA-Permissive-2.0), WISDM (CC-BY-4.0), and RealDISP (CC-BY-4.0).

## Phase G (`phaseg-bigthree100`) - NOT SHIPPED (NON-COMMERCIAL RESEARCH REFERENCE ONLY)

**Not included in `models/ExerciseEncoder.mlpackage`.** Phase G was a private non-commercial experiment using [BigThree100](https://digital-media-lab.uni-bremen.de/BigThree100/), whose terms allow "non-commercial research and private purposes" only. No BigThree100 data or Phase G weights are distributed in this repository.

`candidates/phaseg_champion.pt` is Phase F's wider Res2TCN (3.23 MB, 0.34 ms, at most 0.003 from PyTorch). It is an average of the Phase E
champion, the Phase F candidate and three students that saw 62 real people with an Apple Watch under a barbell. `train_phaseg.py` has the recipe.
The blind run was made once, after everything was fixed.

| | `phasee-champion-hc4` | `phaseg-bigthree100` |
|---|---|---|
| Validation score | 97.03 | 97.07 |
| **Blind score** | 95.50 | **96.05** |
| MM-Fit: recall, ±1 rep, exact, top 1 | 99.3%, 98.5%, 85.1%, 96.2% | 99.3%, 98.6%, 86.1%, 96.3% |
| RecoFit test: E2E, false alarms an hour | 95.4%, 0.67 | 95.4%, 0.40 |
| **BigThree100, 18 blind people: top 1, ±1 rep, exact** | 48.0%, 95.8%, 87.4% | **89.7%**, 96.7%, 88.8% |
| Reps left against the trainers' rating, blind: MAE, r | 2.19, 0.24 | 1.52, 0.34 (from the Swift fix below) |

- **Validation is a tie.** 0.04 points are nothing (see above, one set is 0.3). What is new is the barbell.
- **Of 72 squats by 18 people the old champion called 49 goblet squats.** The simulator's elbows are not where people have them. 120 steps
  of training on real people were enough to put that right.
- **Standard and Romanian deadlifts with an empty bar can hardly be told apart at the wrist.** With weight on the bar all 33 validation sets are
  named right. Every mistake is with the empty bar, which has no plates to stand on the floor with. Romanian ones are right in 9 of 16 blind sets.
- **Every real bench press here is flat**, so a real press looks flat to the model. The simulator's inclined ones are drawn 1.6 times as often
  and get 0.5 on their logit. One of the Apple Watch person's two inclined sets is still called flat.
- **Real sets of 3 reps are found a little less often** (`short_real`: 90% against 94%, four sets), because the activity went down by 0.15 and
  "null" up by 0.4 for fewer false alarms. AUROC has not moved, so this is a trade and no gain.
- **There is next to no rest in BigThree100.** The files begin 0.6 s before the first rep and end 1.5 s after the last.
- `verify_axes.py --phase-g` checks the wrist: right, crown to the elbow, all 98 people. The trainers and the signal count the same reps in 98% of the sets.

### Reps left, against real ratings for the first time

`phaseg_effort.py` compares `RIREstimator` with the trainers' 1 to 10. Sets of up to 7 reps came out well (rank correlation 0.74 on 20 training
sets, 0.63 on 8 of validation). Over all sets the estimate was **worse than saying the same for everybody**, and it still is (validation 1.89 before,
1.48 now, 0.86 for a constant). Most of the error was one mistake: speed at the end was compared with the best two reps of the *whole* set, and the best
two of forty are fast by chance. `VelocityEstimator.velocityLoss` now looks for them among the first five. Sets of up to 7 reps are measured as
before. Easy sets that seemed to lose 20% of their speed fell from 41 to 29 of 165, hard ones stayed at 12 of 18.

- **Failure cannot be judged from this.** 14 of 1166 sets were rated 9 or more: 5 of 7 found in training, 1 of 4 in validation, 0 of 3 blind.
- **What was tried and left alone:** a floor under the loss of speed, a higher loss at failure for presses, a median over the last three reps. All of
  them lower the error by calling more sets easy, which most of these are, and cost the hard ones.
- The codebook warns against reading `Intensity` as reps in reserve. Nobody asked the lifters, and nobody went on to failure.

## The Phase E champion (`phasee-champion-hc4`), the best one without BigThree100

`candidates/phasee_champion.pt` is a physics
SE-Res2TCN (`1.89 MB`, `0.28 ms`, max diff `0.003` vs PyTorch) paired with the co-tuned Swift `RepEnds` detector. It
scored **95.50** on the blind full benchmark (**97.03** validation) with all gates passing: **100.0% recall / 97.3% top-1
/ 76.1% exact reps** on real Apple Watch gym sets, **99.3% recall / 98.5% ±1 / 85.1% exact / 96.2% top-1** on blind
MM-Fit, **95.4% E2E / 0.67 false alarms/h** on blind RecoFit, **99.3% exact reps** on strict fixed-hand lifts, and
**0.00/h** everyday false alarms.

- **Three of the false alarms in `recofit_val` are real reps under a wrong label** (file 57 at 1140 s and 1356 s, file 102 at
  1594 s). All models report them, so 0.29 an hour is the validation floor.
- **Previous champion backup:** `candidates/phasec_champion_backup.pt`.

## Phase F (`phasef-res2tcn-candidate`, not shipped)

`candidates/phasef_candidate.pt` did not beat the champion on `--val-only` (96.63 against 97.03), so it was not installed and the
blind benchmark was not run. `train_phasef.py` has the whole story. What the next round should know:

- **Flat against inclined bench is a matter of shares.** Among simulated windows the champion saw four inclined presses for every flat
  one. `distill_champion.py calibrate --class-shift '{"barbell-bench-press": 1.0}'` on the champion puts flat presses from 82% to 97%
  in the Virtual Gym, costs inclined ones nothing and scores 97.09 on `--val-only`. `train_phasef.py bias` finds more of the kind.
- **Strict pull-ups of 5 to 7 degrees and swings look the same in one window.** How sure a model is of them depends on how often it has
  seen each. `train_phasef.py margin` checks ten seeds of the gate and not just the one in `test_pipeline.py`.
- **`RepEnds` has nothing left to tune.** Some 70 changes were tabulated over `recofit_val`, the Apple Watch and `vgym_val`. All that touch
  more than a handful of sets break more than they mend.
- **97.9 is about the most that `--val-only` can give.** Three false alarms and several rep counts in `recofit_val` are wrong labels.
- **One run is not enough to choose by.** Compare with `phased_dev.py` first.
- **`avg_pool1d` on a slice of a transposed tensor is wrong on Apple's GPUs**, silently. Validation windows are such tensors.

## Files

| File | |
|---|---|
| `eval_e2e.py` | runs everything and writes the leaderboard |
| `scoring.py` | matching, false alarms, composite, gates, ranking |
| `prepare_streams.py`, `corpus.py` | build and read streams |
| `strict_suite.py` | the made-up strict sets and holds |
| `verify_axes.py` | checks the wrist frame of the new datasets against MM-Fit's watches, writes `axis_report.json` |
| `distill_champion.py` | Phase C: trains, averages and calibrates the champion |
| `phased_curriculum.py`, `train_phased.py` | Phase D: whole RecoFit workouts, warm-up drills, short sets, and training on them |
| `phasee_curriculum.py`, `phasee_corpus.py`, `train_phasee.py` | Phase E: loaded arms, slow reps, exercise without a class, and training on them |
| `phasef_curriculum.py`, `phasef_corpus.py`, `train_phasef.py` | Phase F: strict pull-ups, heavy barbells, shares put right, wider networks |
| `train_phaseg.py`, `phaseg_streams.py`, `phaseg_dev.py` | Phase G: real barbells of BigThree100. Private use only |
| `phaseg_effort.py` | reps left as the watch guesses them, against the trainers' ratings |
| `phased_dev.py` | compares candidates on repeats of the validation streams, which is less noisy than one run |
| `finetune_watch.py` | personal fine-tuning on exports of the watch app |
| `swift_replay/` | `KinetixReplay`, which links the live `Packages/SharedCore` |
