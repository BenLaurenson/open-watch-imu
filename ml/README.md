# Kinetix ML

Trains the exercise model that runs on the watch and exports it to Core ML. It takes 2.56 s of 50 Hz wrist
motion and returns scores for 31 lifts plus "null", a 64-number movement embedding, and the probability that
the wearer is lifting. The interface is section 2 of
[CONTRACT_V2_MOTION_SYNC.md](../docs/CONTRACT_V2_MOTION_SYNC.md).

## Retrain on your own watch

You need [uv](https://docs.astral.sh/uv/) and a Mac. Record sets with the IMU recorder on the watch, then put
the CSV files in `data/watch/`. Record in several sessions, because whole files are held back for testing.

```sh
cd ml
uv run python -m kinetix_ml.train --watch data/watch --recofit data/public/recofit
uv run python -m kinetix_ml.evaluate --mmfit data/public/mmfit
uv run python -m kinetix_ml.export_coreml
```

**This trains the small first network and not the one that ships.** The first command replaces
`checkpoints/encoder.pt` and the last one the model in the app, and the small network names only half of the
Virtual Gym's sets correctly. To try it without replacing anything, pass `--out` to `train` and `--checkpoint` and
`--out` to `export_coreml`. The recipe of the shipped model is at the top of
[distill_champion.py](hillclimb/distill_champion.py). It cannot read `data/watch/` yet.

Training takes about 15 minutes on an M5. Every dataset flag is optional, and simulated lifters are always
included. When several sources have the same exercise, your watch counts three times as much as each of the
others. The export writes `ExerciseEncoder.mlpackage` and `class_labels.json` to
`models/`, but only if the new package agrees with PyTorch.

`uv run pytest` checks the pipeline and the exported files. It needs no downloads.

## Data

| Source | Put it in | Used for |
|---|---|---|
| Simulated lifters | generated | training, all 31 lifts |
| Virtual Gym, 600 lifters in MuJoCo | `data/virtual_gym/`, generated | training on 480 of them, all 31 lifts |
| [RecoFit](https://github.com/microsoft/Exercise-Recognition-from-Wearable-Sensors), `exercise_data.50.0000_singleonly.mat` | `data/public/recofit/` | training, 15 lifts and most of the null data |
| WISDM and RealDISP, see `real_datasets.py` | `data/public/wisdm/`, `data/public/realdisp/` | training, everyday motion and cardio |
| [MM-Fit](https://mmfit.github.io), `mm-fit.zip`, no need to unpack | `data/public/mmfit/` | testing only |
| BigThree100, 101 people with an Apple Watch under a barbell | `data/private_noncommercial/` | training on 62 people, **private use only** |
| Kinetix Watch CSVs | `data/watch/` | training, once you have some |

**The bundled model (`models/ExerciseEncoder.mlpackage`) is commercially permissive (Phase E, `1.89 MB`, `95.50` blind).** It trains only on our MuJoCo Virtual Gym, RecoFit (CDLA-Permissive-2.0), WISDM (CC-BY-4.0), and RealDISP (CC-BY-4.0). BigThree100 is refused by default (`allow_noncommercial=False`) and is never included in the public weights.

**Licences.** RecoFit is CDLA-Permissive-2.0, which puts no conditions on trained models. WISDM and RealDISP are
CC-BY-4.0. MM-Fit states no licence for its sensor data, so the shipped model never trains on it. `train --mmfit` exists for private
experiments. Do not publish weights made with it unless the authors agree.

## How good is the shipped model?

**These are the numbers of Phase C.** Those of today's model are in [hillclimb/README.md](hillclimb/README.md): 96.05 on the full benchmark.

It was a Conv-Conformer (`conv_conformer`) that learned from the best models of three families. All scores are for people
it did not train on, and come from one run of the [full benchmark](hillclimb/README.md): recordings stream through the
live Swift detector and the Core ML package, as on the watch. The model was chosen on validation people before that run.

| | Before (Round 0) | Now |
|---|---|---|
| **MM-Fit, 732 sets on real watches** | | |
| Sets found | 97.1% | 97.7% |
| Reps right to within one, exactly | 92.5%, 68.2% | 96.4%, 79.5% |
| Right exercise, in the top 3 | **96.2%**, 97.1% | 93.2%, 97.7% |
| Push-ups named right | 99.2% | 98.5% |
| Sets found, with 498 sets of exercises that have no class | **96.6%** | 95.4% |
| False sets per hour | 0.59 | 0.49 |
| **RecoFit, 73 sets** | | |
| Sets found, reps within one, right exercise | 94.5%, 83.6%, 87.7% | 98.6%, 91.8%, 90.4% |
| Sets found, with 67 sets of exercises that have no class | 94.3% | 96.4% |
| False sets per hour | 2.68 | 1.07 |
| **Everyday life and cardio**, false sets per hour | 4.51 | 0.00 |
| **Virtual Gym**, right exercise, mean of the 31 lifts | 50.6% | 98.9% |
| **Made-up strict push-ups, pull-ups and dips** found | 87.5% | 91.0% |
| Planks, hangs and supports that opened a set | 20% | 8% |
| Benchmark score | 77.8 | 91.7 |

- **Part of the gain is the detector's.** Round 0 ran with an older Swift detector and was not run again. On validation
  people, where both models were scored with today's detector, the score is 82.5 for the old model and 91.6 for the new
  one. There RecoFit is a tie: 94.4% against 94.7%, and 95.4% of all sets found by either. What the new model adds is the
  lifts that the old one hardly knew and fewer false sets.
- **It names some real lifts worse than before.** In MM-Fit, lateral raises fell from 99% to 88% (some are called
  kettlebell swings) and dumbbell curls from 81% to 76% (hammer curls). The right name is nearly always in the top 3, and
  the watch settles close calls with the routine and the personal cache.
- **MM-Fit is the number to trust.** It is the only test on real wrist watches. It is not perfectly blind: its average
  wrist angles were used to work out RecoFit's axes, and its wobble to size the simulator's. It covers 6 of the 31 lifts.
- **16 lifts have only ever been simulated**, including the pull-up, back squat, deadlift, Romanian deadlift, incline
  press and hammer curl. Their scores show that they can be told apart in principle, not how well they work on a person.
  The Virtual Gym's test lifters come from the same simulator as its training lifters. Record these first.
- The strict sets and holds are the same in validation, so they are no blind test.

### Push-ups, pull-ups and dips

The hand stays put, so a watch sees almost nothing but the forearm tilting, by 6 to 40 degrees. `benchmark.py` tests
these with signals written apart from the training simulators.

| 40 made-up sets of each | Average `active_prob` | Right lift, per set |
|---|---|---|
| Push-up, standard, wide, diamond | 1.00, 0.99, 1.00 | 100%, 93%, 100% |
| Push-up, slow with 8 to 15 degrees of tilt | 0.96 | 100% |
| Push-up on handles | 1.00 | 53% |
| Pull-up, overhand, wide, chin-up, neutral | 0.99, 0.98, 0.97, 0.98 | 100% each |
| Pull-up, strict with 6 to 12 degrees of tilt | 0.91 | 100% |
| Dip on parallel bars | 1.00 | 38% |
| Plank, dead hang, dip support | 0.01 each | - |

- **Pull-ups that tilt the forearm by only 5 to 7 degrees are often missed.** A body that swings on the bar looks the
  same, above all in a chin-up grip. The strict suite finds 73% of its pull-ups and all of its push-ups
  and dips.
- One in seven windows of a steady 5 to 7 degree swing still looks like lifting to the model. It was two in three
  before. The detector then rejects a swing by its even rhythm, but the watch may show a set for a few seconds.
- **No pull-up here comes from a person.** None of the public datasets has any.
- Push-ups on handles or fists turn the wrist exactly as dips do, so these two are found but often swapped.
- Bench dips look like close-hand push-ups. They have a catalog entry of their own and are left out of training.

## Good to know

- **RecoFit's band is moved to the wrist in software.** It sat near the elbow, where a push-up swings it several
  times as far as a watch. `move_along_forearm` corrects acceleration with the gyro. Forearm roll stays
  approximate, because skin near the elbow turns less than the wrist.
- **Signs follow Core Motion.** `userAcceleration` is the negative of true acceleration. `datasets.py` flips
  Android data to match.
- **Weights are 16-bit, arithmetic is 32-bit.** With 16-bit arithmetic the logits drift about 0.03 from
  PyTorch's, over the 0.01 limit. The bundled Phase E package (`models/ExerciseEncoder.mlpackage`) is 1.89 MB and takes 0.28 ms a
  window on Apple Silicon CPU. The model runs on the CPU, not the Neural Engine.
- **To add a lift**, append its catalog id to `labels.py`, describe its two end poses in
  `synthetic_bootstrap.py`, and retrain. Recorded exercises without a class still teach the model what lifting
  looks like.
