# CONTRACT V4 — Virtual Gym Training Environment & Automated Hillclimb

> **Goal:** Push Kinetix's real-world Apple Watch strength detection accuracy, rep counting precision, and false-positive rejection as close to 100% as physically possible across all 31+ lifts — including strict/slow fixed-hand lifts (pull-ups, chin-ups, push-ups, dips) — using a physically grounded **MuJoCo 3D Virtual Gym Environment**, expanded open-license real wrist IMU corpora, upgraded Swift signal processing, and multi-round neural architecture + distillation hillclimbing.

---

## 1. Frozen Watch & CoreML Interface (`CONTRACT_V2` Invariants)

Every hillclimb candidate MUST preserve 100% drop-in compatibility with `Apps/KinetixWatch`:
- **Sampling rate:** `50.0 Hz`
- **Canonical wrist frame:** Left wrist, crown right (`+X` toward hand, `+Y` toward pinky, `+Z` out of watch face). Right-wrist recordings MUST be mirrored into this canonical frame (`y -> -y`, `gx -> -gx`, `gz -> -gz` or exact physical wrist mirror verified on gravity + motion!).
- **Channel order (9 channels):** `[ax, ay, az, gx, gy, gz, grav_x, grav_y, grav_z]`
- **Core Motion sign convention:** `raw_accel = gravity + userAcceleration` (`[0, 0, 0]` in free fall), so `userAcceleration = -true_linear_acceleration_in_g`, and `gravity` points toward Earth's center (`-Z_world`) in the wrist frame (`||grav|| == 1.0`).
- **CoreML Tensor Contract (`Apps/KinetixWatch/Resources/ExerciseEncoder.mlpackage`):**
  - Input: `imu_window` (`Float32`, shape `[1, 9, 128]`)
  - Outputs:
    - `class_logits` (`Float32`, shape `[1, 32]`) matching `Apps/KinetixWatch/Resources/class_labels.json`
    - `embedding` (`Float32`, shape `[1, 64]`, L2-normalized)
    - `active_prob` (`Float32`, shape `[1, 1]`, range `[0, 1]`)
- **Hard Watch Deployment Gates:**
  - Package size: `<= 3.5 MB` (target `<= 2.5 MB`)
  - Mac M5 CoreML latency: `<= 0.5 ms / window`
  - PyTorch vs CoreML max absolute difference across `class_logits`, `embedding`, `active_prob`: `< 0.01`
  - All `SharedCore` Swift tests and `ml/` pytest tests MUST pass with 0 failures.

---

## 2. Scientific Anti-Leakage Rules (NON-NEGOTIABLE)

1. **MM-Fit (`ml/data/public/mmfit/mm-fit.zip`) is STRICTLY BLIND ZERO-SHOT TEST ONLY.**
   - NEVER train on MM-Fit, NEVER use MM-Fit for checkpoint selection / early stopping, NEVER fit thresholds to MM-Fit.
   - MM-Fit has no stated redistribution license for training weights AND serves as our uncorrupted real smartwatch oracle (21 sessions, 27h, 732 real sets across 6 lifts).
2. **All other datasets MUST be split strictly by person/subject/lifter (`group`)** so no human or virtual lifter ever appears in both train and val/test.
3. **Model selection / early stopping / threshold tuning** uses ONLY validation splits (`recofit val`, `strengthsense val`, `vgym val`, `synthetic val`).

---

## 3. Virtual Gym 3D Physics Environment (`ml/src/kinetix_ml/virtual_gym/`)

Owned by **Agent HC-1** (and consumed by all Phase B hillclimb rounds):

### Architecture
- Built on **MuJoCo 3.x** (`mujoco>=3.9,<4` native arm64 macOS) with an articulated 3D human musculoskeletal proxy + physical gym apparatus + **compliant soft-tissue watch strap mount** on the distal wrist.
- Physical apparatus & contact dynamics:
  - Overhead pull-up bar (compliant grasp, swing/pendulum recoil, strict + kipping + wide + overhand + chin-up + neutral + weighted + dead hang + swaying hang)
  - Parallel dip bars & rings (compliant grasp, lean variation, dip support hold)
  - Floor contact (push-ups: standard, wide, diamond, incline, decline, handles/fists, knee, slow/shallow 6–15° tilt, planks + shifting planks)
  - Barbell + plates (inertia, unrack/walkout/rerack, floor contact impact on deadlifts)
  - Dumbbells & kettlebell (bilateral stabilization wobble, pronation/supination roll)
  - Cable stack / pulley (directional tension line)
- **Full Realistic Workout Episode Generator:**
  - Not just trimmed reps: simulates walk-in → setup/unrack/grip → set with **fatigue dynamics** (concentric velocity decay, sticking-point pauses, 4–12 Hz physiological tremor, rep-to-rep tempo drift & asymmetry) → rerack/step-down → rest & **25+ gym/daily hard negatives** (walking, jogging, plate loading, phone scrolling, checking watch, wiping sweat, drinking water, tying shoes, clapping, waving, planks, dead hangs, swaying hangs, stretching).
- **Virtual Watch Sensor Model:**
  - 200 Hz MuJoCo physics step → realistic Core Motion `CMDeviceMotion` complementary/attitude gravity estimator + MEMS gyro bias drift + white noise + watch strap spring-damper compliance + watch roll/pitch/position offset randomization + left/right wrist & crown orientation → decimated to `50 Hz`.

### Public Python Contract
```python
# ml/src/kinetix_ml/virtual_gym/__init__.py
def generate_virtual_gym_dataset(
    out_dir: Path,
    lifters: int = 600,
    seed: int = 42,
    workers: int | None = None,
) -> dict: ...

def load_virtual_gym_recordings(
    cache_dir: Path,
    split: str | None = None,  # "train" | "val" | "test" | None (all)
) -> list[Recording]: ...

def export_virtual_gym_replay_streams(
    cache_dir: Path,
    out_prefix: Path,          # writes <out_prefix>.f32 and <out_prefix>.json
    split: str = "test",
) -> Path: ...
```
- **Cache Location:** `ml/data/virtual_gym/` (gitignored).
- **Visual Preview Artifact:** `ml/reports/virtual_gym_preview.png` (3D MuJoCo renders + simulated Apple Watch IMU traces across key exercises).
- **Strict Split Guarantee:** `train` (80% lifters), `val` (10% lifters), `test` (10% lifters) — disjoint `group` IDs (`vgym-lifter-XXXX`).

---

## 4. Open-License Real-World Datasets (`ml/src/kinetix_ml/real_datasets.py`)

Owned by **Agent HC-2**:
- **StrengthSense is EXCLUDED** (its Zenodo DUA restricts usage to non-commercial European research despite its CC-BY-4.0 metadata tag).
- **WISDM (UCI, CC-BY-4.0):** 44 usable Wear OS smartwatch subjects, 39.4 hours of everyday daily-life hard negatives (walking, jogging, stairs, eating, drinking, typing, clapping, sitting, standing, playing catch).
- **RealDISP (UCI, CC-BY-4.0):** 17 subjects, 45.5 hours of dual-forearm warm-ups & cardio (cycling, running, elliptical, rowing machine, jumping jacks, stretching).
- **Strict subject-disjoint splits:** `load_all_extra_real(public_dir, split="train"|"val"|"test")` returns already-split recordings (`source="wisdm"` / `source="realdisp"`). Do NOT re-split via `split_by_group`. Keep `--seed 0` for RecoFit so test subjects remain strictly disjoint.
- **Public Python Contract:**
```python
def load_all_extra_real(public_dir: Path, split: str = "train") -> list[Recording]: ...
```

---

## 5. Permanent End-to-End Hillclimb Benchmark & Leaderboard (`ml/hillclimb/`)

Owned by **Agent HC-2** (used by ALL hillclimb agents!):
- **Swift Replay Runner:** `ml/hillclimb/swift_replay/` (SwiftPM executable linking `Packages/SharedCore`, compiling `.mlpackage -> .mlmodelc` cleanly on demand, streaming `.f32`/`.json` recordings through the LIVE `MotionDetectionPipeline` + `CoreMLInferenceBackend` + `RepCounter`!).
- **Single Evaluation Entrypoint:**
  ```bash
  cd ml && uv run python hillclimb/eval_e2e.py --tag <run_tag> --checkpoint checkpoints/encoder.pt
  ```
- **Streams Evaluated End-to-End:**
  1. `mmfit` — ALL 21 blind real smartwatch sessions (27h, 732 sets)
  2. `recofit_test` — Held-out RecoFit real subjects + full non-exercise false-positive check
  3. `strengthsense_test` — Held-out StrengthSense real wrist subjects (push-ups, squats, daily hard negatives)
  4. `vgym_test` — Held-out MuJoCo 3D Virtual Gym full episodes (all 31 lifts + strict sub-8° pull-ups/chin-ups/push-ups/dips + 25 hard negatives)
  5. `strict` — Analytical standing-to-standing stress suite (144 strict push-up/pull-up/dip sets + hard negatives)
- **Leaderboard Output:** `ml/hillclimb/leaderboard.json` (append-only array of run objects with full breakdown + `composite_score` 0..100 + `gates_passed: bool` + git/file notes) and `ml/hillclimb/LEADERBOARD.md` (human-readable ranked table!).

### Composite Hillclimb Score (`0..100`)
```
composite_score = 100 * (
    0.30 * mmfit_e2e_score        # mean(set_recall, within_1_rep, set_top1, pushup_top1)
  + 0.20 * real_heldout_score     # mean(recofit_test_e2e, strengthsense_test_e2e)
  + 0.25 * vgym_all31_score       # mean(vgym_all31_set_top1, strict_fixed_hand_recall, strict_fixed_hand_within_1_rep)
  + 0.15 * fp_suppression_score   # exp(-0.5 * mean_fp_per_hour_real) * (1 - hold_false_open_rate)
  + 0.10 * few_shot_score         # mean(mmfit_few_shot, recofit_few_shot, vgym_few_shot)
)
```
*(If a dataset stream isn't yet present, e.g. `vgym_test` during Round 0 before HC-1 finishes, `eval_e2e.py` computes both the full score when available and re-normalizes cleanly while clearly flagging which streams ran.)*
