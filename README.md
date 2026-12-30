# Open Watch IMU

**Open-source Apple Watch strength-training exercise detection, rep counting, velocity/RIR estimation, MuJoCo 3D Virtual Gym, and CC0 Public Domain wrist IMU dataset.**

![Automatic Watch Detection Accuracy](docs/benchmarks.png)

## Why This Repo Exists

Automatic strength-training exercise recognition on a wrist wearable has always been locked inside closed, proprietary apps. At the same time, there has never been an open, commercially usable Apple Watch wrist IMU dataset for lifting.

This repository open-sources the complete sensing, machine learning, and data stack:

1. **Bundled MIT-Safe Core ML Model (`models/ExerciseEncoder.mlpackage`, `1.89 MB`)**: A Physics SE-Res2TCN (`0.28 ms/window` on Apple Silicon CPU) that classifies **31 exercises + `null`**, emits a **64-D movement embedding** for 1-shot personal exercise teaching, and predicts real-time lifting activity from 2.56 s of 50 Hz wrist IMU data.
2. **MuJoCo 3D Virtual Gym & PyTorch Pipeline (`ml/`)**: Generates 217+ hours of biomechanically plausible synthetic lifters across all 31 exercises, combines them with permissively licensed public datasets, distills multi-family teacher committees (`SE-Res2TCN`, `Conv-Conformer`, `Dual-Branch TCN`), and exports verified FP16-weight / FP32-compute Core ML packages.
3. **Pure Swift 6 Motion & DSP Engine (`swift/`)**: Zero-UI Swift package (`OpenWatchIMU`) implementing the exact on-device watch signal processing: 50 Hz canonical wrist framing, `RepEnds` peak/valley rep counting, fixed-hand bodyweight detection (push-ups, pull-ups, dips), velocity & Reps-in-Reserve (RIR) estimation, AirPods head-motion fusion, 1-shot prototype matching, and the `KinetixReplay` end-to-end benchmark CLI.
4. **Open Apple Watch Wrist IMU Dataset (`community-dataset/`, CC0 1.0)**: Live Cloudflare R2 + Worker backend at [kinetix-open-dataset.lift-app.workers.dev](https://kinetix-open-dataset.lift-app.workers.dev) collecting strictly anonymized 50 Hz Apple Watch workouts in the public domain.

---

## Blind End-to-End Benchmark (Phase E Champion)

Every score below comes from streaming continuous recordings through the **exact Swift `MotionDetectionPipeline` + Core ML `ExerciseEncoder.mlpackage`** on lifters never seen during training (full run table in [ml/hillclimb/LEADERBOARD.md](ml/hillclimb/LEADERBOARD.md)):

| Benchmark Split | Result | Notes |
| :--- | :--- | :--- |
| **Composite E2E Score (Blind / Val)** | **95.50** / 97.03 | All latency, size, parity, and test gates passed |
| **MM-Fit (27.4 h, 732 sets, real smartwatches)** | **99.3%** recall, **98.5%** +/-1 rep, **85.1%** exact reps, **96.2%** top-1 | Strictly held out; never used in training |
| **RecoFit Test (9.8 h, 73 sets, unseen lifters)** | **95.4%** E2E, **0.67** false alarms/hr | Forearm band kinematically shifted to wrist |
| **Everyday Motion & Cardio (16.4 h, WISDM + RealDISP)** | **0.00** false alarms/hr | Walking, typing, eating, running, sports |
| **Strict Fixed-Hand Lifts (Push-Ups, Pull-Ups, Dips)** | **99.3%** exact reps, **0.0%** false holds | Planks, dead hangs, and dip supports rejected |
| **Model Footprint & Speed** | **1.89 MB**, **0.28 ms/window** | Max logit diff vs PyTorch: `0.0033` (limit `0.01`) |

---

## Open Apple Watch Wrist IMU Dataset (CC0 1.0)

Live dashboard & API: **[https://kinetix-open-dataset.lift-app.workers.dev](https://kinetix-open-dataset.lift-app.workers.dev)**

Download every community-contributed Apple Watch workout (50 Hz gzipped CSV + per-set detection diff JSON) in one command:

```bash
python3 community-dataset/scripts/download_dataset.py
```

- **Schema:** `timestamp,ax,ay,az,gx,gy,gz,grav_x,grav_y,grav_z,exercise_id,set_id,rep_index` (timestamps zeroed to `0.0` s)
- **Zero PII / Zero HealthKit:** No names, emails, device IDs, IP logs, heart rate, calories, weights lifted, notes, custom exercise names, or exact workout timestamps. See [community-dataset/README.md](community-dataset/README.md) and the live [/privacy](https://kinetix-open-dataset.lift-app.workers.dev/privacy) spec.
- **License:** [CC0 1.0 Universal](community-dataset/LICENSE) (public domain).

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [models/](models/) | Exported MIT-safe Phase E `ExerciseEncoder.mlpackage` (`1.89 MB`) and 32-class `class_labels.json` |
| [swift/](swift/) | Pure Swift 6 `OpenWatchIMU` library (Core ML inference, rep counting, velocity/RIR, AirPods fusion, anonymizer) + `KinetixReplay` benchmark CLI |
| [ml/](ml/) | `uv`-managed PyTorch training, MuJoCo 3D Virtual Gym, teacher-student distillation, Core ML exporter, and hillclimb benchmark |
| [community-dataset/](community-dataset/) | Cloudflare Worker + R2 open dataset backend, Vitest tests, and 1-command Python downloader |
| [docs/](docs/) | [50 Hz IMU & Core ML Contract](docs/CONTRACT_V2_MOTION_SYNC.md), [Hillclimb Benchmark Contract](docs/CONTRACT_V4_HILLCLIMB.md), and benchmark figure |

---

## How the Model Was Built

Real smartwatch strength data with clean labels is scarce, and forearm-band datasets do not match wrist kinematics. We solved that in four stages:

1. **MuJoCo 3D Virtual Gym (`ml/src/kinetix_ml/virtual_gym/`)**: A biomechanical upper- and full-body rig simulating 600 varied lifters (different heights, limb ratios, tempos, pauses, wrist roll, fatigue tremor, and gym rest/walk-around motion) across all 31 lifts, exporting synthetic Core Motion 9-channel wrist IMU streams.
2. **Permissive Real-World Data + Kinematic Wrist Transfer (`ml/src/kinetix_ml/real_datasets.py`)**: Real lifting from **RecoFit** (CDLA-Permissive-2.0), with forearm-band acceleration transformed to the wrist via angular kinematics (`move_along_forearm`), paired with everyday non-lifting motion and cardio from **WISDM** and **RealDISP** (CC-BY-4.0) to drive everyday false alarms to `0.00/hr`.
3. **Multi-Family Distillation to Physics SE-Res2TCN (`ml/hillclimb/train_phasee.py`)**: Three distinct teacher families (`SE-Res2TCN`, `Conv-Conformer`, `Dual-Branch TCN`) are distilled into a single `1.89 MB` Physics SE-Res2TCN student that preserves FP32 arithmetic while storing large weights in FP16.
4. **Co-Tuned Swift DSP Pipeline (`swift/Sources/OpenWatchIMU/`)**: The neural network outputs per-window class probabilities, activity probability, and a 64-D embedding at 2 Hz. The deterministic Swift state machine (`MotionDetectionPipeline` + `RepCounter` + `RepEnds` + `VelocityEstimator` + `RIREstimator`) handles set boundaries, rep counting (including fixed-hand forearm-tilt counting for push-ups/pull-ups/dips), velocity loss, RIR estimation, and 1-shot personal prototype matching.

---

## Quickstart

### 1. Run the Pure Swift Motion Engine & Core ML Tests (macOS)

```bash
swift test --package-path swift
swift build --package-path swift --product KinetixReplay
```

To use `OpenWatchIMU` in your own iOS, watchOS, or macOS Swift Package:

```swift
import OpenWatchIMU

let backend = try CoreMLInferenceBackend(
    modelURL: modelURL,     // models/ExerciseEncoder.mlpackage
    labelsURL: labelsURL    // models/class_labels.json
)
let pipeline = MotionDetectionPipeline(backend: backend)
```

### 2. Run the Python ML Test Suite & Retrain / Fine-Tune

Requires [uv](https://docs.astral.sh/uv/) and macOS (for Core ML verification).

```bash
cd ml
uv run pytest
```

To fine-tune on your own Watch CSVs or downloaded community recordings:

```bash
python3 community-dataset/scripts/download_dataset.py --out ml/data/watch/community
cd ml
uv run python -m kinetix_ml.train --watch data/watch/community --recofit data/public/recofit
uv run python -m kinetix_ml.export_coreml --out ../models
```

See [ml/README.md](ml/README.md) and [ml/hillclimb/README.md](ml/hillclimb/README.md) for dataset download paths and the full end-to-end replay benchmark (`hillclimb/eval_e2e.py`).

### 3. Run the Community Dataset Backend Tests

```bash
cd community-dataset
npm install
npm run typecheck
npm test
```

---

## Dataset Provenance & Licensing

We intentionally keep licensing clean so anyone can build commercial or open-source apps on this repo:

| Asset / Dataset | License | Used In Bundled Model? |
| :--- | :--- | :--- |
| Code in this repository (`swift/`, `ml/`, `community-dataset/`) | **MIT** | N/A |
| Bundled Core ML weights (`models/ExerciseEncoder.mlpackage`, Phase E) | **MIT** | Yes (`1.89 MB`, `95.50` blind) |
| Community Apple Watch Wrist IMU Dataset (`community-dataset/`) | **CC0 1.0 Public Domain** | Ready for community retraining |
| MuJoCo 3D Virtual Gym (`ml/src/kinetix_ml/virtual_gym/`) | **MIT** (generated in-repo) | Yes |
| [RecoFit](https://github.com/microsoft/Exercise-Recognition-from-Wearable-Sensors) | **CDLA-Permissive-2.0** | Yes |
| WISDM & RealDISP | **CC-BY-4.0** | Yes (negative / everyday motion) |
| [MM-Fit](https://mmfit.github.io) | Unspecified sensor license | **No** (strictly held-out evaluation only) |
| BigThree100, StrengthSense, RecGym, uLift | Non-commercial / restricted | **No** (explicitly refused by default in `real_datasets.py`) |

See [LICENSE](LICENSE) and [community-dataset/LICENSE](community-dataset/LICENSE) for full terms.
