# Open Apple Watch Wrist IMU Dataset (CC0 1.0)

Public Cloudflare R2 + Cloudflare Worker backend for community-contributed 50 Hz Apple Watch wrist IMU recordings of strength training, labelled with exercise IDs, rep indices, watch hardware metadata, and real-world auto-detection accuracy diffs.

- **Live dataset & stats:** [https://kinetix-open-dataset.lift-app.workers.dev](https://kinetix-open-dataset.lift-app.workers.dev)
- **Live JSON manifest:** [https://kinetix-open-dataset.lift-app.workers.dev/index.json](https://kinetix-open-dataset.lift-app.workers.dev/index.json)
- **Live aggregate stats:** [https://kinetix-open-dataset.lift-app.workers.dev/api/v1/stats](https://kinetix-open-dataset.lift-app.workers.dev/api/v1/stats)
- **Privacy guarantee:** [https://kinetix-open-dataset.lift-app.workers.dev/privacy](https://kinetix-open-dataset.lift-app.workers.dev/privacy)
- **License:** [CC0 1.0 Universal (Public Domain)](LICENSE)

## Why This Exists

Almost every public strength-training IMU dataset is either recorded on forearm bands (RecoFit), non-Watch wearables without commercial licensing (MM-Fit), or restricted to non-commercial academic use (BigThree100, StrengthSense). There has never been an open, public-domain Apple Watch wrist IMU dataset for resistance training.

Every contributed recording here is scrubbed on-device and re-validated on the Worker before append-only storage in R2 under CC0 1.0, so any researcher, student, or indie developer can train models freely forever.

## Download All Recordings (1 Command)

```bash
python3 community-dataset/scripts/download_dataset.py
```

By default this downloads all `.csv` (decompressed 50 Hz IMU) and `.meta.json` files into `ml/data/watch/community/`. You can pass `--out <dir>` or `--base-url <url>` to customize it.

## Data Format

### 1. 50 Hz IMU CSV (`.csv.gz`)

Timestamps are shifted to start at `0.0` seconds. Custom user exercise names are replaced with `custom-exercise`.

```text
timestamp,ax,ay,az,gx,gy,gz,grav_x,grav_y,grav_z,exercise_id,set_id,rep_index
```

- `ax, ay, az`: Core Motion `userAcceleration` in g (canonical watch frame)
- `gx, gy, gz`: Core Motion `rotationRate` in rad/s
- `grav_x, grav_y, grav_z`: unit gravity vector
- `exercise_id`: built-in exercise slug (e.g. `push-up`, `barbell-bench-press`), `custom-exercise`, or `null` during rest
- `set_id`: random per-workout set token
- `rep_index`: `1..N` rep number (`0` during rest)

### 2. Metadata & Auto-Detection Diff (`.meta.json`)

Each `.meta.json` includes:
- `watch`: Apple Watch hardware model (e.g. `Watch7,5`), watchOS version, wrist side (`left`/`right`), crown orientation, and AirPods head-motion fusion flag
- `workout_summary`: duration (rounded to 10 s), total samples, sample rate, exercises present, and per-outcome detection counts
- `sets[]`: each set's `outcome` (`confirmed_exact`, `corrected_exercise`, `corrected_reps`, `corrected_both`, `deleted_false_positive`, `manual_unrecognized`), the on-device detector's original prediction (`top_candidates`, `confidence`, `estimated_rir`, `velocity_loss_percent`, `rep_telemetry`), and the user's confirmed final label

## Strict Privacy Guarantee

**Never collected or stored:**
- No name, email, account ID, persistent device ID, or IP address (IP is ephemerally SHA-256 hashed in isolate RAM only for hourly rate-limiting, never written to disk or logs)
- No Apple Health / HealthKit data (zero heart rate, calories, sleep, HRV, bodyweight, height, sex, or date of birth)
- No weights lifted, workout titles, workout notes, gym names, GPS/location, or exact workout timestamps (only coarse `YYYY-MM` submission month)

## Public API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Live HTML dashboard with dataset KPIs and download snippet |
| `GET` | `/index.json` | Full manifest with direct `.csv.gz` and `.meta.json` download URLs |
| `GET` | `/api/v1/stats` | Live aggregate counts, watch models, and detection metrics |
| `GET` | `/files/submissions/<YYYY-MM>/<uuid>.csv.gz` | Gzipped 50 Hz IMU CSV (immutable cache) |
| `GET` | `/files/submissions/<YYYY-MM>/<uuid>.meta.json` | Sanitized metadata JSON |
| `GET` | `/privacy` | Public privacy and anonymization rules |
| `POST` | `/api/v1/submissions` | Append-only validated upload (`multipart/form-data` with `meta` + gzipped `imu`) |

## Self-Hosting & Tests

```bash
cd community-dataset
npm install
npm run typecheck
npm test

# Deploy your own mirror on Cloudflare Workers + R2
npx wrangler login
npx wrangler r2 bucket create kinetix-open-dataset
npx wrangler deploy
```
