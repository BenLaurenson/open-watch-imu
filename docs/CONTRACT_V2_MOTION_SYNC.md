# Wave 2 Frozen Contract — MotionEngine, CoreML I/O, SyncLayer & LiveActivity

> Shared by Wave 2A (`MotionEngine`), Wave 2B (`SyncLayer` + `HealthKit` + `LiveActivity`), Wave 2C (`ml/` PyTorch → CoreML), and Waves 3–5 UI targets.

---

## 1. Canonical 50 Hz Wrist IMU Sample & CSV Format

```swift
public struct IMUSample: Codable, Hashable, Sendable {
    public let timestamp: Double   // seconds (monotonic)
    public let ax: Float           // userAcceleration X (g), canonical wrist frame
    public let ay: Float           // userAcceleration Y (g), canonical wrist frame
    public let az: Float           // userAcceleration Z (g), canonical wrist frame
    public let gx: Float           // rotationRate X (rad/s), canonical wrist frame
    public let gy: Float           // rotationRate Y (rad/s), canonical wrist frame
    public let gz: Float           // rotationRate Z (rad/s), canonical wrist frame
    public let gravX: Float        // gravity X (g), canonical wrist frame
    public let gravY: Float        // gravity Y (g), canonical wrist frame
    public let gravZ: Float        // gravity Z (g), canonical wrist frame
}
```

* **Canonical Wrist Frame Normalization (`WristOrientationNormalizer`):**
  * Reference canonical placement: **Left Wrist, Digital Crown Right** (`wristLocation == .left, crownOrientation == .right`).
  * Rotating the watch 180° (Crown Left on Left Wrist) rotates X and Y by 180° (`x -> -x, y -> -y, z -> z`) for accel, gyro, and gravity.
  * Wearing on the Right Wrist mirrors lateral axis (`x -> -x` for accel/gravity, `gy -> -gy, gz -> -gz` for right-handed axial rotation) combined with crown orientation so identical lifts on Left/Right wrist produce matching canonical trajectories.
* **Watch IMU CSV Export Format (for Mac retraining in `ml/`):**
  ```
  timestamp,ax,ay,az,gx,gy,gz,grav_x,grav_y,grav_z,exercise_id,set_id,rep_index
  ```

---

## 2. CoreML Model Contract (`ExerciseEncoder.mlpackage` + `class_labels.json`)

* **Bundle Location:** `Apps/KinetixWatch/Resources/ExerciseEncoder.mlpackage` and `Apps/KinetixWatch/Resources/class_labels.json` (JSON array of strings: index `0` is `"null"`, indices `1...N-1` are exact `ExerciseInfo.id` slugs from `exercises.json`).
* **Input:**
  * `"imu_window"`: `MLMultiArray` (`Float32`), shape `[1, 9, 128]` (128 samples @ 50 Hz = 2.56 s; channels ordered `[ax, ay, az, gx, gy, gz, grav_x, grav_y, grav_z]`).
* **Outputs:**
  * `"class_logits"`: `MLMultiArray` (`Float32`), shape `[1, N]` (raw unnormalized logits over `class_labels.json`).
  * `"embedding"`: `MLMultiArray` (`Float32`), shape `[1, 64]` (L2-normalized 64-D kinetic embedding vector for `MovementPrototypeSnapshot`).
  * `"active_prob"`: `MLMultiArray` (`Float32`), shape `[1, 1]` (scalar 0...1 probability of active lifting vs rest/transition).

---

## 3. MotionEngine Public API (`SharedCore/Motion/`)

```swift
public struct DetectedSetEvent: Hashable, Sendable {
    public let id: UUID
    public let exerciseId: String
    public let candidateExerciseIds: [String]  // top-3 sorted by fused score
    public let confidence: Double              // 0...1
    public let reps: Int
    public let startedAt: Date
    public let endedAt: Date
    public let meanConcentricVelocity: Double?
    public let velocityLossPercent: Double?
    public let suggestedRPE: Int?              // 1...10 derived from velocity loss
    public let embedding: [Float]              // 64-D L2-normalized set embedding
}

public enum MotionDetectorState: Hashable, Sendable {
    case idle
    case detecting(exerciseId: String?, liveReps: Int, confidence: Double)
    case setCompleted(DetectedSetEvent)
}
```

* **`MotionDetectionPipeline`:**
  * Accepts streaming `IMUSample`s (50 Hz), maintains sliding window (128 samples / 25-sample hop = 0.5 s), runs `ExerciseInferenceBackend` (CoreML when model is present, deterministic spectral/heuristic embedding extractor fallback so unit tests & simulators work out of the box!).
  * Applies **Routine Priors** (`priorExerciseIds: [String]`, boosting upcoming template exercises & recent superset A-B-A-B candidates).
  * Applies **Personal AI Learning Cache** (`PersonalPrototypeStore`: cosine similarity against user's `[MovementPrototypeSnapshot]`, rolling average update when user confirms/corrects a set, and `resetCache()`).
  * Runs **Adaptive PCA-1st-Axis + Autocorrelation Rep Counter** enforcing `AutoDetectionConfig.minimumRepThreshold` (`1...8`, default `3`).
  * Estimates **Concentric Velocity Loss %** & suggested RPE (`1...10`).

---

## 4. LiveActivity Shared Attributes (`SharedCore/Sync/LiveActivityBridge.swift`)

```swift
#if canImport(ActivityKit) && os(iOS)
import ActivityKit

public struct KinetixWorkoutActivityAttributes: ActivityAttributes {
    public struct ContentState: Codable, Hashable, Sendable {
        public var phase: WatchWorkoutPhase
        public var exerciseName: String
        public var setDetail: String            // e.g. "Set 2/4 · 10 × 60 kg"
        public var nextSetDetail: String?       // e.g. "Next: 10 × 60 kg"
        public var restStartedAt: Date?
        public var restTargetSeconds: Double?
        public var workoutStartedAt: Date
        public var pausedSeconds: Double
        public var heartRate: Double?
        public var canLogNextSet: Bool
    }
    public var workoutId: UUID
    public var workoutTitle: String
}
#endif
```

---

## 5. `WatchSyncCoordinator` & `HealthKitService` (`SharedCore/Sync/`)

* **`WatchSyncCoordinator`** (`@MainActor @Observable`):
  * Manages `WCSession` activation, reachability, live state mirroring (`sendLiveState(_:)` dropping out-of-order `sequence`), `sendCommand(_:workoutId:)`, full workout edits (`sendWorkoutStarted/Updated/Finished/Discarded`), reliable offline pending-finished-workout queue stored in UserDefaults/AppGroup until `workoutSaved(workoutId:)` ACK arrives, plus `reSavePendingWorkouts()` ("Re-save Workout" Watch fallback!), and collection sync (`templates`, `gyms`, `customExercises`, `movementPrototypes`, `preferences`).
* **`HealthKitService`** (`Sendable`):
  * Authorization for read (HR, active energy, sleep, HRV, RHR, steps, cardio fitness, body mass, height, DOB, biological sex, workouts) + write (workouts, active energy).
  * `saveStrengthWorkout(_:)` writing `.traditionalStrengthTraining` `HKWorkout` so **Bevel** immediately ingests HR, calories, duration & cardio strain.
  * `importExternalWorkouts(since:)` returning `[WorkoutSnapshot]` with `isExternalHealthKit = true` (runs, walks, cycling) for Feed & My Week streaks.
  * `fetchBodyMeasurements()` updating `FitnessProfileSnapshot` sex/DOB/weight/height.
  * `computeWellnessReadiness(config: WellnessFactorsConfig)` returning `0.85...1.08` scalar for `AutoProgressionEngine`.
