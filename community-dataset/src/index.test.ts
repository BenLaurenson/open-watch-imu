import { describe, expect, it } from "vitest";
import { gzipSync } from "node:zlib";
import { EXPECTED_CSV_HEADER, computeStats, sanitizeMetadata, validateGzippedIMU } from "./index";

describe("sanitizeMetadata", () => {
  it("strips unknown/PII fields and clamps workout summary", () => {
    const raw = {
      schema_version: 1,
      app_version: "1.0.0 (9)",
      model_version: "ExerciseEncoder-v1",
      user_name: "Ben",
      heart_rate: 155,
      weight_kg: 82.5,
      watch: {
        hardware_model: "Watch7,5",
        watch_os_version: "11.2",
        wrist_location: "left",
        crown_orientation: "right",
        screen_width_pt: 205,
        screen_height_pt: 251,
        airpods_fusion_enabled: true,
        airpods_fusion_active: false,
        assisted_machine_mode_enabled: true,
        personalized_model_enabled: true,
        minimum_rep_threshold: 3,
        serial_number: "SECRET123",
      },
      workout_summary: {
        duration_seconds: 2437,
        total_samples: 120000,
        sample_rate_hz: 50.02,
      },
      sets: [
        {
          set_id: "a1b2c3d4",
          outcome: "corrected_exercise",
          start_offset_s: 12.5,
          end_offset_s: 42.1,
          notes: "Shoulder felt tight at Golds Gym",
          detected: {
            exercise_id: "barbell-bench-press",
            top_candidates: ["barbell-bench-press", "incline-barbell-bench-press"],
            reps: 8,
            confidence: 0.78,
            mean_concentric_velocity_mps: 0.48,
            velocity_loss_percent: 24.5,
            estimated_rir: 2,
            rir_confidence: 0.85,
            suggested_rpe: 8,
            reached_failure_detected: false,
            failed_rep_detected: false,
            grinder_score: 0.3,
            detection_source: "wrist",
            rep_telemetry: [{ rep_index: 1, concentric_velocity_mps: 0.54, peak_angular_speed_rads: 3.1, concentric_seconds: 0.8, eccentric_seconds: 1.3, pause_before_seconds: 0, sticking_point_ratio: 0.62, tremor_ratio: 1.05 }],
          },
          final: {
            exercise_id: "Ben's Secret Press!",
            reps: 8,
            set_type: "regular",
            user_rpe: 8,
            reached_failure: false,
            is_auto_detected: true,
            weight_kg: 100,
          },
        },
      ],
    };

    const res = sanitizeMetadata(raw, "sub-123", "2026-12", "submissions/2026-12/sub-123.csv.gz", 1024);
    expect(res.ok).toBe(true);
    if (!res.ok) return;

    const json = JSON.stringify(res.meta);
    expect(json).not.toContain("Ben");
    expect(json).not.toContain("SECRET123");
    expect(json).not.toContain("Golds Gym");
    expect(json).not.toContain("heart_rate");
    expect(json).not.toContain("weight_kg");
    expect(res.meta.sets[0].final?.exercise_id).toBe("custom-exercise");
    expect(res.meta.workout_summary.duration_seconds).toBe(2440);
    expect(res.meta.workout_summary.corrected_exercise_count).toBe(1);
    expect(res.meta.license).toBe("CC0-1.0");
  });
});

describe("validateGzippedIMU", () => {
  it("accepts valid gzipped IMU CSV", async () => {
    const csv = `${EXPECTED_CSV_HEADER}\n0.0000,0.01,-0.02,0.03,0.1,0.2,0.3,0.0,-1.0,0.0,barbell-bench-press,a1b2c3d4,1\n`;
    const gz = new Uint8Array(gzipSync(Buffer.from(csv, "utf8")));
    const res = await validateGzippedIMU(gz);
    expect(res.ok).toBe(true);
  });

  it("rejects non-gzip data", async () => {
    const res = await validateGzippedIMU(new TextEncoder().encode("not gzip data at all"));
    expect(res.ok).toBe(false);
  });

  it("rejects wrong CSV header", async () => {
    const gz = new Uint8Array(gzipSync(Buffer.from("wrong,header\n1,2\n", "utf8")));
    const res = await validateGzippedIMU(gz);
    expect(res.ok).toBe(false);
  });
});

describe("computeStats", () => {
  it("clamps exact_match_rate to <= 1.0 even with legacy fallback entries", () => {
    const stats = computeStats([
      {
        schema_version: 1,
        submission_id: "legacy-1",
        submitted_month: "2026-12",
        app_version: "1.0.0 (11)",
        model_version: "ExerciseEncoder-v1",
        watch: { hardware_model: "unknown", watch_os_version: "unknown", wrist_location: "unknown", crown_orientation: "unknown", airpods_fusion_active: false },
        workout_summary: {
          duration_seconds: 100,
          total_samples: 5000,
          sample_rate_hz: 50,
          imu_file: "submissions/2026-12/legacy-1.csv.gz",
          imu_bytes_gzip: 1000,
          exercises_present: ["push-up"],
          set_count: 1,
          detected_set_count: 0,
          confirmed_exact_count: 1,
          corrected_exercise_count: 0,
          corrected_rep_count: 0,
          deleted_false_positive_count: 0,
          manual_missed_set_count: 0,
        },
        imu_key: "submissions/2026-12/legacy-1.csv.gz",
        meta_key: "submissions/2026-12/legacy-1.meta.json",
      },
      {
        schema_version: 1,
        submission_id: "modern-1",
        submitted_month: "2026-12",
        app_version: "1.0.0 (16)",
        model_version: "ExerciseEncoder-v1",
        watch: { hardware_model: "Watch6,10", watch_os_version: "26.5", wrist_location: "left", crown_orientation: "right", airpods_fusion_active: true },
        workout_summary: {
          duration_seconds: 80,
          total_samples: 4000,
          sample_rate_hz: 50,
          imu_file: "submissions/2026-12/modern-1.csv.gz",
          imu_bytes_gzip: 1000,
          exercises_present: ["push-up"],
          set_count: 1,
          detected_set_count: 1,
          confirmed_exact_count: 1,
          corrected_exercise_count: 0,
          corrected_rep_count: 0,
          deleted_false_positive_count: 0,
          manual_missed_set_count: 0,
        },
        imu_key: "submissions/2026-12/modern-1.csv.gz",
        meta_key: "submissions/2026-12/modern-1.meta.json",
      },
    ]);
    expect(stats.detection_metrics.detected_set_count).toBe(1);
    expect(stats.detection_metrics.confirmed_exact_count).toBe(1);
    expect(stats.detection_metrics.exact_match_rate).toBe(1);
  });
});
