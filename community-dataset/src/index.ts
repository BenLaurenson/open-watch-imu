export interface Env {
  DATASET_BUCKET: R2Bucket;
}

export const EXPECTED_CSV_HEADER =
  "timestamp,ax,ay,az,gx,gy,gz,grav_x,grav_y,grav_z,exercise_id,set_id,rep_index";

const MAX_META_BYTES = 512 * 1024; // 512 KB
const MAX_IMU_GZIP_BYTES = 25 * 1024 * 1024; // 25 MB gzipped (~120 MB uncompressed)
const MAX_SETS_PER_WORKOUT = 300;
const MAX_REPS_TELEMETRY_PER_SET = 200;
const SLUG_RE = /^[a-z0-9][a-z0-9-]{0,63}$/;
const SET_ID_RE = /^[A-Za-z0-9_-]{1,36}$/;

const ALLOWED_OUTCOMES = new Set([
  "confirmed_exact",
  "corrected_exercise",
  "corrected_reps",
  "corrected_both",
  "deleted_false_positive",
  "manual_unrecognized",
  "assisted_machine",
]);

const ALLOWED_SET_TYPES = new Set(["warmUp", "regular", "dropSet", "coolDown"]);
const ALLOWED_SOURCES = new Set(["wrist", "head", "machine", "manual"]);
const ALLOWED_WRISTS = new Set(["left", "right", "unknown"]);

// Lightweight per-isolate rate limiter (defense-in-depth alongside Cloudflare edge limits).
// Keys are ephemeral hashed IPs in memory only; never persisted anywhere.
const rateWindowMs = 60 * 60 * 1000;
const maxSubmissionsPerHour = 25;
const ipHits = new Map<string, number[]>();

export interface SanitizedCandidate {
  exercise_id: string;
  rank: number;
}

export interface SanitizedRepTelemetry {
  rep_index: number;
  concentric_velocity_mps: number | null;
  peak_angular_speed_rads: number | null;
  concentric_seconds: number;
  eccentric_seconds: number;
  pause_before_seconds: number;
  sticking_point_ratio: number | null;
  tremor_ratio: number | null;
}

export interface SanitizedDetectedPrediction {
  exercise_id: string | null;
  top_candidates: SanitizedCandidate[];
  reps: number;
  confidence: number | null;
  mean_concentric_velocity_mps: number | null;
  velocity_loss_percent: number | null;
  estimated_rir: number | null;
  rir_confidence: number | null;
  suggested_rpe: number | null;
  reached_failure_detected: boolean;
  failed_rep_detected: boolean;
  grinder_score: number | null;
  detection_source: string;
  rep_telemetry: SanitizedRepTelemetry[];
}

export interface SanitizedFinalSet {
  exercise_id: string;
  reps: number;
  set_type: string;
  user_rpe: number | null;
  reached_failure: boolean;
  is_auto_detected: boolean;
}

export interface SanitizedSetEvent {
  set_id: string;
  outcome: string;
  start_offset_s: number | null;
  end_offset_s: number | null;
  detected: SanitizedDetectedPrediction | null;
  final: SanitizedFinalSet | null;
}

export interface SanitizedWatchInfo {
  hardware_model: string;
  watch_os_version: string;
  wrist_location: string;
  crown_orientation: string;
  screen_width_pt: number | null;
  screen_height_pt: number | null;
  airpods_fusion_enabled: boolean;
  airpods_fusion_active: boolean;
  assisted_machine_mode_enabled: boolean;
  personalized_model_enabled: boolean;
  minimum_rep_threshold: number;
}

export interface SanitizedWorkoutSummary {
  duration_seconds: number;
  total_samples: number;
  sample_rate_hz: number;
  imu_file: string;
  imu_bytes_gzip: number;
  exercises_present: string[];
  set_count: number;
  detected_set_count: number;
  confirmed_exact_count: number;
  corrected_exercise_count: number;
  corrected_rep_count: number;
  deleted_false_positive_count: number;
  manual_missed_set_count: number;
}

export interface SanitizedSubmissionMeta {
  schema_version: 1;
  license: "CC0-1.0";
  submission_id: string;
  submitted_month: string;
  app_version: string;
  model_version: string;
  watch: SanitizedWatchInfo;
  workout_summary: SanitizedWorkoutSummary;
  sets: SanitizedSetEvent[];
}

export interface SubmissionIndexEntry {
  schema_version: 1;
  submission_id: string;
  submitted_month: string;
  app_version: string;
  model_version: string;
  watch: Pick<
    SanitizedWatchInfo,
    "hardware_model" | "watch_os_version" | "wrist_location" | "crown_orientation" | "airpods_fusion_active"
  >;
  workout_summary: SanitizedWorkoutSummary;
  imu_key: string;
  meta_key: string;
}

function corsHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    ...extra,
  };
}

function jsonResponse(body: unknown, status = 200, extraHeaders: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body, null, 2), {
    status,
    headers: corsHeaders({
      "Content-Type": "application/json; charset=utf-8",
      ...extraHeaders,
    }),
  });
}

function sanitizeSlug(value: unknown, fallback = "custom-exercise"): string {
  if (typeof value !== "string") return fallback;
  const trimmed = value.trim().toLowerCase();
  if (trimmed === "null" || trimmed === "unknown") return trimmed;
  return SLUG_RE.test(trimmed) ? trimmed : fallback;
}

function sanitizeShortString(value: unknown, maxLen: number, fallback: string): string {
  if (typeof value !== "string") return fallback;
  const cleaned = value.replace(/[^\x20-\x7E]/g, "").trim().slice(0, maxLen);
  return cleaned.length > 0 ? cleaned : fallback;
}

function finiteNumber(value: unknown, min: number, max: number): number | null {
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  if (value < min || value > max) return null;
  return Math.round(value * 10000) / 10000;
}

function finiteInt(value: unknown, min: number, max: number, fallback = 0): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return fallback;
  const rounded = Math.round(value);
  return Math.max(min, Math.min(max, rounded));
}

function roundTo10(value: number): number {
  return Math.max(0, Math.round(value / 10) * 10);
}

export function sanitizeMetadata(
  raw: unknown,
  submissionId: string,
  submittedMonth: string,
  imuKey: string,
  imuBytesGzip: number
): { ok: true; meta: SanitizedSubmissionMeta } | { ok: false; error: string } {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return { ok: false, error: "Metadata must be a JSON object." };
  }
  const obj = raw as Record<string, unknown>;
  const schemaVersion = obj.schema_version;
  if (schemaVersion !== 1) {
    return { ok: false, error: "Unsupported schema_version; expected 1." };
  }

  const rawWatch = (obj.watch && typeof obj.watch === "object" ? obj.watch : {}) as Record<string, unknown>;
  const wrist = typeof rawWatch.wrist_location === "string" && ALLOWED_WRISTS.has(rawWatch.wrist_location)
    ? rawWatch.wrist_location
    : "unknown";
  const crown = typeof rawWatch.crown_orientation === "string" && ALLOWED_WRISTS.has(rawWatch.crown_orientation)
    ? rawWatch.crown_orientation
    : "unknown";

  const watch: SanitizedWatchInfo = {
    hardware_model: sanitizeShortString(rawWatch.hardware_model, 32, "unknown"),
    watch_os_version: sanitizeShortString(rawWatch.watch_os_version, 24, "unknown"),
    wrist_location: wrist,
    crown_orientation: crown,
    screen_width_pt: finiteNumber(rawWatch.screen_width_pt, 50, 1000),
    screen_height_pt: finiteNumber(rawWatch.screen_height_pt, 50, 1000),
    airpods_fusion_enabled: Boolean(rawWatch.airpods_fusion_enabled),
    airpods_fusion_active: Boolean(rawWatch.airpods_fusion_active),
    assisted_machine_mode_enabled: Boolean(rawWatch.assisted_machine_mode_enabled),
    personalized_model_enabled: Boolean(rawWatch.personalized_model_enabled),
    minimum_rep_threshold: finiteInt(rawWatch.minimum_rep_threshold, 1, 15, 3),
  };

  const rawSets = Array.isArray(obj.sets) ? obj.sets : [];
  if (rawSets.length > MAX_SETS_PER_WORKOUT) {
    return { ok: false, error: `Too many sets (max ${MAX_SETS_PER_WORKOUT}).` };
  }

  const sets: SanitizedSetEvent[] = [];
  const exercisesPresent = new Set<string>();

  for (let i = 0; i < rawSets.length; i++) {
    const item = rawSets[i];
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const s = item as Record<string, unknown>;

    const rawSetId = typeof s.set_id === "string" && SET_ID_RE.test(s.set_id) ? s.set_id : `set-${i + 1}`;
    const outcome =
      typeof s.outcome === "string" && ALLOWED_OUTCOMES.has(s.outcome) ? s.outcome : "manual_unrecognized";

    let detected: SanitizedDetectedPrediction | null = null;
    if (s.detected && typeof s.detected === "object" && !Array.isArray(s.detected)) {
      const d = s.detected as Record<string, unknown>;
      const rawCandidates = Array.isArray(d.top_candidates) ? d.top_candidates.slice(0, 5) : [];
      const topCandidates: SanitizedCandidate[] = [];
      for (let idx = 0; idx < rawCandidates.length; idx++) {
        const c = rawCandidates[idx];
        if (typeof c === "string") {
          topCandidates.push({ exercise_id: sanitizeSlug(c), rank: idx + 1 });
        } else if (c && typeof c === "object" && !Array.isArray(c)) {
          const co = c as Record<string, unknown>;
          topCandidates.push({
            exercise_id: sanitizeSlug(co.exercise_id),
            rank: finiteInt(co.rank, 1, 10, idx + 1),
          });
        }
      }

      const rawRepTel = Array.isArray(d.rep_telemetry)
        ? d.rep_telemetry.slice(0, MAX_REPS_TELEMETRY_PER_SET)
        : [];
      const repTelemetry: SanitizedRepTelemetry[] = [];
      for (let r = 0; r < rawRepTel.length; r++) {
        const rt = rawRepTel[r];
        if (!rt || typeof rt !== "object" || Array.isArray(rt)) continue;
        const rto = rt as Record<string, unknown>;
        const conSec = finiteNumber(rto.concentric_seconds, 0, 60);
        const eccSec = finiteNumber(rto.eccentric_seconds, 0, 60);
        if (conSec === null && eccSec === null) continue;
        repTelemetry.push({
          rep_index: finiteInt(rto.rep_index, 1, 500, r + 1),
          concentric_velocity_mps: finiteNumber(rto.concentric_velocity_mps, 0, 10),
          peak_angular_speed_rads: finiteNumber(rto.peak_angular_speed_rads, 0, 50),
          concentric_seconds: conSec ?? 0,
          eccentric_seconds: eccSec ?? 0,
          pause_before_seconds: finiteNumber(rto.pause_before_seconds, 0, 60) ?? 0,
          sticking_point_ratio: finiteNumber(rto.sticking_point_ratio, 0, 1),
          tremor_ratio: finiteNumber(rto.tremor_ratio, 0, 20),
        });
      }

      const source =
        typeof d.detection_source === "string" && ALLOWED_SOURCES.has(d.detection_source)
          ? d.detection_source
          : "wrist";

      detected = {
        exercise_id: d.exercise_id === null || d.exercise_id === undefined ? null : sanitizeSlug(d.exercise_id),
        top_candidates: topCandidates,
        reps: finiteInt(d.reps, 0, 500, 0),
        confidence: finiteNumber(d.confidence, 0, 1),
        mean_concentric_velocity_mps: finiteNumber(d.mean_concentric_velocity_mps, 0, 10),
        velocity_loss_percent: finiteNumber(d.velocity_loss_percent, -100, 100),
        estimated_rir: finiteNumber(d.estimated_rir, 0, 10),
        rir_confidence: finiteNumber(d.rir_confidence, 0, 1),
        suggested_rpe: d.suggested_rpe === null || d.suggested_rpe === undefined ? null : finiteInt(d.suggested_rpe, 1, 10, 8),
        reached_failure_detected: Boolean(d.reached_failure_detected),
        failed_rep_detected: Boolean(d.failed_rep_detected),
        grinder_score: finiteNumber(d.grinder_score, 0, 1),
        detection_source: source,
        rep_telemetry: repTelemetry,
      };
    }

    let finalSet: SanitizedFinalSet | null = null;
    if (s.final && typeof s.final === "object" && !Array.isArray(s.final)) {
      const f = s.final as Record<string, unknown>;
      const exId = sanitizeSlug(f.exercise_id);
      if (exId !== "null" && exId !== "unknown") exercisesPresent.add(exId);
      const setType =
        typeof f.set_type === "string" && ALLOWED_SET_TYPES.has(f.set_type) ? f.set_type : "regular";
      finalSet = {
        exercise_id: exId,
        reps: finiteInt(f.reps, 0, 500, 0),
        set_type: setType,
        user_rpe: f.user_rpe === null || f.user_rpe === undefined ? null : finiteInt(f.user_rpe, 1, 10, 8),
        reached_failure: Boolean(f.reached_failure),
        is_auto_detected: Boolean(f.is_auto_detected),
      };
    }

    sets.push({
      set_id: rawSetId,
      outcome,
      start_offset_s: finiteNumber(s.start_offset_s, 0, 86400),
      end_offset_s: finiteNumber(s.end_offset_s, 0, 86400),
      detected,
      final: finalSet,
    });
  }

  const rawSummary = (
    obj.workout_summary && typeof obj.workout_summary === "object" ? obj.workout_summary : {}
  ) as Record<string, unknown>;

  const rawDuration = finiteNumber(rawSummary.duration_seconds, 0, 43200) ?? 0;
  const totalSamples = finiteInt(rawSummary.total_samples, 1, 5_000_000, 0);
  if (totalSamples < 50) {
    return { ok: false, error: "Submission must contain at least 50 IMU samples." };
  }
  const sampleRateHz = finiteNumber(rawSummary.sample_rate_hz, 1, 250) ?? 50;

  let detectedCount = 0;
  let confirmedExact = 0;
  let correctedExercise = 0;
  let correctedReps = 0;
  let deletedFP = 0;
  let manualMissed = 0;
  for (const s of sets) {
    if (s.detected !== null) detectedCount += 1;
    switch (s.outcome) {
      case "confirmed_exact":
        if (s.detected !== null) confirmedExact += 1;
        break;
      case "corrected_exercise":
        correctedExercise += 1;
        break;
      case "corrected_reps":
        correctedReps += 1;
        break;
      case "corrected_both":
        correctedExercise += 1;
        correctedReps += 1;
        break;
      case "deleted_false_positive":
        deletedFP += 1;
        break;
      case "manual_unrecognized":
        manualMissed += 1;
        break;
    }
  }

  const summary: SanitizedWorkoutSummary = {
    duration_seconds: roundTo10(rawDuration),
    total_samples: totalSamples,
    sample_rate_hz: Math.round(sampleRateHz * 10) / 10,
    imu_file: imuKey,
    imu_bytes_gzip: imuBytesGzip,
    exercises_present: Array.from(exercisesPresent).sort(),
    set_count: sets.filter((s) => s.final !== null).length,
    detected_set_count: detectedCount,
    confirmed_exact_count: confirmedExact,
    corrected_exercise_count: correctedExercise,
    corrected_rep_count: correctedReps,
    deleted_false_positive_count: deletedFP,
    manual_missed_set_count: manualMissed,
  };

  return {
    ok: true,
    meta: {
      schema_version: 1,
      license: "CC0-1.0",
      submission_id: submissionId,
      submitted_month: submittedMonth,
      app_version: sanitizeShortString(obj.app_version, 32, "unknown"),
      model_version: sanitizeShortString(obj.model_version, 48, "ExerciseEncoder-v1"),
      watch,
      workout_summary: summary,
      sets,
    },
  };
}

export async function validateGzippedIMU(bytes: Uint8Array): Promise<{ ok: true } | { ok: false; error: string }> {
  if (bytes.byteLength < 20) {
    return { ok: false, error: "IMU payload is too small." };
  }
  if (bytes.byteLength > MAX_IMU_GZIP_BYTES) {
    return { ok: false, error: "IMU payload exceeds 25 MB gzip limit." };
  }
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) {
    return { ok: false, error: "IMU file must be gzip-compressed (.csv.gz)." };
  }

  try {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const reader = stream.getReader();
    let text = "";
    const decoder = new TextDecoder();
    while (text.length < 4096) {
      const { value, done } = await reader.read();
      if (value) text += decoder.decode(value, { stream: !done });
      if (done) break;
    }
    await reader.cancel().catch(() => {});

    const lines = text.split(/\r?\n/).filter((l) => l.length > 0);
    if (lines.length < 2) {
      return { ok: false, error: "IMU CSV has no data rows." };
    }
    if (lines[0].trim() !== EXPECTED_CSV_HEADER) {
      return { ok: false, error: `Invalid IMU CSV header. Expected: ${EXPECTED_CSV_HEADER}` };
    }
    const cols = lines[1].split(",");
    if (cols.length !== 13) {
      return { ok: false, error: "First IMU row does not have 13 columns." };
    }
    for (let i = 0; i < 10; i++) {
      if (!Number.isFinite(Number(cols[i]))) {
        return { ok: false, error: `Non-numeric sensor column at index ${i}.` };
      }
    }
    return { ok: true };
  } catch {
    return { ok: false, error: "Failed to decompress gzip IMU payload." };
  }
}

async function checkRateLimit(request: Request): Promise<boolean> {
  const ip = request.headers.get("CF-Connecting-IP") ?? "unknown";
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(ip));
  const key = Array.from(new Uint8Array(digest).slice(0, 8))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
  const now = Date.now();
  const hits = (ipHits.get(key) ?? []).filter((ts) => now - ts < rateWindowMs);
  if (hits.length >= maxSubmissionsPerHour) {
    ipHits.set(key, hits);
    return false;
  }
  hits.push(now);
  ipHits.set(key, hits);
  return true;
}

async function loadIndexEntries(bucket: R2Bucket): Promise<SubmissionIndexEntry[]> {
  const entries: SubmissionIndexEntry[] = [];
  let cursor: string | undefined;
  do {
    const listed = await bucket.list({ prefix: "index/", cursor, limit: 1000 });
    const objs = await Promise.all(listed.objects.map((o) => bucket.get(o.key)));
    for (const obj of objs) {
      if (!obj) continue;
      try {
        const parsed = (await obj.json()) as SubmissionIndexEntry;
        if (parsed && parsed.submission_id) entries.push(parsed);
      } catch {
        // Ignore malformed entries
      }
    }
    cursor = listed.truncated ? listed.cursor : undefined;
  } while (cursor);

  entries.sort((a, b) =>
    a.submitted_month !== b.submitted_month
      ? b.submitted_month.localeCompare(a.submitted_month)
      : b.submission_id.localeCompare(a.submission_id)
  );
  return entries;
}

export function computeStats(entries: SubmissionIndexEntry[]) {
  let totalSamples = 0;
  let totalDurationSeconds = 0;
  let totalSets = 0;
  let detectedSets = 0;
  let confirmedExact = 0;
  let confirmedExactDetected = 0;
  let correctedExercise = 0;
  let correctedReps = 0;
  let deletedFP = 0;
  let manualMissed = 0;
  let totalBytesGzip = 0;

  const exerciseWorkoutCounts: Record<string, number> = {};
  const watchModels: Record<string, number> = {};
  const wristLocations: Record<string, number> = {};

  for (const e of entries) {
    const s = e.workout_summary;
    totalSamples += s.total_samples;
    totalDurationSeconds += s.duration_seconds;
    totalSets += s.set_count;
    detectedSets += s.detected_set_count;
    confirmedExact += s.confirmed_exact_count;
    const entryTrueDetected = Math.max(0, s.detected_set_count - s.deleted_false_positive_count);
    confirmedExactDetected += Math.min(s.confirmed_exact_count, entryTrueDetected);
    correctedExercise += s.corrected_exercise_count;
    correctedReps += s.corrected_rep_count;
    deletedFP += s.deleted_false_positive_count;
    manualMissed += s.manual_missed_set_count;
    totalBytesGzip += s.imu_bytes_gzip;

    watchModels[e.watch.hardware_model] = (watchModels[e.watch.hardware_model] ?? 0) + 1;
    wristLocations[e.watch.wrist_location] = (wristLocations[e.watch.wrist_location] ?? 0) + 1;
    for (const ex of s.exercises_present) {
      exerciseWorkoutCounts[ex] = (exerciseWorkoutCounts[ex] ?? 0) + 1;
    }
  }

  const trueDetected = Math.max(0, detectedSets - deletedFP);
  return {
    schema_version: 1,
    license: "CC0-1.0",
    submissions_count: entries.length,
    total_hours_imu: Math.round((totalSamples / 50 / 3600) * 100) / 100,
    total_duration_hours: Math.round((totalDurationSeconds / 3600) * 100) / 100,
    total_samples: totalSamples,
    total_sets: totalSets,
    total_bytes_gzip: totalBytesGzip,
    detection_metrics: {
      detected_set_count: detectedSets,
      confirmed_exact_count: confirmedExactDetected,
      corrected_exercise_count: correctedExercise,
      corrected_rep_count: correctedReps,
      deleted_false_positive_count: deletedFP,
      manual_missed_set_count: manualMissed,
      exact_match_rate: trueDetected > 0 ? Math.round((confirmedExactDetected / trueDetected) * 1000) / 1000 : null,
      false_positive_rate: detectedSets > 0 ? Math.round((deletedFP / detectedSets) * 1000) / 1000 : null,
    },
    watch_models: watchModels,
    wrist_locations: wristLocations,
    exercise_workout_counts: exerciseWorkoutCounts,
  };
}

function renderHomePage(origin: string, stats: ReturnType<typeof computeStats>): string {
  const topExercises = Object.entries(stats.exercise_workout_counts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 15)
    .map(([id, n]) => `<tr><td><code>${id}</code></td><td>${n}</td></tr>`)
    .join("");

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Lift Open Apple Watch Strength IMU Dataset</title>
  <style>
    :root { color-scheme: dark; }
    body { font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif; background: #0b0d12; color: #e8ecf3; max-width: 860px; margin: 0 auto; padding: 32px 20px 64px; line-height: 1.55; }
    h1 { font-size: 1.9rem; margin: 0 0 8px; }
    h2 { margin-top: 32px; font-size: 1.2rem; color: #c7d2e4; }
    .sub { color: #9aa7bd; margin-bottom: 24px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 20px 0; }
    .card { background: #141824; border: 1px solid #242b3d; border-radius: 14px; padding: 16px; }
    .kpi { font-size: 1.7rem; font-weight: 700; font-variant-numeric: tabular-nums; }
    .label { color: #8c99b0; font-size: 0.85rem; margin-top: 4px; }
    pre { background: #121621; border: 1px solid #242b3d; border-radius: 12px; padding: 14px; overflow-x: auto; font-size: 0.85rem; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    a { color: #67a7ff; text-decoration: none; }
    a:hover { text-decoration: underline; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #202738; font-size: 0.92rem; }
    .pill { display: inline-block; background: #1b283f; color: #8ec1ff; padding: 3px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }
  </style>
</head>
<body>
  <span class="pill">CC0 1.0 Public Domain · Zero PII · Zero HealthKit</span>
  <h1>Lift Open Wrist IMU Dataset</h1>
  <p class="sub">Community-contributed 50 Hz Apple Watch wrist accelerometer, gyroscope &amp; gravity recordings with labelled exercises, rep indices, watch hardware metadata, and real-world auto-detection accuracy diffs &mdash; built in the public domain so no company can ever gatekeep or rugpull Watch detection again.</p>

  <div class="grid">
    <div class="card"><div class="kpi">${stats.submissions_count}</div><div class="label">Workouts</div></div>
    <div class="card"><div class="kpi">${stats.total_sets}</div><div class="label">Labelled Sets</div></div>
    <div class="card"><div class="kpi">${stats.total_hours_imu} h</div><div class="label">50 Hz Wrist IMU</div></div>
    <div class="card"><div class="kpi">${Object.keys(stats.exercise_workout_counts).length}</div><div class="label">Distinct Exercises</div></div>
  </div>

  <h2>Public API Endpoints</h2>
  <ul>
    <li><a href="${origin}/index.json"><code>GET /index.json</code></a> (alias <code>/api/v1/submissions</code>) — full dataset manifest with direct download URLs</li>
    <li><a href="${origin}/api/v1/stats"><code>GET /api/v1/stats</code></a> — live aggregate counts, watch models, and real-world detection metrics</li>
    <li><code>GET /files/submissions/YYYY-MM/&lt;uuid&gt;.csv.gz</code> — gzipped 50 Hz IMU CSV (ready for <code>ml/data/watch</code>)</li>
    <li><code>GET /files/submissions/YYYY-MM/&lt;uuid&gt;.meta.json</code> — watch hardware, wrist/crown orientation, per-set detector predictions vs. user confirmations, and kinematic telemetry</li>
    <li><a href="${origin}/privacy"><code>GET /privacy</code></a> — strict anonymization &amp; privacy guarantee</li>
  </ul>

  <h2>Download All Recordings for Model Training</h2>
  <pre><code>curl -s ${origin}/index.json | python3 -c '
import gzip, json, pathlib, sys, urllib.request
out = pathlib.Path("ml/data/watch/community")
out.mkdir(parents=True, exist_ok=True)
ua = {"User-Agent": "LiftDatasetDownloader/1.0"}
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers=ua)).read()
data = json.load(sys.stdin)
for item in data["submissions"]:
    sid = item["submission_id"]
    csv_path = out / f"{sid}.csv"
    if not csv_path.exists():
        csv_path.write_bytes(gzip.decompress(get(item["imu_url"])))
    meta_path = out / f"{sid}.meta.json"
    if not meta_path.exists():
        meta_path.write_bytes(get(item["meta_url"]))
print(f"Synced {len(data[\"submissions\"])} workouts into {out}")
'</code></pre>

  <h2>Top Exercises in Dataset</h2>
  ${
    topExercises
      ? `<table><thead><tr><th>Exercise ID</th><th>Workouts</th></tr></thead><tbody>${topExercises}</tbody></table>`
      : `<p class="sub">No community workouts uploaded yet. Opt in inside Lift on iPhone to contribute the first session.</p>`
  }
</body>
</html>`;
}

function renderPrivacyPage(): string {
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Lift — Privacy Policy &amp; Open Dataset Rules</title>
  <style>
    :root { color-scheme: dark; }
    body { font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif; background: #0b0d12; color: #e8ecf3; max-width: 760px; margin: 0 auto; padding: 32px 20px 64px; line-height: 1.6; }
    h1, h2 { color: #fff; }
    li { margin-bottom: 6px; }
  </style>
</head>
<body>
  <h1>Lift Privacy Policy &amp; Open Dataset Rules</h1>
  <p><strong>Local-first workouts:</strong> Lift stores all workouts, templates, weights, and Apple Health data locally on your iPhone and Apple Watch. There is no user account, no analytics SDK, and no personal cloud sync.</p>
  <h2>Community Wrist IMU Dataset (On by Default, 1-Tap Opt-Out)</h2>
  <p>So no company can ever gatekeep or rugpull Apple Watch strength detection again, Lift contributes a strictly anonymized wrist-motion bundle after Watch workouts under a fresh random UUID and a CC0 1.0 Public Domain dedication. You can untick this right during onboarding before your first workout, or turn it off at any time in Settings.</p>
  <h2>What IS shared when enabled</h2>
  <ul>
    <li>50 Hz wrist motion channels (accelerometer, gyroscope, gravity) with timestamps normalized to start at <code>0.0</code> seconds.</li>
    <li>Built-in catalog exercise IDs (user-created custom exercise names are replaced with <code>custom-exercise</code>) and rep indices.</li>
    <li>Anonymized auto-detection accuracy diff (original model prediction, top candidates, confidence, confirmed/corrected/deleted outcome, and IMU-derived velocity/RIR telemetry).</li>
    <li>Apple Watch hardware model, watchOS version, wrist side, crown orientation, and detection settings.</li>
  </ul>
  <h2>What is NEVER shared</h2>
  <ul>
    <li>No name, email, Apple ID, account ID, persistent device identifier, or IP address.</li>
    <li>No Apple Health / HealthKit data (zero heart rate, calories, sleep, HRV, sex, date of birth, height, or bodyweight).</li>
    <li>No weights lifted, workout titles, workout notes, gym names, injuries, GPS/location, or exact workout dates/times (only a coarse <code>YYYY-MM</code> submission month).</li>
  </ul>
  <p>You can turn sharing off at any time in <strong>Settings &rarr; Auto Detection Control &rarr; Community Dataset</strong>. Once published under CC0, previously uploaded anonymous bundles cannot be linked back to your device.</p>
</body>
</html>`;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const origin = url.origin;

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders() });
    }

    if (request.method === "GET" && url.pathname === "/health") {
      return jsonResponse({ ok: true });
    }

    if (request.method === "GET" && url.pathname === "/privacy") {
      return new Response(renderPrivacyPage(), {
        headers: corsHeaders({ "Content-Type": "text/html; charset=utf-8", "Cache-Control": "public, max-age=3600" }),
      });
    }

    if (request.method === "GET" && (url.pathname === "/" || url.pathname === "/index.html")) {
      const entries = await loadIndexEntries(env.DATASET_BUCKET);
      const stats = computeStats(entries);
      return new Response(renderHomePage(origin, stats), {
        headers: corsHeaders({ "Content-Type": "text/html; charset=utf-8", "Cache-Control": "public, max-age=60" }),
      });
    }

    if (request.method === "GET" && url.pathname === "/api/v1/stats") {
      const entries = await loadIndexEntries(env.DATASET_BUCKET);
      return jsonResponse(computeStats(entries), 200, { "Cache-Control": "public, max-age=60" });
    }

    if (request.method === "GET" && (url.pathname === "/index.json" || url.pathname === "/api/v1/submissions")) {
      const entries = await loadIndexEntries(env.DATASET_BUCKET);
      const submissions = entries.map((e) => ({
        ...e,
        imu_url: `${origin}/files/${e.imu_key}`,
        meta_url: `${origin}/files/${e.meta_key}`,
      }));
      return jsonResponse(
        {
          schema_version: 1,
          license: "CC0-1.0",
          count: submissions.length,
          submissions,
        },
        200,
        { "Cache-Control": "public, max-age=60" }
      );
    }

    if (request.method === "GET" && url.pathname.startsWith("/files/")) {
      const key = decodeURIComponent(url.pathname.slice("/files/".length));
      if (!key.startsWith("submissions/") || key.includes("..") || (!key.endsWith(".csv.gz") && !key.endsWith(".meta.json"))) {
        return jsonResponse({ error: "Not found" }, 404);
      }
      const object = await env.DATASET_BUCKET.get(key);
      if (!object) return jsonResponse({ error: "Not found" }, 404);

      const isGzip = key.endsWith(".csv.gz");
      return new Response(object.body, {
        status: 200,
        headers: corsHeaders({
          "Content-Type": isGzip ? "application/gzip" : "application/json; charset=utf-8",
          "Cache-Control": "public, max-age=31536000, immutable",
          "Content-Disposition": `attachment; filename="${key.split("/").pop()}"`,
        }),
      });
    }

    if (request.method === "POST" && url.pathname === "/api/v1/submissions") {
      if (!(await checkRateLimit(request))) {
        return jsonResponse({ error: "Rate limit exceeded. Try again later." }, 429);
      }

      const contentType = request.headers.get("Content-Type") ?? "";
      if (!contentType.toLowerCase().includes("multipart/form-data")) {
        return jsonResponse({ error: "Expected multipart/form-data with 'meta' and 'imu' parts." }, 400);
      }

      let form: FormData;
      try {
        form = await request.formData();
      } catch {
        return jsonResponse({ error: "Malformed multipart form body." }, 400);
      }

      const metaField = form.get("meta") as string | Blob | null;
      const imuField = form.get("imu") as string | Blob | null;
      if (!metaField || !imuField || typeof imuField === "string") {
        return jsonResponse({ error: "Both 'meta' (JSON) and 'imu' (.csv.gz file) fields are required." }, 400);
      }

      const metaText = typeof metaField === "string" ? metaField : await metaField.text();
      if (metaText.length > MAX_META_BYTES) {
        return jsonResponse({ error: "Metadata payload too large." }, 413);
      }

      let parsedMeta: unknown;
      try {
        parsedMeta = JSON.parse(metaText);
      } catch {
        return jsonResponse({ error: "Invalid JSON in 'meta' field." }, 400);
      }

      const imuBytes = new Uint8Array(await imuField.arrayBuffer());
      const imuCheck = await validateGzippedIMU(imuBytes);
      if (!imuCheck.ok) {
        return jsonResponse({ error: imuCheck.error }, 400);
      }

      const submissionId = crypto.randomUUID();
      const submittedMonth = new Date().toISOString().slice(0, 7); // YYYY-MM only
      const imuKey = `submissions/${submittedMonth}/${submissionId}.csv.gz`;
      const metaKey = `submissions/${submittedMonth}/${submissionId}.meta.json`;
      const indexKey = `index/${submittedMonth}/${submissionId}.json`;

      const sanitized = sanitizeMetadata(parsedMeta, submissionId, submittedMonth, imuKey, imuBytes.byteLength);
      if (!sanitized.ok) {
        return jsonResponse({ error: sanitized.error }, 400);
      }

      const indexEntry: SubmissionIndexEntry = {
        schema_version: 1,
        submission_id: submissionId,
        submitted_month: submittedMonth,
        app_version: sanitized.meta.app_version,
        model_version: sanitized.meta.model_version,
        watch: {
          hardware_model: sanitized.meta.watch.hardware_model,
          watch_os_version: sanitized.meta.watch.watch_os_version,
          wrist_location: sanitized.meta.watch.wrist_location,
          crown_orientation: sanitized.meta.watch.crown_orientation,
          airpods_fusion_active: sanitized.meta.watch.airpods_fusion_active,
        },
        workout_summary: sanitized.meta.workout_summary,
        imu_key: imuKey,
        meta_key: metaKey,
      };

      // Append-only writes (onlyIf: etagDoesNotMatch: "*" prevents overwriting any existing object).
      await Promise.all([
        env.DATASET_BUCKET.put(imuKey, imuBytes, {
          httpMetadata: { contentType: "application/gzip" },
          onlyIf: { etagDoesNotMatch: "*" },
        }),
        env.DATASET_BUCKET.put(metaKey, JSON.stringify(sanitized.meta, null, 2), {
          httpMetadata: { contentType: "application/json; charset=utf-8" },
          onlyIf: { etagDoesNotMatch: "*" },
        }),
        env.DATASET_BUCKET.put(indexKey, JSON.stringify(indexEntry), {
          httpMetadata: { contentType: "application/json; charset=utf-8" },
          onlyIf: { etagDoesNotMatch: "*" },
        }),
      ]);

      return jsonResponse(
        {
          ok: true,
          submission_id: submissionId,
          submitted_month: submittedMonth,
          imu_url: `${origin}/files/${imuKey}`,
          meta_url: `${origin}/files/${metaKey}`,
        },
        201
      );
    }

    return jsonResponse({ error: "Not found" }, 404);
  },
};
