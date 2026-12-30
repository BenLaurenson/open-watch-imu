import Foundation

/// Public anonymized dataset contract shared between the Watch, iPhone, and the Cloudflare R2 Worker
/// (`community-dataset/src/index.ts`, CC0 1.0 Public Domain).
///
/// Strict privacy invariant: this payload NEVER includes user name, email, Apple ID, persistent device IDs,
/// HealthKit metrics (heart rate, calories, sleep, HRV, sex, DOB, height, bodyweight), weights lifted,
/// workout titles, workout notes, gym names, injuries, GPS/location, or wall-clock timestamps.
public enum CommunityDataset {
    public static let defaultBaseURL = URL(string: "https://kinetix-open-dataset.lift-app.workers.dev")!
    public static let privacyPolicyURL = defaultBaseURL.appending(path: "privacy")
    public static let modelVersion = "ExerciseEncoder-v1"
    public static let schemaVersion = 1

    /// Companion accuracy-diff file suffix transferred alongside `kinetix-workout-<ts>.csv`.
    public static let companionMetaExtension = "meta.json"

    public enum SetOutcome: String, Codable, Hashable, Sendable {
        case confirmedExact = "confirmed_exact"
        case correctedExercise = "corrected_exercise"
        case correctedReps = "corrected_reps"
        case correctedBoth = "corrected_both"
        case deletedFalsePositive = "deleted_false_positive"
        case manualUnrecognized = "manual_unrecognized"
        case assistedMachine = "assisted_machine"
    }

    public struct Candidate: Codable, Hashable, Sendable {
        public var exerciseId: String
        public var rank: Int

        public init(exerciseId: String, rank: Int) {
            self.exerciseId = exerciseId
            self.rank = rank
        }

        enum CodingKeys: String, CodingKey {
            case exerciseId = "exercise_id"
            case rank
        }
    }

    public struct RepKinematicSample: Codable, Hashable, Sendable {
        public var repIndex: Int
        public var concentricVelocityMps: Double?
        public var peakAngularSpeedRads: Double?
        public var concentricSeconds: Double
        public var eccentricSeconds: Double
        public var pauseBeforeSeconds: Double
        public var stickingPointRatio: Double?
        public var tremorRatio: Double?

        public init(
            repIndex: Int,
            concentricVelocityMps: Double?,
            peakAngularSpeedRads: Double?,
            concentricSeconds: Double,
            eccentricSeconds: Double,
            pauseBeforeSeconds: Double,
            stickingPointRatio: Double?,
            tremorRatio: Double?
        ) {
            self.repIndex = repIndex
            self.concentricVelocityMps = concentricVelocityMps
            self.peakAngularSpeedRads = peakAngularSpeedRads
            self.concentricSeconds = concentricSeconds
            self.eccentricSeconds = eccentricSeconds
            self.pauseBeforeSeconds = pauseBeforeSeconds
            self.stickingPointRatio = stickingPointRatio
            self.tremorRatio = tremorRatio
        }

        public init(repIndex: Int, telemetry: RepTelemetry) {
            self.init(
                repIndex: repIndex,
                concentricVelocityMps: telemetry.concentricVelocity,
                peakAngularSpeedRads: telemetry.peakAngularSpeed,
                concentricSeconds: telemetry.concentricSeconds,
                eccentricSeconds: telemetry.eccentricSeconds,
                pauseBeforeSeconds: telemetry.pauseBeforeSeconds,
                stickingPointRatio: telemetry.stickingPointRatio,
                tremorRatio: telemetry.tremorRatio
            )
        }

        enum CodingKeys: String, CodingKey {
            case repIndex = "rep_index"
            case concentricVelocityMps = "concentric_velocity_mps"
            case peakAngularSpeedRads = "peak_angular_speed_rads"
            case concentricSeconds = "concentric_seconds"
            case eccentricSeconds = "eccentric_seconds"
            case pauseBeforeSeconds = "pause_before_seconds"
            case stickingPointRatio = "sticking_point_ratio"
            case tremorRatio = "tremor_ratio"
        }
    }

    public struct DetectedPrediction: Codable, Hashable, Sendable {
        public var exerciseId: String?
        public var topCandidates: [Candidate]
        public var reps: Int
        public var confidence: Double?
        public var meanConcentricVelocityMps: Double?
        public var velocityLossPercent: Double?
        public var estimatedRIR: Double?
        public var rirConfidence: Double?
        public var suggestedRPE: Int?
        public var reachedFailureDetected: Bool
        public var failedRepDetected: Bool
        public var grinderScore: Double?
        /// "wrist", "head", "machine", or "manual"
        public var detectionSource: String
        public var repTelemetry: [RepKinematicSample]

        public init(
            exerciseId: String?,
            topCandidates: [Candidate],
            reps: Int,
            confidence: Double?,
            meanConcentricVelocityMps: Double?,
            velocityLossPercent: Double?,
            estimatedRIR: Double?,
            rirConfidence: Double?,
            suggestedRPE: Int?,
            reachedFailureDetected: Bool,
            failedRepDetected: Bool,
            grinderScore: Double?,
            detectionSource: String,
            repTelemetry: [RepKinematicSample]
        ) {
            self.exerciseId = exerciseId
            self.topCandidates = topCandidates
            self.reps = reps
            self.confidence = confidence
            self.meanConcentricVelocityMps = meanConcentricVelocityMps
            self.velocityLossPercent = velocityLossPercent
            self.estimatedRIR = estimatedRIR
            self.rirConfidence = rirConfidence
            self.suggestedRPE = suggestedRPE
            self.reachedFailureDetected = reachedFailureDetected
            self.failedRepDetected = failedRepDetected
            self.grinderScore = grinderScore
            self.detectionSource = detectionSource
            self.repTelemetry = repTelemetry
        }

        enum CodingKeys: String, CodingKey {
            case exerciseId = "exercise_id"
            case topCandidates = "top_candidates"
            case reps
            case confidence
            case meanConcentricVelocityMps = "mean_concentric_velocity_mps"
            case velocityLossPercent = "velocity_loss_percent"
            case estimatedRIR = "estimated_rir"
            case rirConfidence = "rir_confidence"
            case suggestedRPE = "suggested_rpe"
            case reachedFailureDetected = "reached_failure_detected"
            case failedRepDetected = "failed_rep_detected"
            case grinderScore = "grinder_score"
            case detectionSource = "detection_source"
            case repTelemetry = "rep_telemetry"
        }
    }

    public struct FinalSet: Codable, Hashable, Sendable {
        public var exerciseId: String
        public var reps: Int
        public var setType: String
        public var userRPE: Int?
        public var reachedFailure: Bool
        public var isAutoDetected: Bool

        public init(
            exerciseId: String,
            reps: Int,
            setType: String,
            userRPE: Int?,
            reachedFailure: Bool,
            isAutoDetected: Bool
        ) {
            self.exerciseId = exerciseId
            self.reps = reps
            self.setType = setType
            self.userRPE = userRPE
            self.reachedFailure = reachedFailure
            self.isAutoDetected = isAutoDetected
        }

        enum CodingKeys: String, CodingKey {
            case exerciseId = "exercise_id"
            case reps
            case setType = "set_type"
            case userRPE = "user_rpe"
            case reachedFailure = "reached_failure"
            case isAutoDetected = "is_auto_detected"
        }
    }

    public struct SetEvent: Codable, Hashable, Sendable {
        /// Fresh 8-char random ID matching the `set_id` column in the anonymized IMU CSV.
        public var setId: String
        public var outcome: SetOutcome
        public var startOffsetSeconds: Double?
        public var endOffsetSeconds: Double?
        public var detected: DetectedPrediction?
        public var final: FinalSet?

        public init(
            setId: String,
            outcome: SetOutcome,
            startOffsetSeconds: Double?,
            endOffsetSeconds: Double?,
            detected: DetectedPrediction?,
            final: FinalSet?
        ) {
            self.setId = setId
            self.outcome = outcome
            self.startOffsetSeconds = startOffsetSeconds
            self.endOffsetSeconds = endOffsetSeconds
            self.detected = detected
            self.final = final
        }

        enum CodingKeys: String, CodingKey {
            case setId = "set_id"
            case outcome
            case startOffsetSeconds = "start_offset_s"
            case endOffsetSeconds = "end_offset_s"
            case detected
            case final
        }
    }

    public struct WatchInfo: Codable, Hashable, Sendable {
        public var hardwareModel: String
        public var watchOSVersion: String
        public var wristLocation: String
        public var crownOrientation: String
        public var screenWidthPt: Double?
        public var screenHeightPt: Double?
        public var airPodsFusionEnabled: Bool
        public var airPodsFusionActive: Bool
        public var assistedMachineModeEnabled: Bool
        public var personalizedModelEnabled: Bool
        public var minimumRepThreshold: Int

        public init(
            hardwareModel: String = "unknown",
            watchOSVersion: String = "unknown",
            wristLocation: String = "unknown",
            crownOrientation: String = "unknown",
            screenWidthPt: Double? = nil,
            screenHeightPt: Double? = nil,
            airPodsFusionEnabled: Bool = false,
            airPodsFusionActive: Bool = false,
            assistedMachineModeEnabled: Bool = true,
            personalizedModelEnabled: Bool = true,
            minimumRepThreshold: Int = 3
        ) {
            self.hardwareModel = hardwareModel
            self.watchOSVersion = watchOSVersion
            self.wristLocation = wristLocation
            self.crownOrientation = crownOrientation
            self.screenWidthPt = screenWidthPt
            self.screenHeightPt = screenHeightPt
            self.airPodsFusionEnabled = airPodsFusionEnabled
            self.airPodsFusionActive = airPodsFusionActive
            self.assistedMachineModeEnabled = assistedMachineModeEnabled
            self.personalizedModelEnabled = personalizedModelEnabled
            self.minimumRepThreshold = minimumRepThreshold
        }

        enum CodingKeys: String, CodingKey {
            case hardwareModel = "hardware_model"
            case watchOSVersion = "watch_os_version"
            case wristLocation = "wrist_location"
            case crownOrientation = "crown_orientation"
            case screenWidthPt = "screen_width_pt"
            case screenHeightPt = "screen_height_pt"
            case airPodsFusionEnabled = "airpods_fusion_enabled"
            case airPodsFusionActive = "airpods_fusion_active"
            case assistedMachineModeEnabled = "assisted_machine_mode_enabled"
            case personalizedModelEnabled = "personalized_model_enabled"
            case minimumRepThreshold = "minimum_rep_threshold"
        }
    }

    public struct WorkoutSummary: Codable, Hashable, Sendable {
        public var durationSeconds: Double
        public var totalSamples: Int
        public var sampleRateHz: Double

        public init(durationSeconds: Double, totalSamples: Int, sampleRateHz: Double) {
            self.durationSeconds = durationSeconds
            self.totalSamples = totalSamples
            self.sampleRateHz = sampleRateHz
        }

        enum CodingKeys: String, CodingKey {
            case durationSeconds = "duration_seconds"
            case totalSamples = "total_samples"
            case sampleRateHz = "sample_rate_hz"
        }
    }

    public struct SubmissionMetadata: Codable, Hashable, Sendable {
        public var schemaVersion: Int
        public var appVersion: String
        public var modelVersion: String
        public var watch: WatchInfo
        public var workoutSummary: WorkoutSummary
        public var sets: [SetEvent]

        public init(
            schemaVersion: Int = CommunityDataset.schemaVersion,
            appVersion: String,
            modelVersion: String = CommunityDataset.modelVersion,
            watch: WatchInfo,
            workoutSummary: WorkoutSummary,
            sets: [SetEvent]
        ) {
            self.schemaVersion = schemaVersion
            self.appVersion = appVersion
            self.modelVersion = modelVersion
            self.watch = watch
            self.workoutSummary = workoutSummary
            self.sets = sets
        }

        enum CodingKeys: String, CodingKey {
            case schemaVersion = "schema_version"
            case appVersion = "app_version"
            case modelVersion = "model_version"
            case watch
            case workoutSummary = "workout_summary"
            case sets
        }
    }

    /// Replaces user-created custom exercise IDs with `"custom-exercise"` so free-text names never enter the public dataset.
    public static func publicExerciseId(_ rawId: String, builtInIds: Set<String>) -> String {
        if rawId == InferenceOutput.nullLabel || rawId == DetectedSetEvent.unknownExerciseId {
            return rawId
        }
        return builtInIds.contains(rawId) ? rawId : "custom-exercise"
    }

    /// Classifies how the user's final confirmed set compares to the detector's original prediction.
    public static func outcome(
        detectedExerciseId: String?,
        detectedReps: Int?,
        detectionSource: String?,
        finalExerciseId: String?,
        finalReps: Int?
    ) -> SetOutcome {
        guard let finalExerciseId, let finalReps else {
            return .deletedFalsePositive
        }
        guard let detectedExerciseId, let detectedReps else {
            return .manualUnrecognized
        }
        if detectionSource == "machine" {
            return .assistedMachine
        }
        let sameExercise = detectedExerciseId == finalExerciseId
        let sameReps = detectedReps == finalReps
        switch (sameExercise, sameReps) {
        case (true, true): return .confirmedExact
        case (false, true): return .correctedExercise
        case (true, false): return .correctedReps
        case (false, false): return .correctedBoth
        }
    }

    public struct ScrubbedCSVResult: Sendable {
        public let csvData: Data
        public let sampleCount: Int
        public let durationSeconds: Double
        public let sampleRateHz: Double
        public let firstTimestamp: Double
        /// Maps original `set_id` tokens in the raw CSV to fresh anonymous 8-char hex tokens.
        public let setIdMap: [String: String]
        /// Ordered set spans inferred from the scrubbed CSV (fallback when no companion metadata file exists).
        public let inferredSets: [(setId: String, exerciseId: String, reps: Int, startOffset: Double, endOffset: Double)]
    }

    /// Scrubs a raw Watch IMU CSV for public release:
    /// - Re-zeros `timestamp` so the first sample is `0.0000` (removes device uptime).
    /// - Replaces any non-catalog `exercise_id` with `"custom-exercise"`.
    /// - Replaces every `set_id` with a fresh random 8-character hex ID (deterministic within one workout).
    public static func scrubIMUCSV(
        _ rawData: Data,
        builtInExerciseIds: Set<String>,
        setIdRemap: [String: String] = [:]
    ) -> ScrubbedCSVResult? {
        guard let text = String(data: rawData, encoding: .utf8) else { return nil }
        var lines = text.split(whereSeparator: \.isNewline)
        guard lines.count >= 2 else { return nil }
        guard lines[0].trimmingCharacters(in: .whitespaces) == WatchIMURecorder.csvHeader else { return nil }
        lines.removeFirst()

        var out = Data((WatchIMURecorder.csvHeader + "\n").utf8)
        out.reserveCapacity(rawData.count)

        var firstTimestamp: Double?
        var lastTimestamp: Double = 0
        var sampleCount = 0
        var remap = setIdRemap
        var spanOrder: [String] = []
        var spanInfo: [String: (exerciseId: String, maxRep: Int, start: Double, end: Double)] = [:]

        for rawLine in lines {
            let cols = rawLine.split(separator: ",", omittingEmptySubsequences: false)
            guard cols.count == 13, let ts = Double(cols[0]), ts.isFinite else { continue }
            let base = firstTimestamp ?? ts
            if firstTimestamp == nil { firstTimestamp = base }
            let rel = max(0, ts - base)
            lastTimestamp = max(lastTimestamp, rel)

            let rawEx = cols[10].trimmingCharacters(in: CharacterSet(charactersIn: "\""))
            let pubEx = publicExerciseId(rawEx, builtInIds: builtInExerciseIds)
            let rawSetId = cols[11].trimmingCharacters(in: CharacterSet(charactersIn: "\""))
            let anonSetId: String
            if let existing = remap[rawSetId] {
                anonSetId = existing
            } else {
                let fresh = String(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(8)).lowercased()
                remap[rawSetId] = fresh
                anonSetId = fresh
            }
            let repIdx = Int(cols[12].trimmingCharacters(in: .whitespaces)) ?? 0

            if pubEx != InferenceOutput.nullLabel {
                if var existing = spanInfo[anonSetId] {
                    existing.maxRep = max(existing.maxRep, repIdx)
                    existing.end = max(existing.end, rel)
                    spanInfo[anonSetId] = existing
                } else {
                    spanOrder.append(anonSetId)
                    spanInfo[anonSetId] = (pubEx, repIdx, rel, rel)
                }
            }

            var line = String(format: "%.4f", rel)
            for i in 1...9 {
                line += ","
                line += cols[i]
            }
            line += ",\(pubEx),\(anonSetId),\(repIdx)\n"
            out.append(contentsOf: line.utf8)
            sampleCount += 1
        }

        guard let first = firstTimestamp, sampleCount >= 50 else { return nil }
        let duration = max(0, lastTimestamp)
        let rate = duration > 0.5 ? Double(sampleCount) / duration : 50.0
        let inferred = spanOrder.compactMap { sid -> (String, String, Int, Double, Double)? in
            guard let info = spanInfo[sid] else { return nil }
            return (sid, info.exerciseId, info.maxRep, info.start, info.end)
        }
        return ScrubbedCSVResult(
            csvData: out,
            sampleCount: sampleCount,
            durationSeconds: duration,
            sampleRateHz: rate,
            firstTimestamp: first,
            setIdMap: remap,
            inferredSets: inferred
        )
    }

    /// Applies the anonymized CSV's `firstTimestamp` and `setIdMap` to a Watch-exported `SubmissionMetadata`
    /// so every `set_id` and `start_offset_s` / `end_offset_s` aligns 1:1 with the scrubbed CSV.
    public static func anonymizeMetadata(
        _ raw: SubmissionMetadata,
        scrubbed: ScrubbedCSVResult,
        builtInExerciseIds: Set<String>
    ) -> SubmissionMetadata {
        var meta = raw
        meta.schemaVersion = schemaVersion
        meta.workoutSummary = WorkoutSummary(
            durationSeconds: (scrubbed.durationSeconds / 10.0).rounded() * 10.0,
            totalSamples: scrubbed.sampleCount,
            sampleRateHz: (scrubbed.sampleRateHz * 10.0).rounded() / 10.0
        )
        meta.sets = raw.sets.map { event in
            var copy = event
            if let mapped = scrubbed.setIdMap[event.setId] {
                copy.setId = mapped
            } else {
                copy.setId = String(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(8)).lowercased()
            }
            if let start = event.startOffsetSeconds {
                copy.startOffsetSeconds = max(0, ((start - scrubbed.firstTimestamp) * 1000).rounded() / 1000)
            }
            if let end = event.endOffsetSeconds {
                copy.endOffsetSeconds = max(0, ((end - scrubbed.firstTimestamp) * 1000).rounded() / 1000)
            }
            if var det = copy.detected {
                if let ex = det.exerciseId { det.exerciseId = publicExerciseId(ex, builtInIds: builtInExerciseIds) }
                det.topCandidates = det.topCandidates.map {
                    Candidate(exerciseId: publicExerciseId($0.exerciseId, builtInIds: builtInExerciseIds), rank: $0.rank)
                }
                copy.detected = det
            }
            if var fin = copy.final {
                fin.exerciseId = publicExerciseId(fin.exerciseId, builtInIds: builtInExerciseIds)
                copy.final = fin
            }
            return copy
        }
        return meta
    }

    /// Fallback metadata built solely from a scrubbed IMU CSV when a recording predates companion `.meta.json`.
    public static func fallbackMetadata(
        from scrubbed: ScrubbedCSVResult,
        appVersion: String,
        config: AutoDetectionConfig
    ) -> SubmissionMetadata {
        let sets = scrubbed.inferredSets.map { span in
            SetEvent(
                setId: span.setId,
                outcome: .confirmedExact,
                startOffsetSeconds: (span.startOffset * 1000).rounded() / 1000,
                endOffsetSeconds: (span.endOffset * 1000).rounded() / 1000,
                detected: nil,
                final: FinalSet(
                    exerciseId: span.exerciseId,
                    reps: span.reps,
                    setType: "regular",
                    userRPE: nil,
                    reachedFailure: false,
                    isAutoDetected: true
                )
            )
        }
        return SubmissionMetadata(
            appVersion: appVersion,
            watch: WatchInfo(
                airPodsFusionEnabled: config.airPodsMotionFusionEnabled,
                assistedMachineModeEnabled: config.assistedMachineDetectionEnabled,
                personalizedModelEnabled: config.usePersonalizedModel,
                minimumRepThreshold: config.minimumRepThreshold
            ),
            workoutSummary: WorkoutSummary(
                durationSeconds: (scrubbed.durationSeconds / 10.0).rounded() * 10.0,
                totalSamples: scrubbed.sampleCount,
                sampleRateHz: (scrubbed.sampleRateHz * 10.0).rounded() / 10.0
            ),
            sets: sets
        )
    }
}
