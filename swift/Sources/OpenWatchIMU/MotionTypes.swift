import Foundation

/// Compact JSON helper matching the watch/phone wire format.
public enum KinetixJSON {
    public static func encode<T: Encodable>(_ value: T) throws -> Data {
        try JSONEncoder().encode(value)
    }

    public static func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        try JSONDecoder().decode(type, from: data)
    }
}

extension KeyedDecodingContainer {
    func value<T: Decodable>(_ key: Key, default fallback: T) throws -> T {
        try decodeIfPresent(T.self, forKey: key) ?? fallback
    }
}

/// Minimal exercise category used by `AssistedMachineDetector`.
public enum ExerciseCategory: String, Codable, CaseIterable, Identifiable, Sendable, Hashable {
    case strength, cardio, mobility
    public var id: String { rawValue }
}

/// Minimal exercise descriptor used by `AssistedMachineDetector`.
public struct ExerciseInfo: Codable, Hashable, Identifiable, Sendable {
    public var id: String
    public var name: String
    public var category: ExerciseCategory
    public var isAutoDetected: Bool

    public init(id: String, name: String = "", category: ExerciseCategory = .strength, isAutoDetected: Bool = false) {
        self.id = id
        self.name = name
        self.category = category
        self.isAutoDetected = isAutoDetected
    }
}

/// High-level training goal used in `AutoDetectionConfig`.
public enum TrainingGoal: String, Codable, CaseIterable, Identifiable, Sendable, Hashable {
    case strength, hypertrophy, power, endurance
    public var id: String { rawValue }
}

/// How one rep was lifted. Speeds and ratios are nil when the wrist did not show them.
public struct RepTelemetry: Codable, Hashable, Sendable {
    /// Mean lifting speed in metres per second. Nil when the hand holds the floor or a bar.
    public var concentricVelocity: Double?
    /// Fastest turn of the forearm while lifting, in rad/s. Measured on every exercise.
    public var peakAngularSpeed: Double?
    public var concentricSeconds: Double
    public var eccentricSeconds: Double
    /// Time spent still since the previous rep was lifted, at both ends of the movement. 0 for the first rep.
    public var pauseBeforeSeconds: Double
    /// Slowest moment in the middle of the lift as a share of its fastest, 0...1. Below 0.45 is a clear sticking point.
    public var stickingPointRatio: Double?
    /// Shaking at 6 to 12 Hz while lifting, compared with the first two reps. 1 is as steady as a fresh rep.
    public var tremorRatio: Double?

    public init(
        concentricVelocity: Double? = nil,
        peakAngularSpeed: Double? = nil,
        concentricSeconds: Double = 0,
        eccentricSeconds: Double = 0,
        pauseBeforeSeconds: Double = 0,
        stickingPointRatio: Double? = nil,
        tremorRatio: Double? = nil
    ) {
        self.concentricVelocity = concentricVelocity
        self.peakAngularSpeed = peakAngularSpeed
        self.concentricSeconds = concentricSeconds
        self.eccentricSeconds = eccentricSeconds
        self.pauseBeforeSeconds = pauseBeforeSeconds
        self.stickingPointRatio = stickingPointRatio
        self.tremorRatio = tremorRatio
    }
}

/// How fast the first rep of a set moved at a weight.
public struct LVPObservation: Codable, Hashable, Sendable {
    public var date: Date
    public var weightKg: Double
    public var rep1Velocity: Double
    public var estimatedRIR: Double?
    public var isConfirmed: Bool

    public init(
        date: Date,
        weightKg: Double,
        rep1Velocity: Double,
        estimatedRIR: Double? = nil,
        isConfirmed: Bool = false
    ) {
        self.date = date
        self.weightKg = weightKg
        self.rep1Velocity = rep1Velocity
        self.estimatedRIR = estimatedRIR
        self.isConfirmed = isConfirmed
    }
}

/// Personal load-velocity profile for one exercise, learned online by `PersonalLVPStore`.
public struct PersonalLVPProfile: Codable, Hashable, Identifiable, Sendable {
    public static let maximumObservations = 40

    public var id: String { exerciseId }
    public var exerciseId: String
    public var terminalVelocity: Double?
    public var velocityPerRIR: Double?
    public var terminalDurationMultiplier: Double?
    public var loadVelocitySlope: Double?
    public var loadVelocityIntercept: Double?
    public var observations: [LVPObservation]
    public var calibrationCount: Int
    public var updatedAt: Date

    public init(
        exerciseId: String,
        terminalVelocity: Double? = nil,
        velocityPerRIR: Double? = nil,
        terminalDurationMultiplier: Double? = nil,
        loadVelocitySlope: Double? = nil,
        loadVelocityIntercept: Double? = nil,
        observations: [LVPObservation] = [],
        calibrationCount: Int = 0,
        updatedAt: Date
    ) {
        self.exerciseId = exerciseId
        self.terminalVelocity = terminalVelocity
        self.velocityPerRIR = velocityPerRIR
        self.terminalDurationMultiplier = terminalDurationMultiplier
        self.loadVelocitySlope = loadVelocitySlope
        self.loadVelocityIntercept = loadVelocityIntercept
        self.observations = Array(observations.suffix(Self.maximumObservations))
        self.calibrationCount = calibrationCount
        self.updatedAt = updatedAt
    }
}

/// Effort and telemetry snapshot for standalone motion-pipeline usage (no UI or persistence dependencies).
public struct SetSnapshot: Codable, Hashable, Sendable {
    public var rpe: Int?
    public var meanConcentricVelocity: Double?
    public var velocityLossPercent: Double?
    public var estimatedRIR: Double?
    public var rirConfidence: Double?
    public var reachedFailure: Bool
    public var failedRepDetected: Bool
    public var grinderScore: Double?
    public var repTelemetry: [RepTelemetry]

    /// Lowest `rirConfidence` at which `estimatedRIR` is worth acting on.
    public static let usableRIRConfidence = 0.4

    public init(
        rpe: Int? = nil,
        meanConcentricVelocity: Double? = nil,
        velocityLossPercent: Double? = nil,
        estimatedRIR: Double? = nil,
        rirConfidence: Double? = nil,
        reachedFailure: Bool = false,
        failedRepDetected: Bool = false,
        grinderScore: Double? = nil,
        repTelemetry: [RepTelemetry] = []
    ) {
        self.rpe = rpe
        self.meanConcentricVelocity = meanConcentricVelocity
        self.velocityLossPercent = velocityLossPercent
        self.estimatedRIR = estimatedRIR
        self.rirConfidence = rirConfidence
        self.reachedFailure = reachedFailure
        self.failedRepDetected = failedRepDetected
        self.grinderScore = grinderScore
        self.repTelemetry = repTelemetry
    }

    /// Reps left at the end of the set from the best available source: failure, user rating, or confident sensor estimate.
    public var effectiveRIR: Double? {
        if reachedFailure { return 0 }
        if let rpe { return Double(max(0, 10 - rpe)) }
        guard let estimatedRIR, estimatedRIR.isFinite, (rirConfidence ?? 0) >= Self.usableRIRConfidence else { return nil }
        return max(0, estimatedRIR)
    }
}

/// 5-zone heart rate configuration used by `HeartRateZoneTracker`.
public struct HeartRateZoneConfig: Codable, Hashable, Sendable {
    public var maxHeartRate: Int
    public var zone1UpperPct: Int
    public var zone2UpperPct: Int
    public var zone3UpperPct: Int
    public var zone4UpperPct: Int

    public init(
        maxHeartRate: Int,
        zone1UpperPct: Int = 59,
        zone2UpperPct: Int = 69,
        zone3UpperPct: Int = 79,
        zone4UpperPct: Int = 89
    ) {
        self.maxHeartRate = maxHeartRate
        self.zone1UpperPct = zone1UpperPct
        self.zone2UpperPct = zone2UpperPct
        self.zone3UpperPct = zone3UpperPct
        self.zone4UpperPct = zone4UpperPct
    }

    public init(age: Int) {
        self.init(maxHeartRate: Self.defaultMaxHeartRate(age: age))
    }

    public static func defaultMaxHeartRate(age: Int) -> Int {
        Int((208.0 - 0.7 * Double(age)).rounded())
    }

    public func zone(forHeartRate bpm: Double) -> Int {
        guard maxHeartRate > 0, bpm.isFinite else { return 1 }
        let percent = bpm / Double(maxHeartRate) * 100
        if percent < Double(zone1UpperPct + 1) { return 1 }
        if percent < Double(zone2UpperPct + 1) { return 2 }
        if percent < Double(zone3UpperPct + 1) { return 3 }
        if percent < Double(zone4UpperPct + 1) { return 4 }
        return 5
    }
}

/// Configuration knobs for automatic set detection and community dataset packaging.
public struct AutoDetectionConfig: Codable, Hashable, Sendable {
    public var enabledByDefault: Bool
    public var aiLearningEnabled: Bool
    public var minimumRepThreshold: Int
    public var usePersonalizedModel: Bool
    public var autoUpdateValuesOnWatch: Bool
    public var globalRestAlarmEnabled: Bool
    public var globalRestAlarmSeconds: Int
    public var restAlarmAudioPrompt: Bool
    public var trainingGoal: TrainingGoal
    public var velocityCutoffHapticEnabled: Bool
    public var velocityCutoffPercent: Int {
        didSet { velocityCutoffPercent = Self.clampedCutoff(velocityCutoffPercent) }
    }
    public var assistedMachineDetectionEnabled: Bool
    public var airPodsMotionFusionEnabled: Bool
    public var wristPTCoachingEnabled: Bool
    public var shareAnonymizedCommunityData: Bool

    public static let velocityCutoffRange = 10 ... 45

    private static func clampedCutoff(_ percent: Int) -> Int {
        min(velocityCutoffRange.upperBound, max(velocityCutoffRange.lowerBound, percent))
    }

    public init(
        enabledByDefault: Bool = true,
        aiLearningEnabled: Bool = true,
        minimumRepThreshold: Int = 3,
        usePersonalizedModel: Bool = true,
        autoUpdateValuesOnWatch: Bool = false,
        globalRestAlarmEnabled: Bool = true,
        globalRestAlarmSeconds: Int = 120,
        restAlarmAudioPrompt: Bool = false,
        trainingGoal: TrainingGoal = .hypertrophy,
        velocityCutoffHapticEnabled: Bool = false,
        velocityCutoffPercent: Int = 20,
        assistedMachineDetectionEnabled: Bool = true,
        airPodsMotionFusionEnabled: Bool = true,
        wristPTCoachingEnabled: Bool = true,
        shareAnonymizedCommunityData: Bool = true
    ) {
        self.enabledByDefault = enabledByDefault
        self.aiLearningEnabled = aiLearningEnabled
        self.minimumRepThreshold = minimumRepThreshold
        self.usePersonalizedModel = usePersonalizedModel
        self.autoUpdateValuesOnWatch = autoUpdateValuesOnWatch
        self.globalRestAlarmEnabled = globalRestAlarmEnabled
        self.globalRestAlarmSeconds = globalRestAlarmSeconds
        self.restAlarmAudioPrompt = restAlarmAudioPrompt
        self.trainingGoal = trainingGoal
        self.velocityCutoffHapticEnabled = velocityCutoffHapticEnabled
        self.velocityCutoffPercent = Self.clampedCutoff(velocityCutoffPercent)
        self.assistedMachineDetectionEnabled = assistedMachineDetectionEnabled
        self.airPodsMotionFusionEnabled = airPodsMotionFusionEnabled
        self.wristPTCoachingEnabled = wristPTCoachingEnabled
        self.shareAnonymizedCommunityData = shareAnonymizedCommunityData
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let base = AutoDetectionConfig()
        self.init(
            enabledByDefault: try c.value(.enabledByDefault, default: base.enabledByDefault),
            aiLearningEnabled: try c.value(.aiLearningEnabled, default: base.aiLearningEnabled),
            minimumRepThreshold: try c.value(.minimumRepThreshold, default: base.minimumRepThreshold),
            usePersonalizedModel: try c.value(.usePersonalizedModel, default: base.usePersonalizedModel),
            autoUpdateValuesOnWatch: try c.value(.autoUpdateValuesOnWatch, default: base.autoUpdateValuesOnWatch),
            globalRestAlarmEnabled: try c.value(.globalRestAlarmEnabled, default: base.globalRestAlarmEnabled),
            globalRestAlarmSeconds: try c.value(.globalRestAlarmSeconds, default: base.globalRestAlarmSeconds),
            restAlarmAudioPrompt: try c.value(.restAlarmAudioPrompt, default: base.restAlarmAudioPrompt),
            trainingGoal: try c.value(.trainingGoal, default: base.trainingGoal),
            velocityCutoffHapticEnabled: try c.value(.velocityCutoffHapticEnabled, default: base.velocityCutoffHapticEnabled),
            velocityCutoffPercent: try c.value(.velocityCutoffPercent, default: base.velocityCutoffPercent),
            assistedMachineDetectionEnabled: try c.value(.assistedMachineDetectionEnabled, default: base.assistedMachineDetectionEnabled),
            airPodsMotionFusionEnabled: try c.value(.airPodsMotionFusionEnabled, default: base.airPodsMotionFusionEnabled),
            wristPTCoachingEnabled: try c.value(.wristPTCoachingEnabled, default: base.wristPTCoachingEnabled),
            shareAnonymizedCommunityData: try c.value(.shareAnonymizedCommunityData, default: base.shareAnonymizedCommunityData)
        )
    }
}

/// 1-shot personal exercise prototype learned from a 64-D L2-normalized embedding.
public struct MovementPrototypeSnapshot: Codable, Hashable, Identifiable, Sendable {
    public static let embeddingDimension = 64

    public var id: UUID
    public var exerciseId: String
    public var embedding: [Float]
    public var sampleCount: Int
    public var updatedAt: Date

    public init(
        id: UUID = UUID(),
        exerciseId: String,
        embedding: [Float],
        sampleCount: Int = 1,
        updatedAt: Date
    ) {
        self.id = id
        self.exerciseId = exerciseId
        self.embedding = embedding
        self.sampleCount = sampleCount
        self.updatedAt = updatedAt
    }
}
