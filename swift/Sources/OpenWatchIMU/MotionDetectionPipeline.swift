import Foundation

public struct DetectedSetEvent: Hashable, Identifiable, Sendable {
    /// `exerciseId` when nothing is known about the exercise: no model, no matching prototype and no routine.
    /// The user has to pick it.
    public static let unknownExerciseId = "unknown"

    public let id: UUID
    public internal(set) var exerciseId: String
    /// Up to three exercises, best first. Starts with `exerciseId` unless that is unknown.
    public internal(set) var candidateExerciseIds: [String]
    /// 0...1
    public internal(set) var confidence: Double
    public let reps: Int
    public let startedAt: Date
    public let endedAt: Date
    /// Metres per second.
    public internal(set) var meanConcentricVelocity: Double?
    public internal(set) var velocityLossPercent: Double?
    /// 1...10
    public internal(set) var suggestedRPE: Int?
    /// 64 values, L2-normalised. All zero when the set could not be described, and then nothing is learned from it.
    public let embedding: [Float]
    /// Reps left at the end of the set, 0...6. Nil when nothing could be measured.
    public internal(set) var estimatedRIR: Double?
    /// 0...1. Below `SetSnapshot.usableRIRConfidence` the estimate is a guess.
    public internal(set) var rirConfidence: Double?
    public internal(set) var reachedFailure: Bool
    /// After the last counted rep another one was started and not finished.
    public let failedRepDetected: Bool
    /// How much the last reps looked like a grind, 0...1.
    public let grinderScore: Double?
    /// One entry per rep that could be measured, in order.
    public let repTelemetry: [RepTelemetry]
    /// Everything measured about the effort, for `PersonalLVPStore.recordSet` once the user has confirmed the set.
    public let effort: SetEffortAnalysis?

    public init(
        id: UUID = UUID(),
        exerciseId: String,
        candidateExerciseIds: [String],
        confidence: Double,
        reps: Int,
        startedAt: Date,
        endedAt: Date,
        meanConcentricVelocity: Double? = nil,
        velocityLossPercent: Double? = nil,
        suggestedRPE: Int? = nil,
        embedding: [Float],
        estimatedRIR: Double? = nil,
        rirConfidence: Double? = nil,
        reachedFailure: Bool = false,
        failedRepDetected: Bool = false,
        grinderScore: Double? = nil,
        repTelemetry: [RepTelemetry] = [],
        effort: SetEffortAnalysis? = nil
    ) {
        self.id = id
        self.exerciseId = exerciseId
        self.candidateExerciseIds = candidateExerciseIds
        self.confidence = confidence
        self.reps = reps
        self.startedAt = startedAt
        self.endedAt = endedAt
        self.meanConcentricVelocity = meanConcentricVelocity
        self.velocityLossPercent = velocityLossPercent
        self.suggestedRPE = suggestedRPE
        self.embedding = embedding
        self.estimatedRIR = estimatedRIR
        self.rirConfidence = rirConfidence
        self.reachedFailure = reachedFailure
        self.failedRepDetected = failedRepDetected
        self.grinderScore = grinderScore
        self.repTelemetry = repTelemetry
        self.effort = effort
    }

    public var isIdentified: Bool { exerciseId != Self.unknownExerciseId }
}

extension SetSnapshot {
    /// Copies everything a detected set says about speed and effort.
    public mutating func recordEffort(of event: DetectedSetEvent) {
        meanConcentricVelocity = event.meanConcentricVelocity
        velocityLossPercent = event.velocityLossPercent
        estimatedRIR = event.estimatedRIR
        rirConfidence = event.rirConfidence
        reachedFailure = event.reachedFailure
        failedRepDetected = event.failedRepDetected
        grinderScore = event.grinderScore
        repTelemetry = event.repTelemetry
    }

    /// Forgets what the sensors measured, for a set that is no longer logged. The user's own rating stays.
    public mutating func clearEffort() {
        meanConcentricVelocity = nil
        velocityLossPercent = nil
        estimatedRIR = nil
        rirConfidence = nil
        reachedFailure = false
        failedRepDetected = false
        grinderScore = nil
        repTelemetry = []
    }

    /// The user says how many reps were left. 0 is failure, and 3 stands for three or more.
    ///
    /// Also takes back a failure that only the sensors saw. Setting `rpe` alone would not, and `effectiveRIR` puts
    /// failure first.
    public mutating func confirm(repsInReserve: Int) {
        rpe = min(10, max(1, 10 - repsInReserve))
        reachedFailure = repsInReserve <= 0
    }
}

public enum MotionDetectorState: Hashable, Sendable {
    case idle
    /// `exerciseId` is nil until something suggests which exercise it is.
    case detecting(exerciseId: String?, liveReps: Int, confidence: Double)
    /// Lasts until the next evaluation, half a second later.
    case setCompleted(DetectedSetEvent)
}

/// Finds sets in a live stream of wrist motion.
///
/// 1. Every half second the last 2.56 s go to the inference backend. A set opens once enough active windows have
///    added up, or as soon as the last seconds hold a whole set, because three quick reps are over before that.
/// 2. While a set is open, the rep counter runs over all of it, and the exercise is chosen from the pooled model
///    output, the user's prototypes, the routine and recent sets.
/// 3. The set closes when the wrist rests, or some time after the rep rhythm stops. It is reported only when the
///    reps and the model together make a convincing set.
///
/// Feed batches from one task, in order. Separate tasks could deliver them out of order.
public actor MotionDetectionPipeline {
    enum Tuning {
        static let activeProbability = 0.5
        /// Lower than the opening threshold, so one doubtful window does not split a set.
        static let stillActiveProbability = 0.35
        /// Average activity that is enough for a set whose reps repeat at least as well as `clearRhythm`.
        static let leastActivity = 0.4
        static let clearRhythm = 0.6
        /// Consistency of reps that are clearly one and the same movement.
        static let sameMovement = 0.8
        /// The same when the model can name the exercise.
        static let similarMovement = 0.5
        /// The same for a hand on a bar that moves as only a pull-up does.
        static let similarPulls = 0.6
        /// Pull-ups that take longer than any swing. Once there are this many, a rest between two of them is no reason
        /// to doubt the others.
        static let slowPullsToCount = 4
        /// Average activity of the last windows at which reps that are much alike go on.
        static let doubtfulActivity = 0.25
        /// The model has seen few people hang from a bar or hold the floor, so it can hesitate on someone's own
        /// form. Above this activity a steady rocking of the forearm over a planted hand decides instead.
        static let hesitantProbability = 0.18
        static let fixedHandRhythm = 0.55
        /// The model gives very slow, strict reps even less. They count when the rhythm leaves no doubt.
        static let faintProbability = 0.08
        static let faintRhythm = 0.85
        /// Windows averaged to tell whether such a set goes on, 4 s.
        static let recentWindows = 8
        /// Activity above the threshold that has to add up before a set opens: four certain windows, or eight
        /// likely ones. Getting into a plank or grabbing a bar looks like lifting for a second or two. Reps made
        /// in the meantime are not lost, because the set starts with the pre-roll.
        static let evidenceToOpen = 1.6
        /// Activity in the pre-roll that makes it worth looking for reps, summed over the windows.
        static let activityToCount = 1.0
        /// Reps that open a set by themselves.
        static let leastRepsToProve = 3
        /// Convincing counts, half a second apart, that prove a set even when the last one fails. A single one can be
        /// chance.
        static let timesToProve = 2
        /// How fast that sum shrinks during a pause, compared with how fast it grew.
        static let fading = 0.5
        /// Average activity at which the model leaves no doubt that the set goes on.
        static let surelyLifting = 0.8
        /// Rest that ends a set, in seconds. Longer than a normal pause between reps.
        static let idleGap = 2.75
        /// The same until there are two reps to tell the pace from. Alternating arms, each waits for the other.
        static let firstGap = 4.0
        /// Very slow reps may pause for longer, up to this.
        static let longestGap = 6.0
        /// Ends a set when the wrist keeps moving but no rep follows, as when unloading the bar. Longer than
        /// `idleGap`, because a rep can go unrecognised until the next one confirms it.
        static let rhythmGap = 6.0
        /// Gives up on motion that does not turn into a set.
        static let patience = 20.0
        /// The same while the model is sure that the lifter goes on. Very slow reps take a while to show.
        static let longPatience = 45.0
        static let longestSet = 300.0
        /// Motion kept while no set is open, because the first rep starts before it is recognised.
        static let preRoll = 12.0
        /// This many doubtful windows in a row separate two stretches of lifting.
        static let windowsToSplit = 3
        /// A stretch at either end of the set with less than this share of all activity is not part of it.
        static let leastShare = 0.25
        /// How much rhythm such a stretch may cost and still be kept.
        static let rhythmTolerance = 0.2
        /// The same for how alike the reps are. Tired reps come at uneven intervals but still look like the others.
        static let likenessTolerance = 0.15
        /// Weight of a window whose middle lies at the very start or end of the reps.
        static let leastCore = 0.2
        /// Seconds kept around a stretch, because a window counts as lifting only once half of it is.
        static let stretchMargin = 0.75
        /// A gap this long means the sensor stopped, for example while the workout was paused.
        static let brokenStream = 1.0

        /// Autocorrelation of steady reps for a set that the model hesitates about, when it wavers between exercises
        /// as well. Otherwise `shortRhythm` will do.
        static let steadyRhythm = 0.78
        /// Average activity, that of the best window in each rep and the share of the favourite exercise below which
        /// the model has no idea what it sees.
        static let vagueActivity = 0.62
        static let vagueBestActivity = 0.85
        static let vagueShare = 0.7

        /// Autocorrelation a set needs to count as reps instead of random movement. Three to five similar
        /// movements happen by chance, so short sets need a clearer rhythm. A set that is over within seconds must
        /// repeat almost exactly, unless the model can name the exercise. The surer the model is that this is
        /// lifting, the less the rhythm has to prove: a heavy set of four is rarely even.
        static func minimumPeriodicity(reps: Int, seconds: Double, activity: Double, null: Double?) -> Double {
            guard reps >= 3 else { return 0 }
            let isBrief = seconds < briefSet
            let unnamed = isBrief ? briefRhythm : reps >= 6 ? leastRhythm : shortRhythm
            guard let null, null < leaningToRest else { return unnamed }
            // The less the model hesitates between an exercise and none, the less the rhythm has to prove.
            let named = min(unnamed, reps >= 6 ? leastRhythm : namedRhythm)
            let doubt = max(0, (null - sureOfExercise) / (leaningToRest - sureOfExercise))
            let strict = named + (unnamed - named) * doubt
            let certainty = (activity - lifting.lowerBound) / (lifting.upperBound - lifting.lowerBound)
            return strict + (leastRhythm - strict) * min(1, max(0, certainty))
        }

        /// Every rep of a real set shows the model at least one moment of lifting, even when it sees nothing during
        /// the pauses, as in curls that alternate between the arms. Warm-up circles, skipping and running win it
        /// over for a few seconds at a time. Compared with the average over the reps of each one's best window.
        static let activityInEveryRep = 0.9
        /// Highest average probability of "no exercise" in those windows.
        static let nullInEveryRep = 0.5
        /// Average activity of all windows from the first rep to the last, breaks included. Less will do when the
        /// reps are as regular as clockwork.
        static let leastActivityOverall = 0.66
        static let leastActivityWithBreaks = 0.3

        /// Some lifts the model only knows by one moment of the rep, such as the pull of a cable row, and takes the
        /// rest of it for nothing. They count when the reps are as regular as clockwork, every one of them wakes the
        /// model, and it never thinks of any other exercise.
        static let echoesToOpen = 3
        static let echoesToCount = 4
        static let echoRhythm = 0.8
        static let echoLikeness = 0.88
        /// Share of the favourite exercise in all that the model named during the reps. A stretch reminds it of
        /// several.
        static let singleMinded = 0.9
        /// Average activity and probability of "no exercise" in the best window of each rep. On a rowing machine they
        /// are 0.37 and 0.58.
        static let echoActivity = 0.35
        static let echoNull = 0.4
        /// Share of the reps that have to wake the model, and its activity from which it is awake.
        static let echoShare = 0.75
        static let awake = 0.2

        /// Seconds. A few strides of a run can pass for three quick reps.
        static let shortestSet = 3.0

        /// Autocorrelation that a hand which stays put needs, when the motion has to make up for a model that
        /// hesitates.
        /// - Parameter isOpen: Whether the set is still going on. A finished short set needs a clearer rhythm.
        static func fixedHandPeriodicity(reps: Int, activity: Double, isOpen: Bool) -> Double {
            if activity < faintProbability || reps < (isOpen ? 2 : 3) { return .infinity }
            if activity < (isOpen ? hesitantProbability : activeProbability) { return faintRhythm }
            return isOpen ? fixedHandRhythm : shortRhythm
        }

        /// Average activity between which the model goes from sure to certain that somebody lifts.
        static let lifting = 0.8 ... 0.95
        static let leastRhythm = 0.35
        static let namedRhythm = 0.6
        static let briefSet = 8.0
        static let briefRhythm = 0.85
        static let shortRhythm = 0.75
        /// Highest average probability of "no exercise" at which the model counts as sure.
        static let sureOfExercise = 0.2
        /// Average probability of "no exercise" from which no rhythm can talk the model out of it.
        static let sureOfRest = 0.8
        /// The same from which the model's activity no longer makes up for an uneven rhythm.
        static let leaningToRest = 0.45
    }

    private struct Window {
        /// Timestamp of its middle sample.
        let center: Double
        let output: InferenceOutput
    }

    /// Neighbouring windows that look like lifting, by index.
    private struct LiftingRun {
        let first: Int
        let last: Int
        /// Sum of their activity.
        let activity: Double
    }

    private struct OpenSet {
        private(set) var windows: [Window] = []
        /// What the windows say about the exercise, kept up to date for the live display.
        private(set) var pool = ExerciseRanking.Pool()
        let openedAt: Double
        var lastActiveAt: Double
        var liveReps = 0
        var fixedHand: RepCounter.FixedHandPosture?
        /// The newest count that would have been reported had the set ended there, and how many of them there were.
        private(set) var proof: (analysis: RepCounter.Analysis, times: Int)?

        init(windows: [Window], openedAt: Double) {
            self.openedAt = openedAt
            lastActiveAt = openedAt
            windows.forEach { append($0) }
        }

        mutating func prove(by analysis: RepCounter.Analysis) {
            proof = (analysis, (proof?.times ?? 0) + 1)
        }

        mutating func append(_ window: Window) {
            windows.append(window)
            pool.add(window.output)
        }
    }

    public private(set) var state: MotionDetectorState = .idle
    /// Activity of the newest window, 0...1. Zero while the wrist is still.
    public private(set) var lastActiveProbability: Double = 0
    /// Exercises the routine expects, next one first.
    public private(set) var priorExerciseIds: [String] = []
    public let prototypes: PersonalPrototypeStore
    /// The user's own speed and tempo at failure. Read only: `recordSet` needs the weight, which the app knows.
    public let lvpStore: PersonalLVPStore

    /// How much the reps of the open set have slowed down so far, 0...100. When the hand holds the floor or a bar, how
    /// much slower the forearm turns. Nil without an open set and before the third whole rep.
    public private(set) var liveVelocityLossPercent: Double?
    /// Reps left in the open set, 0...6. Nil as long as the estimate is not worth showing.
    public private(set) var liveEstimatedRIR: Double?
    /// The open set has slowed down by `velocityCutoffPercent`, and the user wants to be told. Stays true until the set
    /// ends, so the app has to remember that it has already tapped the wrist.
    public private(set) var hasReachedVelocityCutoff = false

    private let backend: any ExerciseInferenceBackend
    private let date: @Sendable (Double) -> Date
    private var config: AutoDetectionConfig
    private var counter: RepCounter

    private var history: [IMUSample] = []
    private var samplesSinceEvaluation = 0
    private var openSet: OpenSet?
    /// Reps counted and reps measured when the live effort was last worked out.
    private var liveEffortReps = (counted: 0, measured: 0)
    /// How far the activity has stayed above the threshold while idle, summed over the windows.
    private var openingEvidence = 0.0
    /// End of the last swing on a bar. The last few swings alone could pass for pull-ups.
    private var swungUntil = -Double.infinity
    /// Windows of the pre-roll. They become the start of the next set.
    private var recentWindows: [Window] = []
    /// How the head moved lately. Empty without headphones.
    private var headphones = HeadphoneMotionHistory()
    /// Exercises of the sets logged in this workout, oldest first.
    private var recentSets: [(id: UUID, exerciseId: String)] = []

    /// - Parameter date: Converts a sample timestamp to wall-clock time. The default fits Core Motion, which
    ///   counts seconds since boot.
    public init(
        backend: any ExerciseInferenceBackend = SpectralHeuristicBackend(),
        prototypes: PersonalPrototypeStore = PersonalPrototypeStore(),
        config: AutoDetectionConfig = AutoDetectionConfig(),
        isWheelchairMode: Bool = false,
        lvpStore: PersonalLVPStore = PersonalLVPStore(),
        date: @escaping @Sendable (Double) -> Date = {
            Date(timeIntervalSinceNow: $0 - ProcessInfo.processInfo.systemUptime)
        }
    ) {
        self.backend = backend
        self.prototypes = prototypes
        self.lvpStore = lvpStore
        self.config = config
        self.date = date
        counter = RepCounter(minimumReps: config.minimumRepThreshold, isWheelchairMode: isWheelchairMode)
    }

    // MARK: - Settings

    public func update(config: AutoDetectionConfig, isWheelchairMode: Bool) {
        self.config = config
        counter = RepCounter(minimumReps: config.minimumRepThreshold, isWheelchairMode: isWheelchairMode)
    }

    /// Call when the routine or the position in it changes.
    /// - Parameter ids: Upcoming exercises, next one first.
    public func setPriorExerciseIds(_ ids: [String]) {
        priorExerciseIds = ids
    }

    /// Tells superset detection about a set the user logged by hand.
    public func recordManualSet(exerciseId: String) {
        recentSets.append((UUID(), exerciseId))
    }

    /// Call about twice a second while headphones report motion, with what `HeadphoneMotionTracker` on this device or
    /// `WatchSyncCoordinator.onHeadphoneSummary` says. Corrects the exercise and the effort of a set when it ends. Which
    /// sets are found and how many reps they have does not change.
    /// - Parameter summary: Nil forgets the head, for when the headphones are gone.
    public func updateHeadphoneSummary(_ summary: HeadphoneMotionSummary?) {
        headphones.append(summary)
    }

    // MARK: - Streaming

    /// - Parameter samples: 50 Hz, in the canonical wrist frame, oldest first.
    /// - Returns: Every state change these samples caused, in order.
    public func process(_ samples: [IMUSample]) -> [MotionDetectorState] {
        var changes: [MotionDetectorState] = []
        for sample in samples where sample.isFinite {
            if let last = history.last {
                guard sample.timestamp > last.timestamp else { continue }
                if sample.timestamp - last.timestamp > Tuning.brokenStream {
                    changes += transition(to: closeSet().map(MotionDetectorState.setCompleted) ?? .idle)
                    clearHistory()
                }
            }
            history.append(sample)
            samplesSinceEvaluation += 1
            if samplesSinceEvaluation >= InferenceWindow.hop, history.count >= InferenceWindow.sampleCount {
                samplesSinceEvaluation = 0
                changes += transition(to: evaluate())
            }
        }
        return changes
    }

    /// Ends an open set at once, for when the user finishes or pauses the workout right after the last rep.
    /// - Returns: The set, or nil when none was open or it was too short.
    public func finishCurrentSet() -> DetectedSetEvent? {
        let event = closeSet()
        clearHistory()
        state = event.map(MotionDetectorState.setCompleted) ?? .idle
        return event
    }

    /// Drops an open set without reporting it, for when the user turns detection off.
    public func reset() {
        openSet = nil
        clearLiveEffort()
        clearHistory()
        state = .idle
    }

    private func clearHistory() {
        history = []
        openingEvidence = 0
        swungUntil = -.infinity
        recentWindows = []
        samplesSinceEvaluation = 0
        lastActiveProbability = 0
    }

    private func transition(to next: MotionDetectorState) -> [MotionDetectorState] {
        guard next != state else { return [] }
        state = next
        return [next]
    }

    private func evaluate() -> MotionDetectorState {
        let samples = Array(history.suffix(InferenceWindow.sampleCount))
        let now = samples[samples.count - 1].timestamp
        let window = Window(center: samples[samples.count / 2].timestamp, output: infer(samples))
        let activity = window.output.activeProbability
        lastActiveProbability = activity

        guard var set = openSet else {
            trimHistory(to: Tuning.preRoll)
            recentWindows = recentWindows.filter { $0.center >= history[0].timestamp } + [window]
            let isActive = activity >= Tuning.activeProbability
            let analysis = isWorthCounting(recentWindows) ? countReps(of: recentWindows) : .empty
            let repActivity = Self.activity(of: recentWindows, during: analysis)
            // A short set can be over before enough windows have added up. One or two movements prove nothing yet.
            let isComplete = analysis.reps.count >= Tuning.leastRepsToProve
                && analysis.consistency >= Tuning.similarMovement
                && analysis.reps.first?.startedAt ?? 0 > swungUntil
                && (isReportable(analysis, windows: recentWindows)
                    || isEcho(analysis, windows: recentWindows, leastReps: Tuning.echoesToOpen))
            let isSwinging = RepCounter.isSwinging(analysis, activity: repActivity)
            let isRocking = !isActive && !isSwinging && activity >= Tuning.faintProbability
                && isFixedHandSet(analysis, activity: repActivity)
            // The model takes a swinging body for pull-ups, so it does not get to open a set for one.
            let gain = isRocking ? 1 - Tuning.activeProbability
                : isSwinging ? min(0, activity - Tuning.activeProbability) : activity - Tuning.activeProbability
            openingEvidence = max(0, openingEvidence + (gain > 0 ? gain : gain * Tuning.fading))
            guard isComplete || ((isActive || isRocking) && openingEvidence >= Tuning.evidenceToOpen)
            else { return .idle }
            openSet = OpenSet(windows: recentWindows, openedAt: now)
            openingEvidence = 0
            recentWindows = []
            return liveState()
        }

        set.append(window)
        let analysis = countReps(of: set.windows)
        let isActive = activity >= Tuning.stillActiveProbability || isStillRepeating(set.windows, analysis, at: now)
        if isActive, Self.isMoving(samples.suffix(InferenceWindow.hop)) { set.lastActiveAt = now }
        // A rep can disappear while the next one is half done. Counting backwards would look broken.
        set.liveReps = max(set.liveReps, analysis.reps.count)
        set.fixedHand = analysis.fixedHand
        if isReportable(analysis, windows: set.windows) { set.prove(by: analysis) }
        openSet = set

        guard shouldClose(set, at: now, analysis: analysis) else {
            updateLiveEffort(analysis, at: now)
            return liveState()
        }
        // The model may have lost interest while the arm goes on as before.
        if isSet(analysis, windows: set.windows) {
            let whole = counter.completed(analysis, in: history, evidence: Self.evidence(set.windows), isOver: false)
            if whole.reps.count > analysis.reps.count, let last = whole.reps.last {
                set.lastActiveAt = max(set.lastActiveAt, last.endedAt)
                set.liveReps = max(set.liveReps, whole.reps.count)
                if !shouldClose(set, at: now, analysis: whole) {
                    openSet = set
                    return liveState()
                }
            }
        }
        guard let event = closeSet() else {
            if RepCounter.isSwinging(analysis, activity: Self.activity(of: set.windows, during: analysis)) {
                swungUntil = analysis.reps.last?.endedAt ?? now
            }
            // The next set may already have started.
            trimHistory(to: Tuning.preRoll)
            recentWindows = set.windows.filter { $0.center >= history[0].timestamp }
            return .idle
        }
        trimHistory(to: InferenceWindow.seconds)
        return .setCompleted(event)
    }

    /// Counting takes far longer than the model does, so it waits until somebody may be lifting.
    private func isWorthCounting(_ windows: [Window]) -> Bool {
        let activity = windows.map(\.output.activeProbability)
        // The last rep is only certain some time after it ended.
        return activity.suffix(Tuning.recentWindows).max() ?? 0 >= Tuning.faintProbability
            && activity.reduce(0, +) >= Tuning.activityToCount
    }

    private func trimHistory(to seconds: Double) {
        history.removeFirst(max(0, history.count - Int((seconds * IMUSample.sampleRate).rounded())))
    }

    private func infer(_ window: [IMUSample]) -> InferenceOutput {
        // Most of a workout is rest. Skipping the model while the wrist is still saves battery.
        guard Self.isMoving(window[...]) else {
            return InferenceOutput(activeProbability: 0, classProbabilities: [:], embedding: [])
        }
        if let output = try? backend.infer(window) { return output }
        // Sets can still be found and counted without the model. The heuristic embedding is left out because it
        // cannot be compared with the model's.
        let activity = (try? SpectralHeuristicBackend().infer(window))?.activeProbability ?? 0
        return InferenceOutput(activeProbability: activity, classProbabilities: [:], embedding: [])
    }

    private static func isMoving(_ samples: ArraySlice<IMUSample>) -> Bool {
        let count = Float(max(samples.count, 1))
        let acceleration = samples.reduce(0) { $0 + ($1.acceleration * $1.acceleration).sum() } / count
        let rotation = samples.reduce(0) { $0 + ($1.rotationRate * $1.rotationRate).sum() } / count
        // 0.015 g and 0.06 rad/s. A slow strict pull-up turns the forearm at about 0.1 rad/s.
        if acceleration > 0.000_225 || rotation > 0.0036 { return true }
        // Slower still, the forearm tilts without any reading standing out from the noise.
        let low = samples.reduce(SIMD3<Float>(repeating: .infinity)) { pointwiseMin($0, $1.gravity) }
        let high = samples.reduce(SIMD3<Float>(repeating: -.infinity)) { pointwiseMax($0, $1.gravity) }
        let span = high - low
        // Gravity has length 1 g, so its change in g is the tilt in radians. 3.5 degrees.
        return (span * span).sum() > 0.061 * 0.061
    }

    // MARK: - Reps

    /// Counts the reps in an open set.
    ///
    /// Getting down to the floor, standing up again and reaching for a bar move the wrist several times harder
    /// than the push-ups or pull-ups in between. Counted together, those movements would set the axis, the level
    /// and the rhythm, and the reps would be lost. So only the stretch the model recognised as lifting is counted.
    /// The whole recording is the fallback, for a set the model was unsure about.
    private func countReps(of windows: [Window], isOver: Bool = false) -> RepCounter.Analysis {
        let runs = Self.liftingRuns(in: windows)
        guard !runs.isEmpty else { return counter.analyze(history, evidence: Self.evidence(windows)) }
        // While the set goes on, activity a moment ago may be the next reps after a pause.
        let mayGoOn = !isOver && windows.count - (runs.last?.last ?? 0) <= Tuning.windowsToSplit
        let core = Self.withoutWeakEnds(runs, keepingLast: mayGoOn)
        let main = countReps(in: core, of: windows)
        if core.count < runs.count {
            // A short stretch after a pause may hold the last reps. Those stay on the beat, and standing up does not.
            // A single extra peak could be either, and is left out.
            let whole = countReps(in: runs, of: windows)
            if isSet(whole, windows: windows), whole.reps.count >= main.reps.count + 2,
               !isSet(main, windows: windows) || whole.periodicity >= main.periodicity - Tuning.rhythmTolerance
                   || whole.consistency >= main.consistency - Tuning.likenessTolerance {
                return whole
            }
        }
        if isSet(main, windows: windows) { return main }
        let all = counter.analyze(history, evidence: Self.evidence(windows))
        if isSet(all, windows: windows) { return all }
        // Only the whole recording shows how the arm hung from the bar before the first rep.
        return isFixedHandSet(all, activity: Self.activity(of: windows, during: all))
            && !isFixedHandSet(main, activity: Self.activity(of: windows, during: main)) ? all : main
    }

    private func countReps(in runs: [LiftingRun], of windows: [Window]) -> RepCounter.Analysis {
        guard let first = runs.first?.first, let last = runs.last?.last else { return .empty }
        let start = windows[first].center - Tuning.stretchMargin
        // The newest window still describes what is going on now.
        let end = last == windows.count - 1 ? .infinity : windows[last].center + Tuning.stretchMargin
        return counter.analyze(
            history.filter { start ... end ~= $0.timestamp }, evidence: Self.evidence(windows[first ... last])
        )
    }

    /// Nil without a model, because other activity estimates do not mark where a set starts and ends.
    private static func evidence(_ windows: some Collection<Window>) -> LiftingEvidence? {
        guard hasModel(windows) else { return nil }
        return LiftingEvidence(windows.map { ($0.center, $0.output.activeProbability) }, isNamed: isNamed(windows))
    }

    /// Stretches of windows that look like lifting, separated by several that do not.
    private static func liftingRuns(in windows: [Window]) -> [LiftingRun] {
        var runs: [LiftingRun] = []
        for (i, window) in windows.enumerated() where window.output.activeProbability >= Tuning.stillActiveProbability {
            let activity = window.output.activeProbability
            if let run = runs.last, i - run.last <= Tuning.windowsToSplit {
                runs[runs.count - 1] = LiftingRun(first: run.first, last: i, activity: run.activity + activity)
            } else {
                runs.append(LiftingRun(first: i, last: i, activity: activity))
            }
        }
        return runs
    }

    /// Drops runs at both ends that hold little of the activity, as when getting into position.
    private static func withoutWeakEnds(_ runs: [LiftingRun], keepingLast: Bool) -> [LiftingRun] {
        let least = runs.reduce(0) { $0 + $1.activity } * Tuning.leastShare
        var runs = runs[...]
        while runs.count > 1, let first = runs.first, first.activity < least { runs.removeFirst() }
        while !keepingLast, runs.count > 1, let last = runs.last, last.activity < least { runs.removeLast() }
        return Array(runs)
    }

    /// Whether the motion alone shows push-ups, pull-ups or dips.
    /// - Parameter activity: What the model makes of it. The less, the clearer the rhythm has to be.
    private func isFixedHandSet(
        _ analysis: RepCounter.Analysis, activity: Double, isOpen: Bool = true
    ) -> Bool {
        guard let posture = analysis.fixedHand else { return false }
        // Nobody swings this slowly and this far, so the reps need not keep time.
        if posture.isHanging, posture.tiltSpan >= RepCounter.Tuning.widestSwing,
           analysis.secondsPerRep ?? 0 >= RepCounter.Tuning.slowerThanSwings,
           analysis.reps.count >= Tuning.slowPullsToCount, activity >= Tuning.leastActivity,
           analysis.periodicity >= Tuning.fixedHandRhythm, analysis.consistency >= Tuning.similarPulls { return true }
        // The smallest pull-ups hardly rise above the unsteadiness of the arm, so they look less alike.
        let likeness = isOpen ? -1 : analysis.isPull ? Tuning.similarPulls : Tuning.sameMovement
        return analysis.consistency >= likeness && analysis.periodicity >= Tuning.fixedHandPeriodicity(
            reps: analysis.reps.count, activity: activity, isOpen: isOpen
        )
    }

    /// The model wavers from one window to the next when it hesitates, so its recent average counts.
    private func isStillRepeating(_ windows: [Window], _ analysis: RepCounter.Analysis, at now: Double) -> Bool {
        guard let last = analysis.reps.last, now - last.endedAt < (analysis.secondsPerRep ?? 0) / 2
        else { return false }
        let recent = MotionSignal.mean(windows.suffix(Tuning.recentWindows).map(\.output.activeProbability))
        // Reps this much alike go on even when the model loses sight of them during the pauses in between.
        if analysis.reps.count >= counter.minimumReps, analysis.periodicity >= Tuning.clearRhythm,
           analysis.consistency >= Tuning.sameMovement, recent >= Tuning.doubtfulActivity { return true }
        if isEcho(analysis, windows: windows, leastReps: Tuning.echoesToOpen) { return true }
        return isFixedHandSet(analysis, activity: recent)
    }

    private func shouldClose(_ set: OpenSet, at now: Double, analysis: RepCounter.Analysis) -> Bool {
        let cadence = analysis.secondsPerRep ?? 0
        let idleGap = analysis.reps.count < 2 ? Tuning.firstGap : Tuning.idleGap
        let gap = min(Tuning.longestGap, max(idleGap, cadence * 0.9))
        if now - set.lastActiveAt >= gap || now - set.openedAt >= Tuning.longestSet { return true }
        // While the model still sees lifting, a pause between reps is more likely than the end of the set.
        let recent = set.windows.suffix(4)
        let activity = MotionSignal.mean(recent.map(\.output.activeProbability))
        let isLifting = Self.isNamed(recent) || (Self.hasModel(recent) && activity >= Tuning.surelyLifting)
        let isRhythmOver = isSet(analysis, windows: set.windows) && !isLifting
        let limit = isRhythmOver ? max(Tuning.rhythmGap, cadence * 2.5)
            : isLifting ? Tuning.longPatience : Tuning.patience
        return now - max(set.openedAt, analysis.reps.last?.endedAt ?? 0) >= limit
    }

    /// Enough reps, and regular enough not to be chance.
    private func isSet(_ analysis: RepCounter.Analysis, windows: [Window]) -> Bool {
        guard analysis.reps.count >= counter.minimumReps,
              let first = analysis.reps.first, let last = analysis.reps.last
        else { return false }
        let inside = Self.windows(windows, during: analysis)
        let activity = MotionSignal.mean(inside.map(\.output.activeProbability))
        return !RepCounter.isSwinging(analysis, activity: activity)
            && analysis.periodicity >= Tuning.minimumPeriodicity(
                reps: analysis.reps.count, seconds: last.endedAt - first.startedAt, activity: activity,
                null: Self.nullProbability(inside)
            )
    }

    /// Whether the reps so far would be reported if the set ended now.
    private func isReportable(_ analysis: RepCounter.Analysis, windows: [Window]) -> Bool {
        isSet(analysis, windows: windows) && isConvincing(
            analysis, windows: Self.windows(windows, during: analysis),
            activity: Self.activity(of: windows, during: analysis)
        )
    }

    /// The windows from the first rep to the last. Those before and after describe unracking and racking.
    private static func windows(_ windows: [Window], during analysis: RepCounter.Analysis) -> [Window] {
        guard let first = analysis.reps.first, let last = analysis.reps.last else { return [] }
        let inside = windows.filter { first.startedAt ... last.endedAt ~= $0.center }
        return inside.isEmpty ? windows : inside
    }

    private static func activity(of windows: [Window], during analysis: RepCounter.Analysis) -> Double {
        MotionSignal.mean(Self.windows(windows, during: analysis).map(\.output.activeProbability))
    }

    /// Average probability of "no exercise", or nil without a model.
    private static func nullProbability(_ windows: some Collection<Window>) -> Double? {
        let null = windows.compactMap { $0.output.classProbabilities[InferenceOutput.nullLabel] }
        return null.isEmpty ? nil : MotionSignal.mean(null)
    }

    /// The model is sure that these windows show one of its exercises.
    private static func isNamed(_ windows: some Collection<Window>) -> Bool {
        nullProbability(windows).map { $0 < Tuning.sureOfExercise } ?? false
    }

    private static func hasModel(_ windows: some Collection<Window>) -> Bool {
        windows.contains { !$0.output.classProbabilities.isEmpty }
    }

    // MARK: - Results

    private func liveState() -> MotionDetectorState {
        guard let set = openSet else { return .idle }
        let ranking = rank(set.pool, fixedHand: set.fixedHand)
        return .detecting(
            exerciseId: ranking.candidates.first?.exerciseId,
            liveReps: set.liveReps,
            // Rounded so that noise in the last digits does not redraw the screen.
            confidence: (ranking.confidence * 100).rounded() / 100
        )
    }

    /// Ends the open set.
    /// - Returns: Nil when the motion was not a set.
    private func closeSet() -> DetectedSetEvent? {
        guard let set = openSet else { return nil }
        openSet = nil
        clearLiveEffort()
        guard let counted = finalCount(of: set) else { return nil }
        // Now that it certainly was a set, reps that the model did not recognise at either end can join it.
        let analysis = counter.completed(counted, in: history, evidence: Self.evidence(set.windows), isOver: true)
        // Without the movements that were none there may be too few reps left.
        guard analysis.reps.count >= counter.minimumReps,
              let first = analysis.reps.first, let last = analysis.reps.last else { return nil }

        let pool = Self.pool(Self.windows(set.windows, during: analysis), reps: first.startedAt ... last.endedAt)
        let ranking = rank(pool, fixedHand: analysis.fixedHand)
        let wristOnly = event(analysis, ranking, pool, as: ranking.candidates.first?.exerciseId)
        let event = withHeadphones(wristOnly, analysis, ranking, pool)
        if event.isIdentified { recentSets.append((event.id, event.exerciseId)) }
        return event
    }

    /// Everything the wrist says about a finished set.
    private func event(
        _ analysis: RepCounter.Analysis, _ ranking: ExerciseRanking, _ pool: ExerciseRanking.Pool,
        as exerciseId: String?
    ) -> DetectedSetEvent {
        let velocity = VelocityEstimator().estimate(
            history, reps: analysis.reps, direction: .init(exerciseId: exerciseId)
        )
        let effort = SetEffortAnalyzer().analyze(
            history, reps: analysis.reps, fixedHand: analysis.fixedHand, exerciseId: exerciseId
        )
        let rir = effort.flatMap { estimateRIR($0, exerciseId: exerciseId) }
        let isRIRUsable = rir.map { $0.confidence >= SetSnapshot.usableRIRConfidence } ?? false
        return DetectedSetEvent(
            exerciseId: exerciseId ?? DetectedSetEvent.unknownExerciseId,
            candidateExerciseIds: ranking.candidates.prefix(3).map(\.exerciseId),
            confidence: ranking.confidence,
            reps: analysis.reps.count,
            startedAt: date(analysis.reps.first?.startedAt ?? 0),
            endedAt: date(analysis.reps.last?.endedAt ?? 0),
            meanConcentricVelocity: velocity?.meanConcentricVelocity,
            velocityLossPercent: velocity?.velocityLossPercent,
            suggestedRPE: isRIRUsable ? rir?.suggestedRPE : velocity?.suggestedRPE,
            embedding: pool.embedding ?? [Float](repeating: 0, count: Embedding.dimension),
            estimatedRIR: rir?.estimatedRIR,
            rirConfidence: rir?.confidence,
            reachedFailure: rir?.reachedFailure ?? false,
            failedRepDetected: effort?.failedRepDetected ?? false,
            grinderScore: effort?.grinderScore,
            repTelemetry: effort?.repTelemetry ?? [],
            effort: effort
        )
    }

    /// Compares a finished set with what the head did in the meantime. Without headphones it stays as it is.
    private func withHeadphones(
        _ event: DetectedSetEvent, _ analysis: RepCounter.Analysis, _ ranking: ExerciseRanking,
        _ pool: ExerciseRanking.Pool
    ) -> DetectedSetEvent {
        guard config.airPodsMotionFusionEnabled, let newest = history.last, let first = analysis.reps.first,
              let last = analysis.reps.last,
              let head = headphones.summary(from: event.startedAt, to: event.endedAt, now: date(newest.timestamp))
        else { return event }
        let wrist: HeadphoneWristFusion.WristPosture
        if let posture = analysis.fixedHand {
            wrist = .init(meanGravity: posture.meanGravity, speed: posture.linearSpeed)
        } else {
            let motion = WristMotion(history)
            let range = motion.indices(from: first.startedAt, through: last.endedAt)
            wrist = .init(meanGravity: motion.meanGravity(over: range), speed: motion.linearSpeed(over: range))
        }
        var identified = HeadphoneWristFusion.identified(
            event, wrist: wrist, summary: head, known: ranking.candidates.map(\.exerciseId)
        )
        if identified.exerciseId != event.exerciseId {
            // Speed and effort were measured as those of another exercise.
            var again = self.event(analysis, ranking, pool, as: identified.exerciseId)
            again.exerciseId = identified.exerciseId
            again.candidateExerciseIds = identified.candidateExerciseIds
            again.confidence = identified.confidence
            identified = again
        }
        return HeadphoneWristFusion.measured(
            identified, summary: head, profile: lvpStore.profile(for: identified.exerciseId)
        )
    }

    // MARK: - Effort

    private func estimateRIR(_ effort: SetEffortAnalysis, exerciseId: String?) -> RIREstimate? {
        RIREstimator().estimate(effort, exerciseId: exerciseId, profile: exerciseId.flatMap(lvpStore.profile))
    }

    /// Reads the open set only. Whether it goes on and how many reps it has is settled before this.
    private func updateLiveEffort(_ analysis: RepCounter.Analysis, at now: Double) {
        let counted = analysis.reps.count
        guard counted >= 3, let last = analysis.reps.last else { return }
        // Measuring takes about as long as counting, so once per rep. The newest rep is counted at its fastest moment
        // and can be measured only when it is over.
        let isNewestOpen = liveEffortReps.measured < counted && now - last.endedAt < analysis.secondsPerRep ?? 2
        guard counted != liveEffortReps.counted || isNewestOpen else { return }
        let exerciseId = openSet.flatMap { rank($0.pool, fixedHand: $0.fixedHand).candidates.first?.exerciseId }
        let effort = SetEffortAnalyzer().analyze(
            history, reps: analysis.reps, fixedHand: analysis.fixedHand, exerciseId: exerciseId
        )
        liveEffortReps = (counted, effort?.repTelemetry.count ?? 0)
        guard let effort, effort.repTelemetry.count >= 3 else { return }
        liveVelocityLossPercent = effort.speedLossPercent
        liveEstimatedRIR = estimateRIR(effort, exerciseId: exerciseId).flatMap {
            $0.confidence >= SetSnapshot.usableRIRConfidence ? $0.estimatedRIR : nil
        }
        if config.velocityCutoffHapticEnabled, !effort.isLikelyIntentionalSlowTempo,
           liveVelocityLossPercent ?? 0 >= Double(config.velocityCutoffPercent) { hasReachedVelocityCutoff = true }
    }

    private func clearLiveEffort() {
        liveVelocityLossPercent = nil
        liveEstimatedRIR = nil
        hasReachedVelocityCutoff = false
        liveEffortReps = (0, 0)
    }

    /// The reps of a set that has ended, or nil when it was none.
    private func finalCount(of set: OpenSet) -> RepCounter.Analysis? {
        // Counted once more, because movement that could have been the next rep now belongs to the rest.
        let counted = countReps(of: set.windows, isOver: true)
        if isReportable(counted, windows: set.windows) { return counted }
        // Racking the weight can spoil the count of a short set, which was one all the same. It costs a rep or its
        // likeness to the others. When more is gone the motion turned out to be something else, such as running, and
        // a count that holds together but no longer convinces speaks against a set as well.
        guard let proof = set.proof, proof.times >= Tuning.timesToProve,
              !RepCounter.isSwinging(counted, activity: Self.activity(of: set.windows, during: counted))
        else { return nil }
        let lost = proof.analysis.reps.count - counted.reps.count
        guard lost == 1 || (lost < 1 && !isSet(counted, windows: set.windows)) else { return nil }
        // Letting go of the bar or getting up from the floor passes for one more rep until it is over.
        if proof.analysis.fixedHand != nil, proof.analysis.reps.count <= Tuning.leastRepsToProve { return nil }
        return proof.analysis
    }

    /// Whether the model agrees that a finished stretch of regular reps was a set.
    /// - Parameters:
    ///   - windows: Those between the first rep and the last.
    ///   - activity: Their average activity.
    private func isConvincing(_ analysis: RepCounter.Analysis, windows: [Window], activity: Double) -> Bool {
        // A clear rhythm makes up for a hesitant classifier, which happens when the wrist hardly moves, as in dips.
        let least = analysis.periodicity >= Tuning.clearRhythm ? Tuning.leastActivity : Tuning.activeProbability
        guard let null = Self.nullProbability(windows) else { return activity >= least }
        guard let first = analysis.reps.first, let last = analysis.reps.last,
              last.endedAt - first.startedAt >= Tuning.shortestSet
        else { return false }
        if null < Tuning.sureOfExercise, activity >= least,
           analysis.consistency >= Tuning.similarMovement { return true }
        let share = Self.shareOfFavourite(windows)
        let isSteady = analysis.consistency >= Tuning.sameMovement
            && analysis.periodicity >= (share >= Tuning.singleMinded ? Tuning.shortRhythm : Tuning.steadyRhythm)
        let best = Self.bestWindows(of: analysis.reps, in: windows)
        let bestActivity = MotionSignal.mean(best.map(\.output.activeProbability))
        // A stretch leaves the model in doubt about everything: whether, at which moment and which exercise.
        let isVague = activity < Tuning.vagueActivity && bestActivity < Tuning.vagueBestActivity
            && share < Tuning.vagueShare
        // Steady reps settle it when the model leans towards lifting but hesitates. The more it does, the steadier.
        let isClockwork = isSteady && analysis.periodicity >= Tuning.briefRhythm
        if null < Tuning.leaningToRest, isSteady, !isVague,
           activity >= (isClockwork ? Tuning.leastActivity : Tuning.activeProbability) { return true }
        // Someone who eats lifts their hand now and then, with breaks of any length. Between the reps of a lifter
        // who waits for the other arm the breaks are all alike.
        if activity >= (isSteady ? Tuning.leastActivityWithBreaks : Tuning.leastActivityOverall),
           bestActivity >= Tuning.activityInEveryRep,
           Self.nullProbability(best) ?? 0 < Tuning.nullInEveryRep { return true }
        if null < Tuning.sureOfRest, isFixedHandSet(analysis, activity: activity, isOpen: false) { return true }
        return isEcho(analysis, windows: windows, leastReps: Tuning.echoesToCount)
    }

    /// Whether every rep reminds the model of one and the same exercise, even if only for a moment.
    private func isEcho(_ analysis: RepCounter.Analysis, windows: [Window], leastReps: Int) -> Bool {
        // A body that swings from a bar is as regular as clockwork too.
        guard analysis.fixedHand == nil, analysis.reps.count >= leastReps,
              analysis.periodicity >= Tuning.echoRhythm,
              analysis.consistency >= Tuning.echoLikeness else { return false }
        let inside = Self.windows(windows, during: analysis)
        let best = Self.bestWindows(of: analysis.reps, in: inside)
        let activity = best.map(\.output.activeProbability)
        return Self.nullProbability(best) ?? 1 < Tuning.echoNull
            && MotionSignal.mean(activity) >= Tuning.echoActivity
            && Double(activity.filter { $0 >= Tuning.awake }.count) >= Double(activity.count) * Tuning.echoShare
            && Self.shareOfFavourite(inside) >= Tuning.singleMinded
    }

    /// Share of the most likely exercise in everything the model named, 0...1.
    private static func shareOfFavourite(_ windows: [Window]) -> Double {
        var named: [String: Double] = [:]
        for window in windows {
            for (id, probability) in window.output.classProbabilities where id != InferenceOutput.nullLabel {
                named[id, default: 0] += probability
            }
        }
        let total = named.values.reduce(0, +)
        return total > 0 ? (named.values.max() ?? 0) / total : 0
    }

    /// The most active window of each rep.
    private static func bestWindows(of reps: [RepCounter.Rep], in windows: [Window]) -> [Window] {
        reps.compactMap { rep in
            windows.filter { rep.startedAt ... rep.endedAt ~= $0.center }
                .max { $0.output.activeProbability < $1.output.activeProbability }
                // A quick rep can fit between two windows.
                ?? windows.min { abs($0.center - rep.peakAt) < abs($1.center - rep.peakAt) }
        }
    }

    /// What the model made of a finished set.
    /// - Parameter reps: When the reps started and ended. Windows that reach beyond them count for less.
    private static func pool(_ windows: [Window], reps: ClosedRange<Double>) -> ExerciseRanking.Pool {
        var pool = ExerciseRanking.Pool()
        for window in windows {
            let inside = min(window.center - reps.lowerBound, reps.upperBound - window.center)
            pool.add(window.output, core: min(1, max(Tuning.leastCore, inside / (InferenceWindow.seconds / 2))))
        }
        return pool
    }

    private func rank(_ pool: ExerciseRanking.Pool, fixedHand: RepCounter.FixedHandPosture?) -> ExerciseRanking {
        let embedding = config.aiLearningEnabled ? pool.embedding : nil
        return ExerciseRanking(
            classProbabilities: pool.classProbabilities,
            matches: embedding.map { prototypes.matches(for: $0) } ?? [],
            priorExerciseIds: priorExerciseIds,
            recentExerciseIds: recentSets.map(\.exerciseId),
            fixedHand: fixedHand
        )
    }

    // MARK: - Learning

    /// Call when the user accepts a detected set or picks another exercise for it. The next set already uses
    /// what was learned.
    /// - Returns: The prototypes to save. Empty when AI Learning is off.
    @discardableResult
    public func recordUserCorrection(
        event: DetectedSetEvent, confirmedExerciseId: String
    ) -> [MovementPrototypeSnapshot] {
        if let index = recentSets.firstIndex(where: { $0.id == event.id }) {
            recentSets[index].exerciseId = confirmedExerciseId
        } else {
            recentSets.append((event.id, confirmedExerciseId))
        }
        guard config.aiLearningEnabled else { return [] }
        if event.exerciseId == confirmedExerciseId {
            return prototypes.confirm(exerciseId: confirmedExerciseId, embedding: event.embedding).map { [$0] } ?? []
        }
        return prototypes.correct(from: event.exerciseId, to: confirmedExerciseId, embedding: event.embedding)
    }

    /// "Teach Exercise": learns an exercise from one recorded set.
    /// - Returns: The prototype to save, or nil when the recording holds no lifting motion.
    @discardableResult
    public func teachExercise(id: String, samples: [IMUSample]) -> MovementPrototypeSnapshot? {
        let samples = samples.filter(\.isFinite)
        let count = InferenceWindow.sampleCount
        guard samples.count >= count else { return nil }
        var pool = ExerciseRanking.Pool()
        for start in stride(from: 0, through: samples.count - count, by: InferenceWindow.hop) {
            let output = infer(Array(samples[start ..< start + count]))
            if output.activeProbability >= Tuning.activeProbability { pool.add(output) }
        }
        guard let embedding = pool.embedding else { return nil }
        return prototypes.teach(exerciseId: id, embedding: embedding)
    }
}
