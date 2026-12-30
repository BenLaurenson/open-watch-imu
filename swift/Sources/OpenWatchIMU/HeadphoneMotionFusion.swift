import Foundation

// MARK: - Samples

/// One reading of the motion sensors in AirPods or other headphones, as `CMHeadphoneMotionManager` delivers it.
///
/// Seen from a head that is upright, +X points to the right, +Y to where the face looks and +Z up. Core Motion does not
/// document that. It is what published readings show, and `HeadPosture` is the only code that relies on it.
public struct HeadphoneMotionSample: Codable, Hashable, Sendable {
    /// Seconds on a monotonic clock.
    public let timestamp: Double
    /// In g, without gravity and with Core Motion's sign: it points opposite to the way the head really accelerates.
    public let userAcceleration: SIMD3<Float>
    /// In rad/s.
    public let rotationRate: SIMD3<Float>
    /// In g. Points down.
    public let gravity: SIMD3<Float>

    public init(
        timestamp: Double, userAcceleration: SIMD3<Float>, rotationRate: SIMD3<Float>, gravity: SIMD3<Float>
    ) {
        self.timestamp = timestamp
        self.userAcceleration = userAcceleration
        self.rotationRate = rotationRate
        self.gravity = gravity
    }

    /// True upward acceleration in g. The two signs cancel out, as `IMUSample.verticalAcceleration` explains.
    public var verticalAccelerationG: Double {
        SIMD3<Double>(userAcceleration).dot(SIMD3<Double>(gravity).normalized)
    }

    /// 0 when the head is upright, 90 face down, -90 face up. Turning the head or tipping it to the side changes nothing.
    public var headPitchDegrees: Double { HeadPosture.pitchDegrees(SIMD3<Double>(gravity)) }

    var isUsable: Bool {
        // A sum is finite only when all of its parts are.
        let gravity = SIMD3<Double>(gravity)
        return (timestamp + Double((userAcceleration + rotationRate).sum()) + gravity.sum()).isFinite
            && gravity.length > 0.5
    }
}

public enum HeadPosture: String, Codable, CaseIterable, Sendable, Hashable {
    /// Pull-ups, dips, squats and calf raises.
    case upright
    /// Face down, as in push-ups.
    case prone
    /// Face up, as on a bench and in crunches.
    case supine
    /// Bent forward, as in deadlifts and rows. A push-up with the eyes on the wall in front looks the same.
    case hinged
    /// On the side, upside down or not known.
    case unknown

    /// - Parameter gravity: In the frame of `HeadphoneMotionSample`.
    public init(gravity: SIMD3<Double>) {
        let gravity = gravity.normalized
        guard gravity.length > 0.5, abs(gravity.x) < 0.8 else {
            self = .unknown
            return
        }
        switch Self.pitchDegrees(gravity) {
        case -135 ..< -55: self = .supine
        // Looking up at the bar, or leaning against the pad of a hack squat.
        case -55 ..< 32: self = .upright
        case 32 ..< 60: self = .hinged
        case 60 ..< 135: self = .prone
        default: self = .unknown
        }
    }

    static func pitchDegrees(_ gravity: SIMD3<Double>) -> Double { atan2(gravity.y, -gravity.z) * 180 / .pi }
}

// MARK: - Summary

/// How the head moves right now. Small enough to go from the iPhone to the Watch twice a second.
public struct HeadphoneMotionSummary: Codable, Hashable, Sendable {
    /// Seconds after which a summary no longer says anything about the present.
    public static let freshness = 15.0

    public var timestamp: Date
    public var isConnected: Bool
    public var isMovingVertically: Bool
    /// How far the head went up and down within the last 2.5 seconds, from end to end.
    public var verticalDisplacementMeters: Double
    /// Mean speed of the head on its way up, over the reps of the current set. After the set it stays for
    /// `freshness` seconds, and so do the other three values about reps.
    public var meanConcentricVelocityMps: Double?
    /// 0...100, from three reps on.
    public var velocityLossPercent: Double?
    public var headPosture: HeadPosture
    public var repCount: Int
    /// The head turns or nods without going up or down, as when looking around the gym.
    public var isHeadTurnArtifact: Bool
    /// How far the head usually rises in one of the reps. Nil before the second rep.
    public var repDisplacementMeters: Double?

    public init(
        timestamp: Date,
        isConnected: Bool,
        isMovingVertically: Bool = false,
        verticalDisplacementMeters: Double = 0,
        meanConcentricVelocityMps: Double? = nil,
        velocityLossPercent: Double? = nil,
        headPosture: HeadPosture = .unknown,
        repCount: Int = 0,
        isHeadTurnArtifact: Bool = false,
        repDisplacementMeters: Double? = nil
    ) {
        self.timestamp = timestamp
        self.isConnected = isConnected
        self.isMovingVertically = isMovingVertically
        self.verticalDisplacementMeters = verticalDisplacementMeters
        self.meanConcentricVelocityMps = meanConcentricVelocityMps
        self.velocityLossPercent = velocityLossPercent
        self.headPosture = headPosture
        self.repCount = repCount
        self.isHeadTurnArtifact = isHeadTurnArtifact
        self.repDisplacementMeters = repDisplacementMeters
    }

    /// One letter each, because the names would be longer than the values.
    private enum CodingKeys: String, CodingKey {
        case timestamp = "t", isConnected = "c", isMovingVertically = "m", verticalDisplacementMeters = "d"
        case meanConcentricVelocityMps = "v", velocityLossPercent = "l", headPosture = "p", repCount = "n"
        case isHeadTurnArtifact = "a", repDisplacementMeters = "r"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            timestamp: try c.decode(Date.self, forKey: .timestamp),
            isConnected: try c.value(.isConnected, default: false),
            isMovingVertically: try c.value(.isMovingVertically, default: false),
            verticalDisplacementMeters: try c.value(.verticalDisplacementMeters, default: 0),
            meanConcentricVelocityMps: try c.decodeIfPresent(Double.self, forKey: .meanConcentricVelocityMps),
            velocityLossPercent: try c.decodeIfPresent(Double.self, forKey: .velocityLossPercent),
            headPosture: try c.value(.headPosture, default: .unknown),
            repCount: try c.value(.repCount, default: 0),
            isHeadTurnArtifact: try c.value(.isHeadTurnArtifact, default: false),
            repDisplacementMeters: try c.decodeIfPresent(Double.self, forKey: .repDisplacementMeters)
        )
    }
}

// MARK: - Tracker

/// Follows the head up and down.
///
/// The hands stay where they are in pull-ups, push-ups and on many leg machines, but the head goes with the body, so it
/// shows the reps and their real speed. The reps of the current set are part of `summary`, which
/// `MotionDetectionPipeline` compares with the wrist. For exercises that only the head shows, see
/// `supportsHeadOnlyTracking`, it reports whole sets itself.
///
/// Feed samples from one task, in order, at any rate from about 20 Hz.
public actor HeadphoneMotionTracker {
    enum Tuning {
        /// Seconds between evaluations.
        static let hop = 0.5
        /// Keeps the pace of reps. Steps bounce the head about twice a second, which is above it.
        static let paceOfReps = [MotionSignal.Biquad.lowPass(1.6)]
        static let smoothing = [MotionSignal.Biquad.lowPass(5)]
        /// Seconds whose typical speed counts as standing still, because the head is as often on its way up as down.
        /// Getting down to the floor or a hard last rep takes less than half of that and does not change what is typical.
        static let typical = 10.0
        /// Seconds that count as now.
        static let recent = 2.5
        /// Motion kept while no set is going on, and before the first rep of one.
        static let preRoll = 12.0
        static let lead = 5.0
        static let longestSet = 300.0
        /// A gap this long means the headphones were taken out or lost the connection.
        static let brokenStream = 1.5

        /// Metres. Less is breathing and swaying.
        static let leastTravel = 0.04
        /// Metres per second squared, RMS at the pace of reps. Below this the head is still. Even a grind of four seconds
        /// stays above it.
        static let still = 0.03
        /// How far the headphones go up and down by themselves when the head tips by one radian, in metres, because they
        /// sit above and beside the joint. Turning does not lift them, but the sensors are less exact in the meantime.
        static let liftPerTilt = 0.12
        static let liftPerTurn = 0.015
        /// rad/s, RMS. Looking around is faster.
        static let turning = 0.5

        /// Share of the usual way that a movement needs to count as going up or down.
        static let turningPoint = 0.35
        /// Share of the highest speed below which the head stands still at either end of a rep, and the limits of that in
        /// metres per second.
        static let standingStill = (share: 0.08, speed: 0.02 ... 0.04)
        /// The share of a rep during which the head is faster than that. It takes 0.95 at an even pace and 0.85 when the
        /// lifter speeds up and slows down as gently as possible.
        static let timedShare = 0.9
        /// Metres. Less is noise and does not end a pause.
        static let stir = 0.015
        /// Seconds it may do so on the way, at a sticking point.
        static let stuck = 0.5
        /// How far a turning point may be off, in seconds, and how long a rep can take that still shows the drift.
        static let slack = 0.2
        static let longestCycle = 12.0
        /// From this length on, drift changes noticeably within a rep. In shorter ones the ends are not exact enough to tell.
        static let longCycle = 3.0
        /// A single movement that seems to take longer than this turned around somewhere in the rest before or after it.
        static let longestMovement = 5.0
        /// Share of the way up that may be missing on the way down.
        static let comesBack = 0.25
        /// Metres per second, on average. Slower movements cannot be told from drift.
        static let slowest = 0.04
        /// How long one way up can take, in seconds.
        static let wayUp = 0.3 ... 8.0
        /// Seconds after which the end of a movement is certain.
        static let certain = 0.3
        /// The way covered at the pace of reps, compared with all of it. The rest was steps.
        static let atPace = 0.7 ... 1.4
        /// The way a rep covers compared with the others of its set.
        static let alike = 0.6 ... 1.65
        /// The same for the first and the last one, which may be the jump to the bar or the step out of the machine, and how
        /// many times faster than a rep those are. Only sets of at least this many reps can spare one.
        static let alikeAtTheEnds = 0.75 ... 1.35
        static let jump = 1.6
        static let repsToSpare = 4
        /// Seconds from one rep to the next below which these are steps or jumps.
        static let quickestRep = 0.85
        /// Seconds between two reps of the same set.
        static let longestPause = 8.0
        /// Seconds after the last rep that end a set, at least and at most, and as long as the head still moves.
        static let gap = 4.0 ... 12.0
        /// The same before there is a usual pace.
        static let firstGap = 8.0
        static let gapWhileMoving = 14.0
        /// Share of a rep within the last seconds that means the next one is under way.
        static let underWay = 0.25
        /// How even the breaks have to be in a short set that nothing but the head shows, compared with the usual one.
        /// Loading a bar takes three bows as well.
        static let evenGaps = 0.45 ... 2.2
        static let unevenGaps = 0.35 ... 3.5
    }

    /// What the head does in one rep.
    private struct Movement {
        /// Metres.
        let travel: ClosedRange<Double>
        /// How far it may tip on the way, in radians. Bending down to a plate is no squat.
        let mostTilt: Double
        /// Whether a rep begins on the way down. Nil when it is not known.
        let isLoweredFirst: Bool?

        static let any = Movement(travel: 0.08 ... 1.4)

        /// Nil when the head does not show the reps.
        init?(exerciseId id: String) {
            func has(_ words: String...) -> Bool { words.contains(where: id.contains) }
            if has("calf-raise") {
                // Sitting, only the knees go up.
                if has("seated", "leg-press") { return nil }
                self.init(travel: 0.035 ... 0.2, mostTilt: 0.6, isLoweredFirst: false)
            } else if has("hack-squat", "belt-squat", "pendulum-squat", "sissy-squat") {
                self.init(travel: 0.12 ... 1.1, mostTilt: 0.7, isLoweredFirst: true)
            } else if has("leg-press") {
                self.init(travel: 0.05 ... 0.7, mostTilt: 0.6, isLoweredFirst: true)
            } else if has("crunch") {
                // The head stays on the floor, or goes from side to side.
                if has("reverse", "bicycle") { return nil }
                self.init(travel: 0.06 ... 0.6, isLoweredFirst: false)
            } else if has("sit-up") {
                self.init(travel: 0.12 ... 1.3, isLoweredFirst: false)
            } else if has("rollout", "nordic-hamstring-curl") || (has("back-extension") && !has("reverse")) {
                self.init(travel: 0.12 ... 1.3, isLoweredFirst: true)
            } else {
                return nil
            }
        }

        private init(travel: ClosedRange<Double>, mostTilt: Double = .infinity, isLoweredFirst: Bool? = nil) {
            self.travel = travel
            self.mostTilt = mostTilt
            self.isLoweredFirst = isLoweredFirst
        }
    }

    /// A moment at `MotionSignal.rate`.
    private struct Frame {
        let time: Double
        /// Metres per second squared, positive upwards.
        let up: Double
        let gravity: SIMD3<Double>
        let rotation: SIMD3<Double>
    }

    /// One way between two turning points, without the time the head stands still at either end.
    private struct Way: Hashable {
        let start: Double
        let end: Double
        let travel: Double
        /// Never negative, in metres per second.
        let speed: [Double]

        /// All of it, with the slow ends.
        var seconds: Double { Double(speed.count) / MotionSignal.rate / Tuning.timedShare }
        /// On average, in metres per second.
        var meanSpeed: Double { travel / seconds }
    }

    private struct Rep {
        let up: Way
        /// Which of the ways between two turning points it belongs to. Two with the same number have no way down between
        /// them, so only one of them is a rep.
        let leg: Int
        let down: (before: Way?, after: Way?)
    }

    /// The exercise that comes next in the routine. Sets are reported only for those that
    /// `supportsHeadOnlyTracking`, but the summary covers every exercise.
    public private(set) var plannedExerciseId: String?
    /// How the head moves right now. Send it about twice a second.
    public private(set) var summary: HeadphoneMotionSummary

    private let lvpStore: PersonalLVPStore
    private let date: @Sendable (Double) -> Date
    private var minimumReps: Int

    private var resampler = Resampler()
    private var frames: [Frame] = []
    private var lastTimestamp: Double?
    private var framesSinceEvaluation = 0
    /// Everything before this belongs to a set that is over.
    private var countedUntil = -Double.infinity
    /// The first rep of the current set, once there has been one.
    private var startedAt: Double?
    private var current: [Rep] = []
    private var finished: [Rep] = []

    /// - Parameters:
    ///   - minimumReps: Pass `AutoDetectionConfig.minimumRepThreshold`.
    ///   - lvpStore: The user's own speed at failure. Read only.
    ///   - date: Converts a sample timestamp to wall-clock time, as in `MotionDetectionPipeline`.
    public init(
        minimumReps: Int = AutoDetectionConfig().minimumRepThreshold,
        lvpStore: PersonalLVPStore = PersonalLVPStore(),
        date: @escaping @Sendable (Double) -> Date = {
            Date(timeIntervalSinceNow: $0 - ProcessInfo.processInfo.systemUptime)
        }
    ) {
        self.minimumReps = Self.clamped(minimumReps)
        self.lvpStore = lvpStore
        self.date = date
        summary = HeadphoneMotionSummary(timestamp: .distantPast, isConnected: false)
    }

    /// Whether the head shows the reps of this exercise while the hands hold on to something: squat machines, standing
    /// calf raises, crunches, sit-ups, back extensions and rollouts.
    ///
    /// Leg presses are included because the seat of some machines slides. When only the sled moves the head stays where it
    /// is, and no set is reported. So keep `AssistedMachineDetector` running for them.
    public static func supportsHeadOnlyTracking(exerciseId: String) -> Bool { Movement(exerciseId: exerciseId) != nil }

    private static func clamped(_ reps: Int) -> Int {
        min(max(reps, RepCounter.minimumRepRange.lowerBound), RepCounter.minimumRepRange.upperBound)
    }

    // MARK: Settings

    public func setMinimumReps(_ reps: Int) { minimumReps = Self.clamped(reps) }

    /// Call when the routine or the position in it changes.
    public func setPlannedExercise(id: String?) {
        guard id != plannedExerciseId else { return }
        plannedExerciseId = id
        // The reps so far were made for something else.
        startedAt = nil
        current = []
        countedUntil = frames.last?.time ?? countedUntil
    }

    /// Call from `CMHeadphoneMotionManagerDelegate`. Samples connect it by themselves.
    public func setConnected(_ isConnected: Bool, at time: Date = Date()) {
        guard isConnected != summary.isConnected else { return }
        reset()
        summary = HeadphoneMotionSummary(timestamp: time, isConnected: isConnected)
    }

    /// Drops everything about the set in progress and the one before it.
    public func reset() {
        forgetMotion()
        finished = []
        summary = HeadphoneMotionSummary(timestamp: summary.timestamp, isConnected: summary.isConnected)
    }

    private func forgetMotion() {
        resampler = Resampler()
        frames = []
        lastTimestamp = nil
        framesSinceEvaluation = 0
        countedUntil = -.infinity
        startedAt = nil
        current = []
    }

    // MARK: Streaming

    /// - Parameter samples: Oldest first.
    /// - Returns: The sets that turned out to be complete, for the planned exercise. Empty most of the time.
    public func process(_ samples: [HeadphoneMotionSample]) -> [DetectedSetEvent] {
        var events: [DetectedSetEvent] = []
        for sample in samples where sample.isUsable {
            if let last = lastTimestamp {
                guard sample.timestamp > last else { continue }
                if sample.timestamp - last > Tuning.brokenStream {
                    if let event = close(current) { events.append(event) }
                    forgetMotion()
                }
            }
            lastTimestamp = sample.timestamp
            for frame in resampler.append(sample) {
                frames.append(frame)
                framesSinceEvaluation += 1
                if Double(framesSinceEvaluation) >= Tuning.hop * MotionSignal.rate {
                    framesSinceEvaluation = 0
                    events += evaluate()
                }
            }
        }
        return events
    }

    /// Ends the set at once, for when the user finishes or pauses the workout right after the last rep.
    public func finishCurrentSet() -> DetectedSetEvent? {
        let events = evaluate()
        let event = close(current)
        updateSummary()
        return event ?? events.last
    }

    private func evaluate() -> [DetectedSetEvent] {
        guard let now = frames.last?.time, Double(frames.count) >= MotionSignal.rate else { return [] }
        let path = self.path()
        var bouts = bouts(reps(on: path))
        let latest = bouts.popLast() ?? []
        // Another set has started already.
        var events = bouts.compactMap(close)
        current = latest
        if let last = current.last, now - last.up.end > patience(path) {
            if let event = close(current) { events.append(event) }
        }
        updateSummary(path)

        // The count can waver while a rep is under way, and what is gone cannot be counted again.
        if let first = current.first { startedAt = min(startedAt ?? first.up.start, first.up.start) }
        if current.isEmpty, let start = startedAt, now - start > Tuning.preRoll { startedAt = nil }
        let start = min(now - Tuning.preRoll, (startedAt ?? now) - Tuning.lead)
        frames.removeFirst(frames.firstIndex { $0.time >= max(start, now - Tuning.longestSet) } ?? 0)
        return events
    }

    /// Seconds without another rep that end the current set.
    private func patience(_ path: Path) -> Double {
        let gaps = Self.gaps(current)
        let usual = gaps.isEmpty ? Tuning.firstGap : MotionSignal.quantile(gaps, 0.5) * 2.2
        // Walking away sways the head a little as well.
        let isGoingOn = path.recentTravel >= max(
            Tuning.leastTravel * 1.5, Self.usualTravel(current) * Tuning.underWay
        )
        return isGoingOn ? Tuning.gapWhileMoving : min(Tuning.gap.upperBound, max(Tuning.gap.lowerBound, usual))
    }

    /// Ends a set.
    /// - Returns: Nil when it is not for this tracker to report.
    private func close(_ reps: [Rep]) -> DetectedSetEvent? {
        guard let end = reps.last?.up.end else { return nil }
        countedUntil = end
        startedAt = nil
        current = []
        let reps = withoutStandingUp(reps)
        guard reps.count >= 2 else { return nil }
        finished = reps
        guard let plannedExerciseId, Self.supportsHeadOnlyTracking(exerciseId: plannedExerciseId),
              reps.count >= minimumReps, Self.isEven(reps) else { return nil }
        return event(reps, exerciseId: plannedExerciseId)
    }

    // MARK: Reps

    private var movement: Movement { plannedExerciseId.flatMap(Movement.init) ?? .any }

    private func path() -> Path { Path(frames, travel: movement.travel) }

    private func reps(on path: Path) -> [Rep] {
        let movement = movement
        // Standing up and then rising on the toes is one way up with a break in it, so each can hold several.
        let ways = path.turningPoints.indices.dropFirst().map { i in
            (isUp: path.turningPoints[i].isTop, parts: path.ways(to: i))
        }
        let end = (frames.last?.time ?? 0) - Tuning.certain
        return ways.indices.filter { ways[$0].isUp }.flatMap { i in
            ways[i].parts.compactMap { up -> Rep? in
                guard up.start > countedUntil, up.end < end, Tuning.wayUp ~= up.seconds, movement.travel ~= up.travel
                else { return nil }
                let head = path.head(from: up.start, to: up.end)
                guard head.tilt <= movement.mostTilt, up.travel > head.ownLift else { return nil }
                return Rep(up: up, leg: i, down: (
                    i > 0 ? ways[i - 1].parts.last : nil, i + 1 < ways.count ? ways[i + 1].parts.first : nil
                ))
            }
        }
    }

    /// Splits the reps into sets and drops the movements in between that are no reps.
    private func bouts(_ reps: [Rep]) -> [[Rep]] {
        var bouts: [[Rep]] = []
        for rep in reps {
            if let last = bouts.last?.last, rep.up.start - last.up.end <= Tuning.longestPause {
                bouts[bouts.count - 1].append(rep)
            } else {
                bouts.append([rep])
            }
        }
        // Where it is known how a rep begins, `withoutStandingUp` finds such movements more reliably.
        let mayBeJump = movement.isLoweredFirst == nil
        return bouts.map { reps in
            let usual = Self.usualTravel(reps)
            return Self.withoutGettingOnAndOff(reps.filter { Tuning.alike ~= $0.up.travel / usual }, mayBeJump: mayBeJump)
        }
        // Steps and jumps.
        .filter { $0.count < 3 || MotionSignal.quantile(Self.gaps($0), 0.5) >= Tuning.quickestRep }
    }

    /// Drops ways up that are not alike the others at either end, and of two without a way down between them the odd one.
    private static func withoutGettingOnAndOff(_ reps: [Rep], mayBeJump: Bool) -> [Rep] {
        var reps = reps
        func isOdd(_ rep: Rep, _ others: ArraySlice<Rep>) -> Bool {
            !(Tuning.alikeAtTheEnds ~= rep.up.travel / usualTravel(others))
                || rep.up.meanSpeed > MotionSignal.quantile(others.map(\.up.meanSpeed), 0.5) * Tuning.jump
        }
        if mayBeJump, reps.count >= Tuning.repsToSpare, let first = reps.first, isOdd(first, reps.dropFirst()) {
            reps.removeFirst()
        }
        // A last rep that is slower or shorter than the others is a hard one.
        if mayBeJump, reps.count >= Tuning.repsToSpare, let last = reps.last, isOdd(last, reps.dropLast()),
           last.up.travel > usualTravel(reps) {
            reps.removeLast()
        }
        let usual = usualTravel(reps)
        return reps.enumerated().filter { i, rep in
            func isWorse(than other: Int) -> Bool {
                guard reps.indices.contains(other), reps[other].leg == rep.leg else { return false }
                let (own, its) = (abs(rep.up.travel - usual), abs(reps[other].up.travel - usual))
                return own > its || (own == its && other > i)
            }
            return !isWorse(than: i - 1) && !isWorse(than: i + 1)
        }.map(\.element)
    }

    /// Every rep has a way down, either before it or after it. A way up without one is how the lifter got into the machine
    /// or out of it. When it is not known on which side to look, all of them stay.
    private func withoutStandingUp(_ reps: [Rep]) -> [Rep] {
        guard let first = reps.first, let last = reps.last, let isLoweredFirst = movement.isLoweredFirst
        else { return reps }
        if isLoweredFirst { return Self.isPaired(first.down.before, with: first.up) ? reps : Array(reps.dropFirst()) }
        return Self.isPaired(last.down.after, with: last.up) ? reps : reps.dropLast()
    }

    /// Whether the way down belongs to the same rep.
    private static func isPaired(_ down: Way?, with up: Way) -> Bool {
        guard let down, down.travel > up.travel * 0.5 else { return false }
        return min(abs(up.start - down.end), abs(down.start - up.end)) < Tuning.gap.lowerBound
    }

    private static func usualTravel(_ reps: some Collection<Rep>) -> Double {
        MotionSignal.quantile(reps.map(\.up.travel), 0.5)
    }

    private static func gaps(_ reps: [Rep]) -> [Double] { reps.adjacentPairs.map { $1.up.start - $0.up.start } }

    /// Regular enough to be a set without anybody else having seen it.
    private static func isEven(_ reps: [Rep]) -> Bool {
        let gaps = gaps(reps), usual = MotionSignal.quantile(gaps, 0.5)
        guard !gaps.isEmpty else { return true }
        let limits = reps.count < 5 ? Tuning.evenGaps : Tuning.unevenGaps
        return usual >= Tuning.quickestRep && gaps.allSatisfy { limits ~= $0 / usual }
    }

    // MARK: Results

    private func updateSummary(_ path: Path? = nil) {
        guard let last = frames.last else { return }
        let path = path ?? self.path()
        if let end = finished.last?.up.end, last.time - end > HeadphoneMotionSummary.freshness { finished = [] }
        // One rep of the next set says less than all of the last one.
        let reps = current.count < 2 && !finished.isEmpty ? finished : current
        // A single way up could be anything.
        let speeds = reps.count < 2 ? [] : reps.map(\.up.meanSpeed)
        let head = path.recentHead
        let isTurning = head.turning >= Tuning.turning && path.recentTravel <= max(Tuning.leastTravel * 1.5, head.ownLift)
        summary = HeadphoneMotionSummary(
            timestamp: date(last.time), isConnected: true,
            isMovingVertically: !isTurning && path.recentTravel >= Tuning.leastTravel,
            verticalDisplacementMeters: path.recentTravel.rounded(digits: 3),
            meanConcentricVelocityMps: speeds.isEmpty ? nil : MotionSignal.mean(speeds).rounded(digits: 3),
            velocityLossPercent: VelocityEstimator.velocityLoss(speeds)?.rounded(digits: 1),
            headPosture: HeadPosture(gravity: head.gravity), repCount: reps.count, isHeadTurnArtifact: isTurning,
            repDisplacementMeters: speeds.isEmpty ? nil : Self.usualTravel(reps).rounded(digits: 3)
        )
    }

    private func event(_ reps: [Rep], exerciseId: String) -> DetectedSetEvent? {
        guard let first = reps.first, let last = reps.last else { return nil }
        let usual = Self.usualTravel(reps)
        // Squats go down before they go up, calf raises the other way round.
        let startsDown = movement.isLoweredFirst == true
        let telemetry = reps.indices.map { i -> RepTelemetry in
            let down = startsDown ? reps[i].down.before : reps[i].down.after
            let between = startsDown ? down : i > 0 ? reps[i - 1].down.after : nil
            let pause = i > 0 ? reps[i].up.start - reps[i - 1].up.end - (between?.seconds ?? 0) : 0
            return RepTelemetry(
                concentricVelocity: reps[i].up.meanSpeed.rounded(digits: 3),
                concentricSeconds: reps[i].up.seconds.rounded(digits: 2),
                eccentricSeconds: (down?.seconds ?? 0).rounded(digits: 2),
                pauseBeforeSeconds: max(0, pause).rounded(digits: 2),
                stickingPointRatio: SetEffortAnalyzer.stickingPoint(reps[i].up.speed)?.rounded(digits: 2)
            )
        }
        let effort = SetEffortAnalyzer.summary(telemetry, isFixedHand: false, failedRepDetected: false)
        let rir = RIREstimator().estimate(effort, exerciseId: exerciseId, profile: lvpStore.profile(for: exerciseId))
        let isRIRUsable = rir.map { $0.confidence >= SetSnapshot.usableRIRConfidence } ?? false
        let spread = MotionSignal.rms(reps.map { $0.up.travel / usual - 1 })
        return DetectedSetEvent(
            exerciseId: exerciseId, candidateExerciseIds: [exerciseId],
            // The routine says which exercise it is. How alike the reps are says whether it was one.
            confidence: (0.95 - min(0.35, spread)).rounded(digits: 2),
            reps: reps.count,
            startedAt: date(startsDown ? first.down.before?.start ?? first.up.start : first.up.start),
            endedAt: date(startsDown ? last.up.end : last.down.after?.end ?? last.up.end),
            meanConcentricVelocity: effort.meanConcentricVelocity,
            velocityLossPercent: effort.velocityLossPercent,
            suggestedRPE: isRIRUsable
                ? rir?.suggestedRPE : effort.velocityLossPercent.map(VelocityEstimator.suggestedRPE),
            // The head says nothing about how the wrist moves, so nothing is learned from it.
            embedding: [Float](repeating: 0, count: Embedding.dimension),
            estimatedRIR: rir?.estimatedRIR, rirConfidence: rir?.confidence,
            reachedFailure: rir?.reachedFailure ?? false, grinderScore: effort.grinderScore,
            repTelemetry: telemetry, effort: effort
        )
    }

    // MARK: Signal

    /// Brings any sample rate to `MotionSignal.rate`: the average over each step of a line drawn through the samples. It
    /// smooths a fast sensor and fills the holes of a slow one.
    private struct Resampler {
        private static let step = 1 / MotionSignal.rate
        private var previous: (time: Double, value: SIMD8<Double>)?
        private var sum = SIMD8<Double>.zero
        private var end = 0.0

        mutating func append(_ sample: HeadphoneMotionSample) -> [Frame] {
            let gravity = SIMD3<Double>(sample.gravity).normalized, rotation = SIMD3<Double>(sample.rotationRate)
            let value = SIMD8(
                sample.verticalAccelerationG * MotionSignal.metresPerSecondSquaredPerG,
                gravity.x, gravity.y, gravity.z, rotation.x, rotation.y, rotation.z, 0
            )
            guard var (time, last) = previous else {
                previous = (sample.timestamp, value)
                end = sample.timestamp + Self.step
                return []
            }
            var frames: [Frame] = []
            while sample.timestamp >= end {
                let next = last + (value - last) * ((end - time) / (sample.timestamp - time))
                let mean = (sum + (last + next) / 2 * (end - time)) / Self.step
                frames.append(Frame(
                    time: end - Self.step / 2, up: mean[0], gravity: SIMD3(mean[1], mean[2], mean[3]),
                    rotation: SIMD3(mean[4], mean[5], mean[6])
                ))
                (time, last, sum) = (end, next, .zero)
                end += Self.step
            }
            sum += (last + value) / 2 * (sample.timestamp - time)
            previous = (sample.timestamp, value)
            return frames
        }
    }

    /// Where the head is and how it is held, over everything that is remembered.
    private struct Path {
        struct Head {
            /// Average direction.
            let gravity: SIMD3<Double>
            /// Furthest that it tips from how it was held at first, and how far it turns back and forth, in radians.
            let tilt: Double
            let turn: Double
            /// RMS, in rad/s.
            let turning: Double

            /// Metres that the headphones go up and down by themselves with this.
            var ownLift: Double { tilt * Tuning.liftPerTilt + turn * Tuning.liftPerTurn }
        }

        /// Where the head goes from up to down and back.
        let turningPoints: [(index: Int, isTop: Bool)]
        /// How far it went up and down in the last seconds, in metres, and what the head did in the meantime.
        let recentTravel: Double
        let recentHead: Head
        private let frames: [Frame]
        /// Speed in metres per second, off by an unknown amount that changes slowly.
        private let raw: [Double]
        /// The same without steps.
        private let slow: [Double]
        /// How far the head goes to each turning point from the one before it, in metres. In quick reps this suffers from the
        /// low sample rate.
        private let legs: [Double]
        /// In metres. Drifts too much to compare moments that are more than one quick rep apart.
        private let height: [Double]
        /// Roughly what `raw` and `slow` say when the head stands still.
        private let level: [Double]

        /// - Parameter travel: How far the head goes in one rep, in metres.
        init(_ frames: [Frame], travel: ClosedRange<Double>) {
            self.frames = frames
            let up = frames.map(\.up), step = 1 / MotionSignal.rate
            let all = MotionSignal.cumulativeIntegral(MotionSignal.filterZeroPhase(up, Tuning.smoothing), step: step)
            let slowAcceleration = MotionSignal.filterZeroPhase(up, Tuning.paceOfReps)
            let slow = MotionSignal.cumulativeIntegral(slowAcceleration, step: step)
            // A filter against drift would let every step to the machine fade out slowly and bury the first reps.
            let level = Self.typical(slow)
            let height = MotionSignal.cumulativeIntegral(zip(slow, level).map { $0 - $1 }, step: step)
            self.slow = slow
            // The recording can begin in the middle of a step, and then all of the speed is off by that.
            let offset = MotionSignal.quantile(zip(all, slow).map { $0 - $1 }, 0.5)
            raw = all.map { $0 - offset }
            self.level = level
            self.height = height

            func points(_ least: Double) -> [(index: Int, isTop: Bool)] {
                MotionSignal.turningPoints(height, over: 0 ..< height.count, least: least)
            }
            let least = travel.lowerBound * 0.6
            let first = points(least)
            let rises = first.adjacentPairs.filter(\.1.isTop).map { height[$1.index] - height[$0.index] }
            turningPoints = points(max(
                least, MotionSignal.quantile(rises.filter { travel ~= $0 }, 0.5) * Tuning.turningPoint
            ))

            // The head stands still wherever it turns around, which says how far the speed has drifted.
            var speed = zip(slow, level).map { $0 - $1 }, legs = turningPoints.prefix(1).map { _ in 0.0 }
            for (from, to) in turningPoints.adjacentPairs.map({ ($0.index, $1.index) }) {
                // At the very end it is still under way, and has not turned around yet.
                let isOver = Double(slow.count - to) > Tuning.certain * MotionSignal.rate
                let slope = isOver ? (slow[to] - slow[from]) / Double(to - from) : 0
                for i in from ... to { speed[i] = slow[i] - slow[from] - slope * Double(i - from) }
                legs.append(speed[from ... to].reduce(0, +) * step)
            }
            self.legs = legs
            let recent = max(0, frames.count - Int(Tuning.recent * MotionSignal.rate)) ..< frames.count
            let way = MotionSignal.cumulativeIntegral(Array(speed[recent]), step: step)
            recentTravel = MotionSignal.rms(slowAcceleration[recent]) < Tuning.still
                ? 0 : (way.max() ?? 0) - (way.min() ?? 0)
            recentHead = Self.head(frames[recent])
        }

        /// The middle one of all values around each moment.
        private static func typical(_ values: [Double]) -> [Double] {
            let length = min(values.count, Int(Tuning.typical * MotionSignal.rate)), stride = 5
            // As long at both ends, because a shorter one could lie within a single slow rep.
            let known = Swift.stride(from: 0, to: values.count + stride, by: stride).map { i in
                let start = min(max(0, i - length / 2), values.count - length)
                return MotionSignal.quantile(values[start ..< start + length], 0.5)
            }
            return values.indices.map { i in
                let (left, share) = (i / stride, Double(i % stride) / Double(stride))
                return known[left] + (known[left + 1] - known[left]) * share
            }
        }

        /// The reps that contain the way to a turning point, from top to top and from bottom to bottom.
        private func reps(around index: Int) -> [Range<Int>] {
            guard turningPoints.indices.dropFirst().contains(index) else { return [] }
            return [index - 2, index - 1].compactMap { first in
                guard first >= 0, first + 2 < turningPoints.count else { return nil }
                let range = turningPoints[first].index ..< turningPoints[first + 2].index
                let seconds = Double(range.count) / MotionSignal.rate
                var gain = abs(legs[first + 1] + legs[first + 2])
                if seconds < Tuning.longCycle { gain = min(gain, abs(height[range.upperBound] - height[range.lowerBound])) }
                return seconds < Tuning.longestCycle && gain < abs(legs[index]) * Tuning.comesBack ? range : nil
            }
        }

        func head(from start: Double, to end: Double) -> Head {
            Self.head(frames[...].drop { $0.time < start }.prefix { $0.time <= end })
        }

        private static func head(_ frames: ArraySlice<Frame>) -> Head {
            guard let first = frames.first?.gravity.normalized else {
                return Head(gravity: .zero, tilt: 0, turn: 0, turning: 0)
            }
            var gravity = SIMD3<Double>.zero, power = 0.0, closest = 1.0
            var turn = 0.0
            for frame in frames {
                gravity += frame.gravity
                power += frame.rotation.dot(frame.rotation)
                closest = min(closest, frame.gravity.normalized.dot(first))
                turn += frame.rotation.length / MotionSignal.rate
            }
            return Head(
                gravity: gravity / Double(frames.count), tilt: acos(min(1, max(-1, closest))), turn: turn,
                turning: (power / Double(frames.count)).squareRoot()
            )
        }

        /// Measures the movements on the way to a turning point from the one before it.
        ///
        /// A rep ends where it began, so its average speed is zero, and what remains of it is drift. That is more exact than
        /// taking the drift from the two moments in which the head turns around, as `VelocityEstimator` does, because at
        /// the low sample rate of headphones those are easily missed by a tenth of a second.
        func ways(to index: Int) -> [Way] {
            let from = turningPoints[index - 1].index, to = turningPoints[index].index
            let sign: Double = turningPoints[index].isTop ? 1 : -1
            let slack = Int(Tuning.slack * MotionSignal.rate)
            let start = max(0, from - slack), end = min(raw.count - 1, to + slack)

            /// What `slow` and `raw` say when the head stands still, as far as the reps around the movement show it. Only
            /// `slow` is free of steps, and at its turning points it shows nothing but drift.
            func drift(in reps: [Range<Int>], at moment: Int) -> Double {
                MotionSignal.mean(reps.map { rep in
                    let isLong = Double(rep.count) > Tuning.longCycle * MotionSignal.rate
                    let slope = isLong ? (slow[rep.upperBound] - slow[rep.lowerBound]) / Double(rep.count) : 0
                    return MotionSignal.mean(slow[rep]) + slope * (Double(moment - rep.lowerBound) - Double(rep.count) / 2)
                })
            }
            func line(from a: (at: Int, value: Double), to b: (at: Int, value: Double)) -> [Double] {
                let slope = (b.value - a.value) / Double(b.at - a.at)
                return (start ... end).map { a.value + slope * Double($0 - a.at) }
            }
            let own = reps(around: index), before = reps(around: index - 1), after = reps(around: index + 1)
            let isLong = Double(to - from) > Tuning.longestMovement * MotionSignal.rate
            let still: [Double]
            if !own.isEmpty {
                still = line(from: (start, drift(in: own, at: start)), to: (end, drift(in: own, at: end)))
            } else if isLong, before.isEmpty, after.isEmpty {
                still = Array(level[start ... end])
            } else {
                // A single movement, such as standing up. A rep right before or after it still shows the drift there.
                var first = before.isEmpty ? slow[from] : drift(in: before, at: from)
                var last = after.isEmpty ? slow[to] : drift(in: after, at: to)
                if isLong, before.isEmpty { first = last } else if isLong, after.isEmpty { last = first }
                still = line(from: (from, first), to: (to, last))
            }
            let all = zip(raw[start ... end], still).map { ($0 - $1) * sign }
            let atPace = zip(slow[start ... end], still).map { ($0 - $1) * sign }
            let limits = Tuning.standingStill.speed
            let least = min(limits.upperBound, max(limits.lowerBound, (all.max() ?? 0) * Tuning.standingStill.share))
            var parts: [ClosedRange<Int>] = []
            for i in all.indices where all[i] > least {
                if let part = parts.last, part.upperBound == i - 1 {
                    parts[parts.count - 1] = part.lowerBound ... i
                } else {
                    parts.append(i ... i)
                }
            }
            var runs: [ClosedRange<Int>] = []
            for part in parts where all[part].reduce(0, +) / MotionSignal.rate >= Tuning.stir {
                if let run = runs.last,
                   Double(part.lowerBound - run.upperBound) <= Tuning.stuck * MotionSignal.rate {
                    runs[runs.count - 1] = run.lowerBound ... part.upperBound
                } else {
                    runs.append(part)
                }
            }
            return runs.compactMap { run in
                let moving = all[run].map { max(0, $0) }
                guard moving.count > 4, MotionSignal.mean(moving) >= Tuning.slowest,
                      Tuning.atPace ~= atPace[run].reduce(0, +) / moving.reduce(0, +) else { return nil }
                return Way(
                    start: frames[start + run.lowerBound].time, end: frames[start + run.upperBound].time,
                    travel: moving.reduce(0, +) / MotionSignal.rate, speed: moving
                )
            }
        }
    }
}

private extension Array {
    var adjacentPairs: [(Element, Element)] { Array<(Element, Element)>(zip(self, dropFirst())) }
}

private extension Double {
    func rounded(digits: Int) -> Double {
        let scale = pow(10, Double(digits))
        return isFinite ? (self * scale).rounded() / scale : 0
    }
}

// MARK: - Fusion

/// Corrects what the wrist says about a set with what the head did.
///
/// Whether the hand is above or below the elbow does not tell a pull-up from a press, nor a push-up from a dip. The head
/// does: it goes up with the body or stays where it is, and looks at the floor or ahead. And where the hand holds a bar
/// or the floor, only the head has a lifting speed.
public enum HeadphoneWristFusion {
    enum Tuning {
        /// Gravity along the forearm with the hand above and below the elbow.
        static let overhead = -0.55
        static let planted = 0.55
        /// Metres the head rises in a pull-up, and in a push-up or dip.
        static let pullUp = 0.22
        static let pushUp = 0.16
        /// Metres. A lifter who presses or pulls something else moves the head less.
        static let headStays = 0.1
        /// Metres per second, RMS. In pull-ups the wrist stays below the first, and presses are faster. On the floor the
        /// watch is further from where the hand holds on.
        static let heldBar = 0.1
        static let heldFloor = 0.15

        /// Share of the remaining doubt that goes when both sensors agree, and the confidence in a corrected exercise.
        static let agreement = 0.6
        static let corrected = 0.85
        /// The same when the head only rules out what the wrist said.
        static let ruledOut = 0.6
        static let contradiction = 0.5

        /// Reps the head has to show to measure their speed, and as a share of those of the wrist.
        static let leastReps = 2
        static let sameReps = 0.6 ... 1.5
        /// Metres per second.
        static let speed = 0.05 ... 3.0
        /// The speed of the body says more about fatigue than how fast the forearm tips over the hand.
        static let headWeight = 2.0
    }

    /// How the arm was held during the set.
    public struct WristPosture: Hashable, Sendable {
        /// Average direction of gravity in the canonical wrist frame. `x` is near 1 with the hand below the elbow and near
        /// -1 with the hand above it.
        public let meanGravity: SIMD3<Double>
        /// RMS speed of the hand in metres per second. Nil when it is not known.
        ///
        /// It matters: the wrist of a back squat is as high as that of a pull-up, and with dumbbells it hangs as low as
        /// in a dip. The head moves in all of them, but only in pull-ups and dips the hand does not.
        public let speed: Double?

        public init(meanGravity: SIMD3<Double>, speed: Double? = nil) {
            self.meanGravity = meanGravity
            self.speed = speed
        }

        fileprivate func isHeld(below limit: Double) -> Bool? { speed.map { $0 < limit } }
    }

    /// - Parameters:
    ///   - event: What the wrist says.
    ///   - wrist: Nil when it is not known. Then the exercise stays as it is.
    ///   - summary: The head during the set, not after it.
    ///   - profile: What is known about this user and exercise.
    /// - Returns: `event` itself without headphones, or when the head was only looking around.
    public static func fuse(
        _ event: DetectedSetEvent, wrist: WristPosture?, summary: HeadphoneMotionSummary?,
        profile: PersonalLVPProfile? = nil
    ) -> DetectedSetEvent {
        measured(identified(event, wrist: wrist, summary: summary), summary: summary, profile: profile)
    }

    private static func usable(_ summary: HeadphoneMotionSummary?) -> HeadphoneMotionSummary? {
        summary.flatMap { $0.isConnected && !$0.isHeadTurnArtifact ? $0 : nil }
    }

    // MARK: Which exercise

    /// The first half of `fuse`.
    /// - Parameter known: Every exercise that was considered, best first, for when none of the top three will do.
    static func identified(
        _ event: DetectedSetEvent, wrist: WristPosture?, summary: HeadphoneMotionSummary?, known: [String] = []
    ) -> DetectedSetEvent {
        guard let summary = usable(summary), let wrist, wrist.meanGravity.x.isFinite else { return event }
        // The reps say it best. Without any, the head may have moved all the same.
        let travel = summary.repDisplacementMeters ?? summary.verticalDisplacementMeters
        let all = event.candidateExerciseIds + known

        if wrist.meanGravity.x < Tuning.overhead {
            let isHeld = wrist.isHeld(below: Tuning.heldBar)
            if travel >= Tuning.pullUp {
                // Lying below the bar it is a row.
                guard isHeld != false, summary.headPosture != .supine, summary.headPosture != .prone else { return event }
                return corrected(event, to: all.first(where: hangs) ?? "pull-up", isRight: hangs) {
                    keepsHeadStill($0) || (isHeld == true && !movesTheBody($0))
                }
            }
            if travel < Tuning.headStays { return withoutPullUp(event, among: all, isHeld: isHeld) }
        } else if wrist.meanGravity.x > Tuning.planted, travel >= Tuning.pushUp {
            let isHeld = wrist.isHeld(below: Tuning.heldFloor)
            guard isHeld != false else { return event }
            let isRight: (String) -> Bool, usual: String
            switch summary.headPosture {
            case .prone: (isRight, usual) = (isPushUp, "push-up")
            case .upright: (isRight, usual) = (isDip, "tricep-dip")
            // Dips lean forward and push-ups can look ahead, so in between it could be either.
            case .hinged, .supine, .unknown: return event
            }
            return corrected(event, to: all.first(where: isRight) ?? usual, isRight: isRight) {
                isPushUp($0) || isDip($0) || (isHeld == true && !movesTheBody($0))
            }
        }
        return event
    }

    /// - Parameter isWrong: Whether the head rules out this exercise.
    private static func corrected(
        _ event: DetectedSetEvent, to exerciseId: String, isRight: (String) -> Bool, isWrong: (String) -> Bool
    ) -> DetectedSetEvent {
        var event = event
        if isRight(event.exerciseId) {
            event.confidence += (1 - event.confidence) * Tuning.agreement
        } else if !event.isIdentified || isWrong(event.exerciseId) {
            event.exerciseId = exerciseId
            event.confidence = max(event.confidence, Tuning.corrected)
        } else {
            return event
        }
        event.reorderCandidates { !isRight($0) && isWrong($0) }
        return event
    }

    /// The head did not move, so the lifter did not pull themselves up.
    private static func withoutPullUp(
        _ event: DetectedSetEvent, among all: [String], isHeld: Bool?
    ) -> DetectedSetEvent {
        var event = event
        if keepsHeadStill(event.exerciseId) {
            event.confidence += (1 - event.confidence) * Tuning.agreement / 2
        } else if hangs(event.exerciseId) {
            // No press leaves the hand where it is, so when it is certain that it did, this was something else that
            // hangs, such as leg raises. The user has to say.
            if isHeld != true, let other = all.first(where: keepsHeadStill) {
                event.exerciseId = other
                event.confidence = min(event.confidence, Tuning.ruledOut)
            } else {
                event.confidence *= Tuning.contradiction
                return event
            }
        } else {
            return event
        }
        event.reorderCandidates(last: hangs)
        return event
    }

    /// Pull-ups in which the head rises. In scapular ones it hardly does.
    private static func hangs(_ id: String) -> Bool {
        ["pull-up", "chin-up"].contains(where: id.hasSuffix) && !id.hasPrefix("scapular")
    }

    /// In a handstand the head is upside down.
    private static func isPushUp(_ id: String) -> Bool { id.hasSuffix("push-up") && !id.hasPrefix("handstand") }

    private static func isDip(_ id: String) -> Bool { id.hasSuffix("-dip") }

    /// Presses and pulldowns, unless the legs help.
    private static func keepsHeadStill(_ id: String) -> Bool {
        (id.contains("press") || id.contains("pulldown"))
            && !["push-press", "leg-press", "clean-and-press"].contains(where: id.contains)
    }

    /// The head goes up and down in these as well, and the hands may hold on to something meanwhile.
    private static func movesTheBody(_ id: String) -> Bool {
        HeadphoneMotionTracker.supportsHeadOnlyTracking(exerciseId: id)
            || ["squat", "lunge", "step-up", "calf-raise", "row", "burpee", "muscle-up", "handstand"]
            .contains(where: id.contains)
    }

    // MARK: How hard

    /// The second half of `fuse`: the lifting speed of the body where the hand has none.
    static func measured(
        _ event: DetectedSetEvent, summary: HeadphoneMotionSummary?, profile: PersonalLVPProfile?
    ) -> DetectedSetEvent {
        guard let summary = usable(summary),
              ExerciseBiomechanicalGroup(exerciseId: event.exerciseId) == .fixedHandBodyweight,
              let speed = summary.meanConcentricVelocityMps, Tuning.speed ~= speed,
              // Otherwise the head lost the set on the way, or saw another one.
              summary.repCount >= Tuning.leastReps,
              Tuning.sameReps ~= Double(summary.repCount) / Double(max(1, event.reps))
        else { return event }
        var event = event
        event.meanConcentricVelocity = speed
        guard let loss = summary.velocityLossPercent, 0 ... 100 ~= loss else { return event }
        event.velocityLossPercent = loss

        guard !event.failedRepDetected, let head = RIREstimator().estimate(
            effort(speed: speed, loss: loss, reps: summary.repCount, travel: summary.repDisplacementMeters, event.effort),
            exerciseId: event.exerciseId, profile: profile
        ) else { return event }
        let rir = combined(head, event)
        event.estimatedRIR = rir.estimatedRIR
        event.rirConfidence = rir.confidence
        event.reachedFailure = rir.reachedFailure
        event.suggestedRPE = rir.confidence >= SetSnapshot.usableRIRConfidence
            ? rir.suggestedRPE : VelocityEstimator.suggestedRPE(forVelocityLoss: loss)
        return event
    }

    /// The set as it would look had each rep been a little slower than the one before. The summary only has the average and
    /// the loss, which is all that `RIREstimator` looks at. Signs of a grind come from the wrist when it has any.
    private static func effort(
        speed: Double, loss: Double, reps: Int, travel: Double?, _ wrist: SetEffortAnalysis?
    ) -> SetEffortAnalysis {
        let fresh = speed / (1 - loss / 200)
        let telemetry = (0 ..< reps).map { i in
            let velocity = fresh * (1 - loss / 100 * Double(i) / Double(max(1, reps - 1)))
            return RepTelemetry(
                concentricVelocity: velocity, concentricSeconds: (travel ?? 0.4) / max(velocity, 0.01)
            )
        }
        let head = SetEffortAnalyzer.summary(telemetry, isFixedHand: false, failedRepDetected: false)
        return SetEffortAnalysis(
            repTelemetry: telemetry, rep1Velocity: head.rep1Velocity, meanConcentricVelocity: speed,
            lastRepVelocity: head.lastRepVelocity, velocityLossPercent: loss,
            concentricDurationGrowthPercent: head.concentricDurationGrowthPercent,
            stickingPointMinRatio: wrist?.stickingPointMinRatio, peakTremorRatio: wrist?.peakTremorRatio,
            pauseGrowthPercent: wrist?.pauseGrowthPercent, grinderScore: wrist?.grinderScore ?? head.grinderScore,
            isLikelyIntentionalSlowTempo: wrist?.isLikelyIntentionalSlowTempo ?? false,
            isSlowdownGradual: wrist?.isSlowdownGradual ?? true, isFixedHand: false
        )
    }

    /// Two ways of looking at it that agree are worth more than either.
    private static func combined(_ head: RIREstimate, _ event: DetectedSetEvent) -> RIREstimate {
        guard let wrist = event.estimatedRIR, let certainty = event.rirConfidence, certainty > 0 else { return head }
        if event.reachedFailure || head.reachedFailure {
            return RIREstimate(
                estimatedRIR: 0, confidence: max(head.confidence, certainty), reachedFailure: true, basis: head.basis
            )
        }
        let weight = head.confidence * Tuning.headWeight
        let rir = (head.estimatedRIR * weight + wrist * certainty) / (weight + certainty)
        let agreement = 1 - min(1, abs(head.estimatedRIR - wrist) / 3)
        return RIREstimate(
            estimatedRIR: rir.rounded(digits: 1),
            confidence: min(0.95, max(head.confidence, certainty) + 0.2 * (agreement - 0.5)), basis: head.basis
        )
    }
}

private extension DetectedSetEvent {
    /// Puts the exercise first and those that are ruled out last.
    mutating func reorderCandidates(last isRuledOut: (String) -> Bool) {
        let others = candidateExerciseIds.filter { $0 != exerciseId }
        candidateExerciseIds = Array(
            ([exerciseId] + others.filter { !isRuledOut($0) } + others.filter(isRuledOut)).prefix(3)
        )
    }
}

// MARK: - History

/// The summaries of the last minutes.
///
/// A set is reported some seconds after its last rep. By then the head is still again and may look elsewhere, so the
/// newest summary would turn every pull-up into something that leaves the head where it is.
struct HeadphoneMotionHistory {
    /// Seconds. The longest set and the time until it is reported.
    private static let length = 320.0
    /// Each summary looks back 2.5 seconds. Before the first of these it describes how the lifter got into position, and
    /// after the second how they got out of it.
    private static let settled = 1.25
    private static let overlap = 0.6

    private var summaries: [HeadphoneMotionSummary] = []

    /// - Parameter summary: Nil forgets everything.
    mutating func append(_ summary: HeadphoneMotionSummary?) {
        guard let summary else {
            summaries = []
            return
        }
        // Later ones than this can only come from a clock that has been set back.
        summaries.removeAll {
            $0.timestamp >= summary.timestamp || summary.timestamp.timeIntervalSince($0.timestamp) > Self.length
        }
        summaries.append(summary)
    }

    /// What the head did during a set. Nil without headphones, or when they said nothing about it.
    func summary(from start: Date, to end: Date, now: Date) -> HeadphoneMotionSummary? {
        guard let latest = summaries.last, latest.isConnected,
              abs(now.timeIntervalSince(latest.timestamp)) <= HeadphoneMotionSummary.freshness else { return nil }
        let start = start.addingTimeInterval(Self.settled), end = end.addingTimeInterval(Self.overlap)
        let during = summaries.filter { $0.isConnected && $0.timestamp >= start && $0.timestamp <= end }
        // The tracker keeps the reps of a finished set for a while, and the last count is the complete one.
        let reps = latest.timestamp >= start && latest.repCount >= HeadphoneWristFusion.Tuning.leastReps ? latest : nil

        guard !during.isEmpty else {
            // Only the reps still describe the set.
            guard var reps, let travel = [reps.repDisplacementMeters, reps.verticalDisplacementMeters]
                .compactMap({ $0 }).first(where: { $0 >= HeadphoneWristFusion.Tuning.headStays }) else { return nil }
            reps.repDisplacementMeters = travel
            reps.headPosture = .unknown
            reps.isHeadTurnArtifact = false
            return reps
        }
        let steady = during.filter { !$0.isHeadTurnArtifact }
        let travel = MotionSignal.quantile((steady.isEmpty ? during : steady).map(\.verticalDisplacementMeters), 0.7)
        let postures = Dictionary(grouping: during, by: \.headPosture).mapValues(\.count)
        return HeadphoneMotionSummary(
            timestamp: latest.timestamp, isConnected: true,
            isMovingVertically: travel >= HeadphoneMotionTracker.Tuning.leastTravel, verticalDisplacementMeters: travel,
            meanConcentricVelocityMps: reps?.meanConcentricVelocityMps, velocityLossPercent: reps?.velocityLossPercent,
            headPosture: postures.max { ($0.value, $1.key.rawValue) < ($1.value, $0.key.rawValue) }?.key ?? .unknown,
            repCount: reps?.repCount ?? 0, isHeadTurnArtifact: steady.count * 2 < during.count,
            repDisplacementMeters: reps?.repDisplacementMeters
        )
    }
}
