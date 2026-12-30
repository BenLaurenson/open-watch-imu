import Foundation

/// A set on a leg machine that the watch could not see but the grip and the heart suggest. The user has to confirm it
/// and fill in the reps.
public struct AssistedMachineSetCandidate: Hashable, Identifiable, Sendable {
    public let id: UUID
    public let exerciseId: String
    public let startedAt: Date
    public let endedAt: Date
    public let durationSeconds: Double
    /// Beats per minute shortly before the set, the highest during it or right after, and the difference.
    public let baselineHR: Double
    public let peakHR: Double
    public let hrDeltaBpm: Double
    /// How hard the hands held on compared with rest, 0...1.
    public let gripTremorScore: Double
    /// 5...9. Heart rate and grip cannot tell whether another rep was possible, so it never claims failure.
    public let estimatedRPE: Int
    public let estimatedRIR: Double

    public init(
        id: UUID = UUID(), exerciseId: String, startedAt: Date, endedAt: Date, durationSeconds: Double,
        baselineHR: Double, peakHR: Double, hrDeltaBpm: Double, gripTremorScore: Double, estimatedRPE: Int,
        estimatedRIR: Double
    ) {
        self.id = id
        self.exerciseId = exerciseId
        self.startedAt = startedAt
        self.endedAt = endedAt
        self.durationSeconds = durationSeconds
        self.baselineHR = baselineHR
        self.peakHR = peakHR
        self.hrDeltaBpm = hrDeltaBpm
        self.gripTremorScore = gripTremorScore
        self.estimatedRPE = estimatedRPE
        self.estimatedRIR = estimatedRIR
    }
}

/// Finds sets on machines that leave the wrist still, such as leg curls, leg extensions and leg presses.
///
/// Three things have to come together. The hands hold on to the handles without moving, they hold on harder than at
/// rest, which shows as shaking at 6 to 12 Hz, and the heart rate climbs. Sitting still lacks the last two, and walking
/// the first.
///
/// It listens only while the routine expects an exercise that `MotionDetectionPipeline` does not detect. Feed samples
/// from one task, in order. Readings of the heart rate can come at any time, but not much later than they were taken.
public actor AssistedMachineDetector {
    enum Tuning {
        /// Samples per evaluation, half a second.
        static let hop = 25
        /// g. RMS of the acceleration above which the hands move.
        static let movement = 0.14
        /// How far the forearm may turn while the hands hold on, 12 degrees in radians.
        static let tilt = 12 * Double.pi / 180
        /// Seconds a set can last.
        static let duration = 12.0 ... 120.0
        /// Shaking compared with rest from which the hands grip hard.
        static let clench = 1.35
        /// Less shaking will do when the body rocks against the handles in time with the reps.
        static let brace = 1.15
        static let rocking = 1.5
        /// Seconds the grip can ease off in the middle of a set, and the share of the set in which it is tight.
        static let regrip = 3.0
        static let leastGrip = 0.6
        /// Evaluations in a row with movement that mean the hands let go. One jolt is the weight stack.
        static let jolts = 2
        /// Seconds of rest that tell how much the hands shake anyway, and how far back they may lie.
        static let restToKnow = 5.0
        static let restWindow = 180.0
        /// g. Shaking and rocking that count as rest at least, because sensors are never quite still.
        static let quietShaking = 0.002
        static let quietRocking = 0.003

        /// Beats per minute.
        static let surge = 12.0
        /// The rise that shows by the end of the set. Walking off right after it raises the heart rate too.
        static let surgeByTheEnd = 5.0
        /// Seconds before the set that show the resting heart rate, and further back when there is no reading.
        static let quietHeart = 90.0
        static let quietHeartAtMost = 600.0
        /// After the lifter lets go and breathes again the heart rate goes on rising for a while.
        static let rebound = 5.0 ... 15.0
        /// A reading takes some seconds to arrive.
        static let delivery = 3.0
    }

    /// Half a second of motion.
    private struct Moment {
        let time: Double
        let movement: Double
        let shaking: Double
        let rocking: Double
        let gravity: SIMD3<Double>
    }

    private struct Bout {
        let start: Double
        var lastGrip: Double
        var low: SIMD3<Double>
        var high: SIMD3<Double>
        var moments = 0
        var grips = 0
        var jolts = 0
        /// Shaking compared with rest.
        var ratios: [Double] = []
    }

    private struct Finished {
        let exerciseId: String
        let start: Double
        let end: Double
        let grip: Double
        let baselineHR: Double
    }

    /// The exercise it listens for. Nil while it does not.
    public private(set) var plannedExerciseId: String?
    public private(set) var isEnabled: Bool
    /// Seconds the hands have been holding on so far, for a live display. Nil while they do not.
    public var currentHoldSeconds: Double? { bout.map { $0.lastGrip - $0.start } }

    private let date: @Sendable (Double) -> Date

    private var pending: [IMUSample] = []
    private var lastTimestamp: Double?
    private var shakingFilter = TremorFilter()
    private var rockingFilter = RockingFilter()
    private var rest: [Moment] = []
    private var bout: Bout?
    private var finished: Finished?
    /// Oldest first.
    private var heartRates: [(time: Double, bpm: Double)] = []

    /// - Parameter date: Converts a sample timestamp to wall-clock time, as in `MotionDetectionPipeline`.
    public init(
        isEnabled: Bool = true,
        date: @escaping @Sendable (Double) -> Date = {
            Date(timeIntervalSinceNow: $0 - ProcessInfo.processInfo.systemUptime)
        }
    ) {
        self.isEnabled = isEnabled
        self.date = date
    }

    // MARK: - Settings

    /// Pass `AutoDetectionConfig.assistedMachineDetectionEnabled`.
    public func setEnabled(_ isEnabled: Bool) {
        self.isEnabled = isEnabled
        if !isEnabled { reset() }
    }

    /// Call when the routine or the position in it changes. Nil, cardio, stretches and exercises that the motion
    /// pipeline detects turn it off.
    public func setPlannedExercise(_ exercise: ExerciseInfo?) {
        let isWanted = exercise.map { $0.category == .strength && !$0.isAutoDetected } ?? false
        setPlannedExercise(id: isWanted ? exercise?.id : nil, isAutoDetected: false)
    }

    public func setPlannedExercise(id: String?, isAutoDetected: Bool) {
        let next = isAutoDetected ? nil : id
        guard next != plannedExerciseId else { return }
        plannedExerciseId = next
        bout = nil
        finished = nil
        if next == nil { forgetMotion() }
    }

    /// Drops everything about the set in progress. Heart rates are kept.
    public func reset() {
        bout = nil
        finished = nil
        forgetMotion()
    }

    private func forgetMotion() {
        pending = []
        lastTimestamp = nil
        rest = []
        shakingFilter = TremorFilter()
        rockingFilter = RockingFilter()
    }

    // MARK: - Streaming

    /// - Parameter samples: 50 Hz, oldest first.
    /// - Returns: The sets that turned out to be complete. Empty most of the time.
    public func process(_ samples: [IMUSample]) -> [AssistedMachineSetCandidate] {
        guard isEnabled, plannedExerciseId != nil else { return [] }
        var found: [AssistedMachineSetCandidate] = []
        for sample in samples where sample.isFinite {
            if let lastTimestamp {
                guard sample.timestamp > lastTimestamp else { continue }
                if sample.timestamp - lastTimestamp > 1 {
                    // The sensor stopped, for example while the workout was paused.
                    bout = nil
                    forgetMotion()
                }
            }
            lastTimestamp = sample.timestamp
            pending.append(sample)
            guard pending.count == Tuning.hop else { continue }
            let moment = moment(of: pending)
            pending.removeAll(keepingCapacity: true)
            advance(to: moment)
            if let candidate = confirmed(at: moment.time) { found.append(candidate) }
        }
        return found
    }

    /// - Returns: The set this reading confirms, if there is one.
    public func recordHeartRate(_ bpm: Double, at time: Date) -> AssistedMachineSetCandidate? {
        guard bpm.isFinite, bpm > 20, bpm < 260 else { return nil }
        let time = time.timeIntervalSinceReferenceDate
        heartRates.append((time, bpm))
        if heartRates.count > 1, heartRates[heartRates.count - 2].time > time { heartRates.sort { $0.time < $1.time } }
        if let newest = heartRates.last?.time {
            heartRates.removeAll { newest - $0.time > Tuning.quietHeartAtMost + Tuning.duration.upperBound }
        }
        return confirmed(at: max(time, lastTimestamp.map(clock) ?? time))
    }

    private func clock(_ timestamp: Double) -> Double { date(timestamp).timeIntervalSinceReferenceDate }

    private func moment(of samples: [IMUSample]) -> Moment {
        var movement = 0.0, shaking = 0.0, rocking = 0.0
        var gravity = SIMD3<Double>.zero
        for sample in samples {
            let acceleration = SIMD3<Double>(sample.acceleration)
            movement += acceleration.dot(acceleration)
            shaking += shakingFilter.power(of: sample)
            rocking += rockingFilter.power(of: acceleration)
            gravity += SIMD3<Double>(sample.gravity).normalized
        }
        let count = Double(samples.count)
        return Moment(
            time: clock(samples[samples.count - 1].timestamp), movement: (movement / count).squareRoot(),
            shaking: (shaking / count).squareRoot(), rocking: (rocking / count).squareRoot(), gravity: gravity / count
        )
    }

    // MARK: - Grip

    private func advance(to moment: Moment) {
        rest.removeAll { moment.time - $0.time > Tuning.restWindow }
        let isMoving = moment.movement >= Tuning.movement
        let usual = usualRest()
        let isGripping = usual.map { usual in
            moment.shaking >= usual.shaking * Tuning.clench
                || (moment.shaking >= usual.shaking * Tuning.brace && moment.rocking >= usual.rocking * Tuning.rocking)
        } ?? false

        guard var bout else {
            if isMoving { return }
            if isGripping {
                bout = Bout(
                    start: moment.time - Double(Tuning.hop) / IMUSample.sampleRate, lastGrip: moment.time,
                    low: moment.gravity, high: moment.gravity, moments: 1, grips: 1,
                    ratios: [moment.shaking / (usual?.shaking ?? 1)]
                )
            } else {
                rest.append(moment)
            }
            return
        }

        let low = pointwiseMin(bout.low, moment.gravity), high = pointwiseMax(bout.high, moment.gravity)
        // Gravity has length 1, so its change is the tilt in radians.
        if isMoving || (high - low).length > Tuning.tilt {
            bout.jolts += 1
            self.bout = bout
            if bout.jolts >= Tuning.jolts { finish(bout) }
            return
        }
        bout.jolts = 0
        bout.low = low
        bout.high = high
        bout.moments += 1
        if isGripping {
            bout.grips += 1
            bout.lastGrip = moment.time
            bout.ratios.append(moment.shaking / (usual?.shaking ?? 1))
        }
        self.bout = bout
        if moment.time - bout.lastGrip >= Tuning.regrip {
            finish(bout)
        } else if moment.time - bout.start > Tuning.duration.upperBound + Tuning.regrip {
            // Nobody grips that long. The hands rest on something that shakes, so that is what rest looks like here.
            self.bout = nil
            rest = [moment]
        }
    }

    /// How much the hands shake and rock when nothing goes on. Nil until there has been enough rest.
    private func usualRest() -> (shaking: Double, rocking: Double)? {
        guard Double(rest.count * Tuning.hop) >= Tuning.restToKnow * IMUSample.sampleRate else { return nil }
        return (
            max(Tuning.quietShaking, MotionSignal.quantile(rest.map(\.shaking), 0.5)),
            max(Tuning.quietRocking, MotionSignal.quantile(rest.map(\.rocking), 0.5))
        )
    }

    private func finish(_ bout: Bout) {
        self.bout = nil
        guard let exerciseId = plannedExerciseId, Tuning.duration ~= bout.lastGrip - bout.start,
              Double(bout.grips) >= Double(bout.moments) * Tuning.leastGrip,
              let baseline = restingHeartRate(before: bout.start) else { return }
        // The hardest quarter of the set says more than its start.
        let grip = MotionSignal.quantile(bout.ratios, 0.75)
        finished = Finished(
            exerciseId: exerciseId, start: bout.start, end: bout.lastGrip, grip: grip, baselineHR: baseline
        )
    }

    // MARK: - Heart

    private func heartRates(from start: Double, to end: Double) -> [Double] {
        heartRates.filter { start ... end ~= $0.time }.map(\.bpm)
    }

    /// The quiet end of what the heart did before the set. After an earlier set it may still be on its way down.
    private func restingHeartRate(before start: Double) -> Double? {
        let recent = heartRates(from: start - Tuning.quietHeart, to: start + Tuning.delivery)
        if !recent.isEmpty { return MotionSignal.quantile(recent, 0.25) }
        let earlier = heartRates(from: start - Tuning.quietHeartAtMost, to: start)
        return earlier.isEmpty ? nil : MotionSignal.quantile(earlier, 0.25)
    }

    /// The finished set, once the heart rate shows that it was one. Forgets it when that does not happen in time.
    private func confirmed(at now: Double) -> AssistedMachineSetCandidate? {
        guard let set = finished else { return nil }
        if now > set.end + Tuning.rebound.upperBound + Tuning.delivery {
            finished = nil
        }
        // At first the heart rate still rises, and its peak says how hard the set was.
        guard now >= set.end + Tuning.rebound.lowerBound,
              let peak = heartRates(from: set.start, to: set.end + Tuning.rebound.upperBound).max(),
              let byTheEnd = heartRates(from: set.start, to: set.end + Tuning.rebound.lowerBound).max(),
              peak - set.baselineHR >= Tuning.surge, byTheEnd - set.baselineHR >= Tuning.surgeByTheEnd
        else { return nil }
        let isStillRising = heartRates.last.map { $0.bpm >= peak } ?? false
        guard !isStillRising || now >= set.end + Tuning.rebound.upperBound else { return nil }
        finished = nil
        return candidate(set, peak: peak)
    }

    private func candidate(_ set: Finished, peak: Double) -> AssistedMachineSetCandidate {
        func share(_ value: Double, _ low: Double, _ high: Double) -> Double {
            min(1, max(0, (value - low) / (high - low)))
        }
        let delta = peak - set.baselineHR
        let seconds = set.end - set.start
        let effort = 0.5 * share(delta, Tuning.surge, 45) + 0.3 * share(set.grip, Tuning.clench, 3)
            + 0.2 * share(seconds, Tuning.duration.lowerBound, 50)
        let rpe = min(9, max(5, Int((5.5 + 4 * effort).rounded())))
        return AssistedMachineSetCandidate(
            exerciseId: set.exerciseId,
            startedAt: Date(timeIntervalSinceReferenceDate: set.start),
            endedAt: Date(timeIntervalSinceReferenceDate: set.end),
            durationSeconds: seconds, baselineHR: set.baselineHR, peakHR: peak, hrDeltaBpm: delta,
            gripTremorScore: share(set.grip, 1, 3), estimatedRPE: rpe, estimatedRIR: Double(10 - rpe)
        )
    }
}

// MARK: - Filters

/// A biquad that keeps its state from one sample to the next.
private struct RunningBiquad {
    let filter: MotionSignal.Biquad
    private var z1 = SIMD3<Double>.zero
    private var z2 = SIMD3<Double>.zero

    init(_ filter: MotionSignal.Biquad) { self.filter = filter }

    mutating func next(_ input: SIMD3<Double>) -> SIMD3<Double> {
        let output = filter.b0 * input + z1
        z1 = filter.b1 * input - filter.a1 * output + z2
        z2 = filter.b2 * input - filter.a2 * output
        return output
    }
}

/// Shaking at 6 to 12 Hz.
private struct TremorFilter {
    /// Metres from the wrist to the axis it shakes around, times the pace. Turns rad/s into about the same g.
    private static let reach = 0.15
    private var acceleration = [
        RunningBiquad(.highPass(6, rate: IMUSample.sampleRate)), RunningBiquad(.lowPass(12, rate: IMUSample.sampleRate)),
    ]
    private var rotation = [
        RunningBiquad(.highPass(6, rate: IMUSample.sampleRate)), RunningBiquad(.lowPass(12, rate: IMUSample.sampleRate)),
    ]

    mutating func power(of sample: IMUSample) -> Double {
        var a = SIMD3<Double>(sample.acceleration), w = SIMD3<Double>(sample.rotationRate) * Self.reach
        for i in acceleration.indices {
            a = acceleration[i].next(a)
            w = rotation[i].next(w)
        }
        return a.dot(a) + w.dot(w)
    }
}

/// Slow rocking of the body, at the pace of reps.
private struct RockingFilter {
    private var low = RunningBiquad(.lowPass(2, rate: IMUSample.sampleRate))

    mutating func power(of acceleration: SIMD3<Double>) -> Double {
        let slow = low.next(acceleration)
        return slow.dot(slow)
    }
}
