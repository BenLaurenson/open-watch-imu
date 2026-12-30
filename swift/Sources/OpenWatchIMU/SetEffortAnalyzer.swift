import Foundation

/// What the wrist shows about how hard a set was. Every value is nil when it could not be measured.
public struct SetEffortAnalysis: Hashable, Sendable {
    /// One entry per rep that could be measured, in order.
    public let repTelemetry: [RepTelemetry]
    /// Mean lifting speed of the first, of all and of the last measured rep in metres per second. Nil when the hand
    /// holds the floor or a bar.
    public let rep1Velocity: Double?
    public let meanConcentricVelocity: Double?
    public let lastRepVelocity: Double?
    /// 0...100, from three reps on.
    public let velocityLossPercent: Double?
    /// How much longer the last lifts took than the fresh ones. 100 is twice as long. Measured on every exercise.
    public let concentricDurationGrowthPercent: Double?
    /// 0...100. How much slower the forearm turned in the last lifts than in the fresh ones.
    public let angularSpeedLossPercent: Double?
    /// The clearest sticking point of the last two reps. See `RepTelemetry.stickingPointRatio`.
    public let stickingPointMinRatio: Double?
    /// The strongest shaking of the last two reps compared with the first two.
    public let peakTremorRatio: Double?
    /// How much longer the lifter rested between the last reps than between the first ones.
    public let pauseGrowthPercent: Double?
    /// How much the last reps looked like a grind, 0...1.
    public let grinderScore: Double
    /// After the last whole rep another one was started, got stuck and went back down.
    public let failedRepDetected: Bool
    /// The first reps were slow and the last one was not slower, so the speed says nothing about effort.
    public let isLikelyIntentionalSlowTempo: Bool
    /// The reps before the last one were slower than the fresh ones as well. Fatigue builds up over several reps. When
    /// only the last one is slow, it was more likely disturbed than the last one possible. True when there are too few
    /// reps to tell.
    public let isSlowdownGradual: Bool
    /// The hand held the floor or a bar, so there is no lifting speed.
    public let isFixedHand: Bool

    public init(
        repTelemetry: [RepTelemetry] = [],
        rep1Velocity: Double? = nil,
        meanConcentricVelocity: Double? = nil,
        lastRepVelocity: Double? = nil,
        velocityLossPercent: Double? = nil,
        concentricDurationGrowthPercent: Double? = nil,
        angularSpeedLossPercent: Double? = nil,
        stickingPointMinRatio: Double? = nil,
        peakTremorRatio: Double? = nil,
        pauseGrowthPercent: Double? = nil,
        grinderScore: Double = 0,
        failedRepDetected: Bool = false,
        isLikelyIntentionalSlowTempo: Bool = false,
        isSlowdownGradual: Bool = true,
        isFixedHand: Bool = false
    ) {
        self.repTelemetry = repTelemetry
        self.rep1Velocity = rep1Velocity
        self.meanConcentricVelocity = meanConcentricVelocity
        self.lastRepVelocity = lastRepVelocity
        self.velocityLossPercent = velocityLossPercent
        self.concentricDurationGrowthPercent = concentricDurationGrowthPercent
        self.angularSpeedLossPercent = angularSpeedLossPercent
        self.stickingPointMinRatio = stickingPointMinRatio
        self.peakTremorRatio = peakTremorRatio
        self.pauseGrowthPercent = pauseGrowthPercent
        self.grinderScore = grinderScore
        self.failedRepDetected = failedRepDetected
        self.isLikelyIntentionalSlowTempo = isLikelyIntentionalSlowTempo
        self.isSlowdownGradual = isSlowdownGradual
        self.isFixedHand = isFixedHand
    }

    public static let clearStickingPoint = 0.45
    public static let clearTremor = 1.7

    /// The lift got stuck half way at the end of the set but not at the start. Some exercises slow down in the middle
    /// of every rep, and that is no sign of fatigue.
    public var hasNewStickingPoint: Bool {
        guard let last = stickingPointMinRatio, last < Self.clearStickingPoint, repTelemetry.count >= 3 else { return false }
        let fresh = repTelemetry.prefix(2).compactMap(\.stickingPointRatio)
        return !fresh.isEmpty && MotionSignal.mean(fresh) >= 0.6
    }

    /// Speed lost by the reps, or on lifts without one by the forearm.
    public var speedLossPercent: Double? { isFixedHand ? angularSpeedLossPercent : velocityLossPercent }
}

/// Measures each rep of a counted set and what fatigue did to it.
///
/// `RepCounter` says when the reps were. Here the path of the hand is split into its lifting and lowering halves. On
/// lifts that move the hand the path comes from the accelerometer. When the hand holds the floor or a bar the angle of
/// the forearm takes its place, because it turns with every rep.
///
/// Nothing here changes how sets are found or counted.
public struct SetEffortAnalyzer: Sendable {
    enum Tuning {
        /// Slower than the band that counts reps, because the last rep before failure can take four seconds.
        static let travelBand = [MotionSignal.Biquad.highPass(0.1), .lowPass(3)]
        static let turnBand = [MotionSignal.Biquad.highPass(0.05), .lowPass(2)]
        /// Seconds of silence before and after, for filters this slow to settle.
        static let padding = 12.0
        /// Motor units that fire together shake the hand at this pace.
        static let tremorBand = [
            MotionSignal.Biquad.highPass(6, rate: IMUSample.sampleRate),
            .lowPass(12, rate: IMUSample.sampleRate),
        ]
        /// Shaking that the sensor reports for a hand at rest, in g and rad/s. A fresh rep counts as at least this.
        static let steadyHand = (acceleration: 0.004, rotation: 0.012)

        /// Share of the usual range that a movement needs to count as going up or down.
        static let turningPoint = 0.35
        /// A lift is timed between 10% and 90% of its way, because the ends blend into the pauses. At the usual
        /// smooth pace that takes this share of the whole lift.
        static let edge = 0.1
        static let timedShare = 0.59
        /// Share of the fastest pace below which the weight stands still, and the parts of the way in which that is a
        /// pause and not a sticking point.
        static let standingStill = 0.15
        static let stillDown = 0.3
        static let nearlyUp = 0.8
        /// Metres and radians. Less is not a rep.
        static let leastTravel = 0.04
        static let leastTurn = 0.03

        /// How much a lift must speed up again for the slow moment before it to be a sticking point.
        static let secondWind = 1.2
        /// How much longer the reps before the last one take than fresh ones when the lifter gets tired.
        static let tired = 1.1
        /// A last lift this many times longer than the one before it, which was still quick, was the weight being put
        /// away. Only sets of at least this many reps can spare one.
        static let puttingAway = 1.8
        static let repsToSpare = 5
        /// Lifts longer than this at the start of a set are slow on purpose.
        static let slowOnPurpose = 3.0

        // A failed rep.
        /// Seconds after the last rep within which another one starts, and within which it is over.
        static let nextAttempt = 4.0
        static let attemptIsOver = 7.0
        /// Share of the usual lifting speed below which the weight stands still, and for how long, in seconds.
        static let stalled = 0.22
        static let leastStall = 1.0
        /// Share of the way up that a failed rep covers.
        static let partOfTheWay = 0.12 ... 0.75
        /// Share of the way down that comes before it. Putting the weight away does not begin like that and go up again.
        static let wayDown = 0.5
        /// How far it goes back down, as a share of how far it went up.
        static let givenUp = 0.4
        /// Shaking while the weight is stuck, compared with fresh reps, during at least 70% of the time.
        static let straining = 1.5
    }

    public init() {}

    /// Nil when no rep could be measured.
    /// - Parameters:
    ///   - samples: Must cover the reps, and to find a failed rep a few seconds more.
    ///   - fixedHand: How the arm was held, when the hand stayed on the floor or a bar.
    ///   - exerciseId: Decides which way the weight goes up, and whether the hand stays put when that is known.
    public func analyze(
        _ samples: [IMUSample],
        reps: [RepCounter.Rep],
        fixedHand: RepCounter.FixedHandPosture? = nil,
        exerciseId: String? = nil
    ) -> SetEffortAnalysis? {
        guard let first = reps.first, let last = reps.last else { return nil }
        let margin = Tuning.attemptIsOver + 1
        let samples = samples.filter { $0.isFinite && first.startedAt - margin ... last.endedAt + margin ~= $0.timestamp }
        guard Double(samples.count) >= IMUSample.sampleRate else { return nil }

        let motion = WristMotion(samples)
        func track(isFixedHand: Bool) -> LiftTrack? {
            LiftTrack(
                motion, samples: samples, reps: reps, isFixedHand: isFixedHand, posture: fixedHand,
                direction: .init(exerciseId: exerciseId)
            )
        }
        let staysPut = exerciseId.map { ExerciseBiomechanicalGroup(exerciseId: $0) == .fixedHandBodyweight }
            ?? (fixedHand != nil)
        // The name of the user's own exercise does not tell, so a hand that did not move after all decides.
        guard let track = track(isFixedHand: staysPut)
            ?? (fixedHand != nil && !staysPut ? track(isFixedHand: true) : nil) else { return nil }
        let tremor = Tremor(samples)
        let lifts = track.lifts(for: reps)
        guard !lifts.isEmpty else { return nil }

        let telemetry = Self.telemetry(of: lifts, on: track, tremor: tremor)
        let failed = Self.findsFailedRep(after: lifts, lastRep: last, on: track, tremor: tremor)
        return Self.summary(telemetry, isFixedHand: track.isFixedHand, failedRepDetected: failed)
    }

    // MARK: - Reps

    private static func telemetry(of lifts: [LiftTrack.Lift], on track: LiftTrack, tremor: Tremor) -> [RepTelemetry] {
        let shaking = lifts.map { tremor.level(from: track.time($0.up.lowerBound), to: track.time($0.up.upperBound)) }
        let fresh = lifts.count >= 3 ? Tremor.Level.fresh(shaking.prefix(2)) : nil
        return lifts.enumerated().map { i, lift in
            let speed = track.liftingSpeed(over: lift.up)
            var pause = 0.0
            if i > 0 {
                let between = track.time(lift.up.lowerBound) - track.time(lifts[i - 1].up.upperBound)
                pause = max(0, between - (track.lowering(between: lifts[i - 1], and: lift)?.seconds ?? 0))
            }
            return RepTelemetry(
                concentricVelocity: track.isFixedHand ? nil : positive(MotionSignal.mean(speed), digits: 3),
                peakAngularSpeed: positive(track.turning[lift.up].max() ?? 0, digits: 3),
                concentricSeconds: rounded(lift.seconds, digits: 2),
                eccentricSeconds: rounded(lift.loweringSeconds ?? 0, digits: 2),
                pauseBeforeSeconds: rounded(pause, digits: 2),
                stickingPointRatio: stickingPoint(speed).map { rounded($0, digits: 2) },
                tremorRatio: fresh.map { rounded(shaking[i].ratio(to: $0), digits: 2) }
            )
        }
    }

    private static func rounded(_ value: Double, digits: Int) -> Double {
        let scale = pow(10, Double(digits))
        return value.isFinite ? (value * scale).rounded() / scale : 0
    }

    private static func positive(_ value: Double, digits: Int) -> Double? {
        let value = rounded(value, digits: digits)
        return value > 0 ? value : nil
    }

    /// The slowest moment between two bursts of speed as a share of the faster one, or 1 when there is no second
    /// burst. A lift that only gets slower towards the end has no sticking point.
    static func stickingPoint(_ speed: [Double]) -> Double? {
        guard speed.count >= 8, let peak = speed.max(), peak > 0 else { return nil }
        // What is still to come, from every moment on.
        var later = [Double](repeating: 0, count: speed.count)
        for i in speed.indices.reversed().dropFirst() { later[i] = max(later[i + 1], speed[i + 1]) }
        var earlier = speed[0], lowest = 1.0
        for i in 1 ..< speed.count - 1 {
            let slow = max(0, speed[i])
            let second = min(earlier, later[i])
            if second >= peak * 0.2, second >= max(slow * Tuning.secondWind, slow + peak * 0.1) {
                lowest = min(lowest, slow / peak)
            }
            earlier = max(earlier, speed[i])
        }
        return lowest
    }

    // MARK: - The whole set

    /// - Parameter telemetry: Every measured rep. All of them are kept, even one that is left out of the comparison.
    static func summary(
        _ telemetry: [RepTelemetry], isFixedHand: Bool, failedRepDetected: Bool
    ) -> SetEffortAnalysis {
        let reps = isLastPuttingAway(telemetry) ? telemetry.dropLast() : telemetry
        let velocities = reps.compactMap(\.concentricVelocity)
        let durations = reps.map(\.concentricSeconds)
        let growth = change(durations, freshest: { $0.sorted().prefix(2) }).map { ($0 - 1) * 100 }
        let turnLoss = change(reps.compactMap(\.peakAngularSpeed), freshest: { $0.sorted().suffix(2) })
            .map { min(100, max(0, (1 - $0) * 100)) }
        let tail = reps.count >= 3 ? min(2, reps.count - 2) : reps.count
        let sticking = reps.suffix(tail).compactMap(\.stickingPointRatio).min()
        let tremor = reps.suffix(tail).compactMap(\.tremorRatio).max()
        let pauses = pauseGrowth(reps.dropFirst().map(\.pauseBeforeSeconds))
        let isSlowOnPurpose = reps.count >= 3 && durations.prefix(2).allSatisfy { $0 > Tuning.slowOnPurpose }
            && durations[durations.count - 1] < durations[0]
        let isStickingNew = SetEffortAnalysis(repTelemetry: reps, stickingPointMinRatio: sticking).hasNewStickingPoint

        return SetEffortAnalysis(
            repTelemetry: telemetry,
            rep1Velocity: reps.first?.concentricVelocity,
            meanConcentricVelocity: velocities.isEmpty ? nil : MotionSignal.mean(velocities),
            lastRepVelocity: reps.last?.concentricVelocity,
            velocityLossPercent: VelocityEstimator.velocityLoss(velocities),
            concentricDurationGrowthPercent: growth,
            angularSpeedLossPercent: turnLoss,
            stickingPointMinRatio: sticking,
            peakTremorRatio: tremor,
            pauseGrowthPercent: pauses,
            grinderScore: failedRepDetected ? 1 : grinderScore(
                sticking: sticking, isStickingNew: isStickingNew, tremor: tremor,
                growth: isSlowOnPurpose ? nil : growth, pauses: pauses
            ),
            failedRepDetected: failedRepDetected,
            isLikelyIntentionalSlowTempo: isSlowOnPurpose,
            isSlowdownGradual: isGradual(durations),
            isFixedHand: isFixedHand
        )
    }

    /// Mean length of the best two of the first three reps. The very first one is often held back.
    private static func freshSeconds(_ durations: [Double]) -> Double {
        MotionSignal.mean(durations.prefix(3).sorted().prefix(2))
    }

    private static func isGradual(_ durations: [Double]) -> Bool {
        guard durations.count >= 3 else { return true }
        return MotionSignal.mean(durations.dropLast().suffix(durations.count >= 5 ? 2 : 1))
            >= freshSeconds(Array(durations.dropLast())) * Tuning.tired
    }

    private static func isLastPuttingAway(_ reps: [RepTelemetry]) -> Bool {
        let durations = reps.map(\.concentricSeconds)
        guard durations.count >= Tuning.repsToSpare, let last = durations.last else { return false }
        let before = durations[durations.count - 2]
        return before < freshSeconds(durations) * Tuning.tired && last > before * Tuning.puttingAway
    }

    /// The end of a set divided by its start. The last rep counts twice as much as the one before it.
    /// - Parameter freshest: Picks the best two of the first three reps. The very first one is often held back.
    private static func change(_ values: [Double], freshest: ([Double]) -> ArraySlice<Double>) -> Double? {
        guard values.count >= 3, let last = values.last else { return nil }
        let start = MotionSignal.mean(freshest(Array(values.prefix(min(3, values.count - 1)))))
        guard start > 0 else { return nil }
        let end = values.count >= 4 ? (2 * last + values[values.count - 2]) / 3 : last
        return end / start
    }

    /// - Parameter pauses: Those before the second rep and every later one.
    private static func pauseGrowth(_ pauses: [Double]) -> Double? {
        guard pauses.count >= 3 else { return nil }
        let tail = pauses.count >= 4 ? 2 : 1
        let start = MotionSignal.mean(pauses.prefix(2)), end = MotionSignal.mean(pauses.suffix(tail))
        // Reps without a break between them would turn a blink into a growth of 1000%.
        return min(400, max(-100, (end - start) / max(start, 0.3) * 100))
    }

    /// Weighs the signs of a grind. What could not be measured is left out.
    static func grinderScore(
        sticking: Double?, isStickingNew: Bool, tremor: Double?, growth: Double?, pauses: Double?
    ) -> Double {
        func share(_ value: Double, _ low: Double, _ high: Double) -> Double {
            min(1, max(0, (value - low) / (high - low)))
        }
        let signs: [(value: Double, weight: Double)] = [
            growth.map { (share($0, 15, 80), 0.35) },
            sticking.map { (isStickingNew ? share(-$0, -0.65, -0.25) : 0, 0.3) },
            tremor.map { (share($0, 1.15, 2), 0.25) },
            pauses.map { (share($0, 30, 150), 0.1) },
        ].compactMap { $0 }
        let total = signs.reduce(0) { $0 + $1.weight }
        guard total > 0 else { return 0 }
        return signs.reduce(0) { $0 + $1.value * $1.weight } / total
    }

    // MARK: - Failed rep

    /// Looks for a rep that was started after the last whole one and not finished: the weight comes down as usual, goes
    /// up part of the way, stands still while the arm shakes, and comes down again.
    ///
    /// Putting a weight away has none of that order. The bar goes back without coming down first, or it comes down and
    /// stays there, and an arm without a load does not shake.
    private static func findsFailedRep(
        after lifts: [LiftTrack.Lift], lastRep: RepCounter.Rep, on track: LiftTrack, tremor: Tremor
    ) -> Bool {
        guard lifts.count >= 2 else { return false }
        let usual = MotionSignal.quantile(lifts.dropLast().map(\.travel), 0.5)
        let fast = MotionSignal.quantile(lifts.dropLast().map(\.peakSpeed), 0.5)
        guard usual > 0, fast > 0 else { return false }
        // The counter may have taken the failed rep for the last one.
        let isLastWhole = lifts[lifts.count - 1].travel >= usual * Tuning.partOfTheWay.upperBound
        let whole = isLastWhole ? lifts[lifts.count - 1] : lifts[lifts.count - 2]
        let calm = Tremor.Level.fresh(lifts.prefix(2).map {
            tremor.level(from: track.time($0.up.lowerBound), to: track.time($0.up.upperBound))
        }[...])

        let end = track.index(at: lastRep.endedAt + Tuning.attemptIsOver)
        let strokes = track.strokes(from: whole.up.upperBound, to: end, slowerThan: fast * Tuning.stalled)
        var lowered = 0.0
        var i = 0
        while i < strokes.count {
            guard strokes[i].travel > 0 else {
                lowered -= strokes[i].travel
                i += 1
                continue
            }
            // While the weight is stuck the lifter may push it a little further once or twice.
            var next = i, pushed = 0.0
            while next < strokes.count, strokes[next].travel > 0 {
                pushed += strokes[next].travel
                next += 1
            }
            let dropped = -strokes[next...].prefix { $0.travel < 0 }.reduce(0) { $0 + $1.travel }
            // Slow pushes hardly show in the speed, so a rep that was finished after all gives itself away by how far
            // the weight comes down.
            if lowered >= usual * Tuning.wayDown, Tuning.partOfTheWay ~= pushed / usual,
               pushed * Tuning.givenUp ... usual * Tuning.partOfTheWay.upperBound ~= dropped,
               track.time(strokes[i].range.lowerBound) <= lastRep.endedAt + Tuning.nextAttempt {
                let stuck = track.time(strokes[i].range.upperBound), over = track.time(strokes[next].range.lowerBound)
                if over - stuck >= Tuning.leastStall,
                   tremor.isSustained(from: stuck, to: over, above: Tuning.straining, comparedWith: calm) { return true }
            }
            lowered = 0
            i = next
        }
        return false
    }
}

// MARK: - Path of the lift

/// Where the weight is and how fast it moves, positive in the lifting direction. Metres when the hand moves, radians of
/// the forearm when it does not. At `MotionSignal.rate`.
private struct LiftTrack {
    struct Lift {
        /// The way up without the pauses at either end.
        let up: Range<Int>
        let seconds: Double
        let travel: Double
        let peakSpeed: Double
        /// The way down that belongs to this rep.
        var loweringSeconds: Double?
        /// Turning points below and above.
        let bottom: Int, top: Int
    }

    struct Stroke {
        let range: Range<Int>
        /// Positive when the weight went up.
        let travel: Double
    }

    let isFixedHand: Bool
    let timestamps: [Double]
    /// How fast the forearm turns, in rad/s. Never negative.
    let turning: [Double]
    private let speed: [Double]
    private let position: [Double]
    /// Along the axis, in metres per second squared. Nil when the hand stays put.
    private let acceleration: [Double]?
    private let usualTravel: Double
    private let cadence: Double

    init?(
        _ motion: WristMotion, samples: [IMUSample], reps: [RepCounter.Rep], isFixedHand: Bool,
        posture: RepCounter.FixedHandPosture?, direction: VelocityEstimator.ConcentricDirection
    ) {
        self.isFixedHand = isFixedHand
        timestamps = motion.timestamps
        guard let first = reps.first, let last = reps.last else { return nil }
        let gaps = zip(reps.dropFirst(), reps).map { $0.peakAt - $1.peakAt }
        cadence = gaps.isEmpty ? min(6, max(1, last.endedAt - first.startedAt)) : MotionSignal.quantile(gaps, 0.5)
        let core = motion.indices(from: first.startedAt, through: last.endedAt)
        guard core.count > 10 else { return nil }

        let turn = motion.rotation.map { MotionSignal.filterZeroPhase(
            $0, SetEffortAnalyzer.Tuning.turnBand, paddingSeconds: SetEffortAnalyzer.Tuning.padding
        ) }
        turning = motion.timestamps.indices.map { i in turn.reduce(0) { $0 + $1[i] * $1[i] }.squareRoot() }

        let marks = reps.map { rep in motion.timestamps.firstIndex { $0 >= rep.peakAt - 1e-6 } ?? motion.timestamps.count - 1 }
        func path(_ speed: [Double]) -> [Double] {
            Self.levelled(MotionSignal.cumulativeIntegral(speed, step: 1 / MotionSignal.rate), at: marks)
        }
        func span(_ path: [Double]) -> Double {
            MotionSignal.quantile(path[core], 0.92) - MotionSignal.quantile(path[core], 0.08)
        }
        func flipped(_ values: [Double]) -> [Double] { values.map { -$0 } }

        if isFixedHand {
            let axis = MotionSignal.principalAxis(turn, over: core)
            let rate = MotionSignal.project(turn, onto: axis)
            let angle = path(rate)
            let travel = span(angle)
            guard travel >= SetEffortAnalyzer.Tuning.leastTurn else { return nil }
            let window = Self.window(of: reps, cadence: cadence, in: motion, lead: 0.9, tail: 0.9)
            let restsLow = Self.restsLow(angle, over: window, travel: travel)
            let gravity = posture?.meanGravity ?? motion.meanGravity(over: core)
            // From a bar the arms pull away from where they hang. On the floor they push back to where they were straight.
            let isLiftPositive = (gravity.x < RepCounter.Tuning.hanging) == restsLow
            speed = isLiftPositive ? rate : flipped(rate)
            position = isLiftPositive ? angle : flipped(angle)
            acceleration = nil
            usualTravel = travel
        } else {
            let axis = LiftAxis(motion, samples: samples, range: core, direction: direction)
            let velocity = MotionSignal.filterZeroPhase(
                axis.acceleration, SetEffortAnalyzer.Tuning.travelBand, integrating: true,
                paddingSeconds: SetEffortAnalyzer.Tuning.padding
            )
            let way = path(velocity)
            let travel = span(way)
            guard travel >= SetEffortAnalyzer.Tuning.leastTravel else { return nil }
            var isReversed = false
            if axis.isAmbiguous {
                // A fresh lifter raises the weight faster than they lower it.
                func pace(_ way: [Double]) -> Double {
                    let legs = Self.risingLegs(way, over: core, least: travel * SetEffortAnalyzer.Tuning.turningPoint)
                    return MotionSignal.mean(legs.prefix(3).map { leg in
                        (way[leg.top] - way[leg.bottom]) / max(0.1, Self.timed(way, from: leg.bottom, to: leg.top).seconds)
                    })
                }
                isReversed = pace(flipped(way)) > pace(way)
            }
            speed = isReversed ? flipped(velocity) : velocity
            position = isReversed ? flipped(way) : way
            acceleration = isReversed ? flipped(axis.acceleration) : axis.acceleration
            usualTravel = travel
        }
    }

    /// Takes the drift out of a path. The counter marks the same moment of every rep, so the hand should be in about the
    /// same place at every mark.
    private static func levelled(_ way: [Double], at marks: [Int]) -> [Double] {
        guard let first = marks.first, let last = marks.last else { return way }
        // The marks are not exact, and the hand is fast when it passes them.
        let levels = marks.indices.map { i in
            let near = marks[max(0, i - 1) ... min(marks.count - 1, i + 1)]
            return MotionSignal.mean(near.map { way[$0] })
        }
        var segment = 0
        return way.enumerated().map { i, value in
            if i <= first { return value - levels[0] }
            if i >= last { return value - levels[levels.count - 1] }
            while segment < marks.count - 2, i >= marks[segment + 1] { segment += 1 }
            let share = Double(i - marks[segment]) / Double(max(1, marks[segment + 1] - marks[segment]))
            return value - levels[segment] - (levels[segment + 1] - levels[segment]) * share
        }
    }

    func time(_ index: Int) -> Double { timestamps[min(max(index, 0), timestamps.count - 1)] }

    func index(at time: Double) -> Int { timestamps.firstIndex { $0 >= time } ?? timestamps.count - 1 }

    // MARK: Splitting

    private static func window(
        of reps: [RepCounter.Rep], cadence: Double, in motion: WristMotion, lead: Double, tail: Double
    ) -> Range<Int> {
        motion.indices(
            from: (reps.first?.peakAt ?? 0) - cadence * lead, through: (reps.last?.peakAt ?? 0) + cadence * tail
        )
    }

    private static func risingLegs(
        _ way: [Double], over range: Range<Int>, least: Double
    ) -> [(bottom: Int, top: Int)] {
        let points = MotionSignal.turningPoints(way, over: range, least: least)
        return zip(points, points.dropFirst()).compactMap { $1.isTop ? ($0.index, $1.index) : nil }
    }

    /// How long the way between two turning points takes, and where it starts and ends without the pauses.
    ///
    /// Standing still near either end is a pause: at the bottom of a squat, or before the elbows lock. Standing still in
    /// between is a sticking point and belongs to the lift.
    private static func timed(_ way: [Double], from: Int, to: Int) -> (range: Range<Int>, seconds: Double) {
        let tuning = SetEffortAnalyzer.Tuning.self
        guard to > from + 1, way[to] != way[from] else { return (from ..< to + 1, 0) }
        let share = (from ... to).map { (way[$0] - way[from]) / (way[to] - way[from]) }
        let pace = share.indices.map { i in
            share[min(share.count - 1, i + 1)] - share[max(0, i - 1)]
        }
        let still = (pace.max() ?? 0) * tuning.standingStill
        let end = share.indices.first {
            share[$0] >= 1 - tuning.edge || (share[$0] >= tuning.nearlyUp && pace[$0] < still)
        } ?? share.count - 1
        let start = share[...end].indices.last {
            share[$0] <= tuning.edge || (share[$0] <= tuning.stillDown && pace[$0] < still)
        } ?? 0
        // The parts beyond the edges are too slow to time. A lift that sets off from a standstill has none.
        let timed = Double(end - start)
        let rest = timed * (1 / tuning.timedShare - 1) / 2
        let before = share[start] <= tuning.edge ? rest : 0, after = share[end] >= 1 - tuning.edge ? rest : 0
        let lower = max(0, start - Int(before.rounded())), upper = min(share.count - 1, end + Int(after.rounded()))
        return (from + lower ..< from + max(lower + 1, upper), (timed + before + after) / MotionSignal.rate)
    }

    /// Whether the forearm rests at the low end of its swing. It does so before the first rep and after the last one,
    /// and usually between them.
    private static func restsLow(_ angle: [Double], over window: Range<Int>, travel: Double) -> Bool {
        let points = MotionSignal.turningPoints(angle, over: window, least: travel * SetEffortAnalyzer.Tuning.turningPoint)
        var votes = 0.0
        if let first = points.first { votes += first.isTop ? -1 : 1 }
        if let last = points.last { votes += last.isTop ? -1 : 1 }
        let low = MotionSignal.quantile(angle[window], 0.05), high = MotionSignal.quantile(angle[window], 0.95)
        let near = (high - low) * 0.2
        let lowTime = angle[window].filter { $0 < low + near }.count
        let highTime = angle[window].filter { $0 > high - near }.count
        return votes + 1.5 * Double(lowTime - highTime) / Double(max(1, lowTime + highTime)) >= 0
    }

    /// The lifting half of each rep, for those that show one.
    func lifts(for reps: [RepCounter.Rep]) -> [Lift] {
        guard let last = reps.last, let first = reps.first else { return [] }
        let start = index(at: first.peakAt - cadence * 1.1)
        // The last rep can take far longer than the others.
        let end = max(start, index(at: max(last.peakAt + cadence * 1.1, last.endedAt + 3)))
        let legs = Self.risingLegs(
            position, over: start ..< end + 1, least: usualTravel * SetEffortAnalyzer.Tuning.turningPoint
        ).filter { leg in
            // While the set goes on, the newest lift may be only half done.
            leg.top < timestamps.count - Int(0.2 * MotionSignal.rate)
        }
        let chosen = matching(legs, to: reps)
        var lifts = chosen.map { leg -> Lift in
            let (range, seconds) = Self.timed(position, from: leg.bottom, to: leg.top)
            return Lift(
                up: range, seconds: seconds, travel: position[leg.top] - position[leg.bottom],
                peakSpeed: speed[range].max() ?? 0, bottom: leg.bottom, top: leg.top
            )
        }
        guard let opening = lifts.first else { return [] }
        // Presses and squats go down before they go up. Then the way down before the first lift is as long as the others.
        let before = MotionSignal.turningPoints(
            position, over: start ..< opening.bottom + 1, least: usualTravel * 0.6
        )
        let startsDown = zip(before, before.dropFirst()).contains { $0.isTop && !$1.isTop }
        for i in lifts.indices {
            let way: (from: Int, to: Int)?
            if startsDown {
                way = i > 0 ? (lifts[i - 1].top, lifts[i].bottom)
                    : before.last { $0.isTop }.map { ($0.index, opening.bottom) }
            } else {
                way = i < lifts.count - 1 ? (lifts[i].top, lifts[i + 1].bottom)
                    : lowest(after: lifts[i].top).map { (lifts[i].top, $0) }
            }
            if let way, way.to > way.from, position[way.from] - position[way.to] > usualTravel * 0.3 {
                lifts[i].loweringSeconds = Self.timed(position, from: way.from, to: way.to).seconds
            }
        }
        return lifts
    }

    private func lowest(after top: Int) -> Int? {
        let end = min(position.count, top + Int(cadence * 1.2 * MotionSignal.rate))
        return (top ..< end).min { position[$0] < position[$1] }
    }

    func lowering(between lift: Lift, and next: Lift) -> (range: Range<Int>, seconds: Double)? {
        guard next.bottom > lift.top, position[lift.top] > position[next.bottom] else { return nil }
        return Self.timed(position, from: lift.top, to: next.bottom)
    }

    /// The lifts that belong to the reps. Unracking the bar before and putting it away after them look like lifts too.
    private func matching(_ legs: [(bottom: Int, top: Int)], to reps: [RepCounter.Rep]) -> [(bottom: Int, top: Int)] {
        guard legs.count > reps.count else { return legs }
        let usual = MotionSignal.quantile(legs.map { position[$0.top] - position[$0.bottom] }, 0.5)
        func cost(_ offset: Int) -> Double {
            let chosen = legs[offset ..< offset + reps.count]
            // The counter marks the same moment of every rep, so the lifts keep the same distance from its marks.
            let distances = zip(chosen, reps).map { (time($0.bottom) + time($0.top)) / 2 - $1.peakAt }
            let typical = MotionSignal.quantile(distances, 0.5)
            let spread = distances.reduce(0) { $0 + min(1, abs($1 - typical) / cadence) }
            let misfits = chosen.reduce(0) { sum, leg in
                let size = (position[leg.top] - position[leg.bottom]) / max(usual, 1e-9)
                return sum + (size < 0.6 || size > 1.6 ? 0.5 : 0)
            }
            return spread + misfits + abs(typical) / cadence * 0.5
        }
        let best = (0 ... legs.count - reps.count).min { cost($0) < cost($1) } ?? 0
        return Array(legs[best ..< best + reps.count])
    }

    // MARK: Speed

    /// Lifting speed over the way up. The hand is still at both ends, which takes the drift out of the integral.
    func liftingSpeed(over range: Range<Int>) -> [Double] {
        guard let acceleration, range.count >= 4 else { return Array(speed[range]) }
        let raw = MotionSignal.cumulativeIntegral(Array(acceleration[range]), step: 1 / MotionSignal.rate)
        let drift = (raw.last ?? 0) / Double(raw.count - 1)
        return raw.enumerated().map { $1 - drift * Double($0) }
    }

    /// Stretches of clear movement in one direction, separated by moments in which the weight stands still.
    func strokes(from start: Int, to end: Int, slowerThan still: Double) -> [Stroke] {
        var strokes: [Stroke] = []
        var i = start
        while i <= end, i < speed.count {
            guard abs(speed[i]) >= still else { i += 1; continue }
            let sign: Double = speed[i] > 0 ? 1 : -1
            let first = i
            var travel = 0.0
            while i <= end, i < speed.count, speed[i] * sign >= still {
                travel += speed[i] / MotionSignal.rate
                i += 1
            }
            strokes.append(Stroke(range: first ..< i, travel: travel))
        }
        return strokes
    }
}

// MARK: - Tremor

/// Shaking of the hand between 6 and 12 Hz, at the full sensor rate.
private struct Tremor {
    struct Level {
        /// RMS in g and in rad/s.
        let acceleration, rotation: Double

        static func fresh(_ levels: ArraySlice<Level>) -> Level {
            let steady = SetEffortAnalyzer.Tuning.steadyHand
            return Level(
                acceleration: max(steady.acceleration, MotionSignal.mean(levels.map(\.acceleration))),
                rotation: max(steady.rotation, MotionSignal.mean(levels.map(\.rotation)))
            )
        }

        func ratio(to fresh: Level) -> Double {
            (acceleration / fresh.acceleration + rotation / fresh.rotation) / 2
        }
    }

    private let start: Double
    private let acceleration: [Double]
    private let rotation: [Double]

    init(_ samples: [IMUSample]) {
        start = samples.first?.timestamp ?? 0
        func power(_ value: (IMUSample) -> SIMD3<Float>) -> [Double] {
            let channels = (0 ..< 3).map { axis in
                MotionSignal.filterZeroPhase(
                    samples.map { Double(value($0)[axis]) }, SetEffortAnalyzer.Tuning.tremorBand, paddingSeconds: 1
                )
            }
            return samples.indices.map { i in channels.reduce(0) { $0 + $1[i] * $1[i] } }
        }
        acceleration = power(\.acceleration)
        rotation = power(\.rotationRate)
    }

    func level(from: Double, to: Double) -> Level {
        let count = acceleration.count
        let lower = min(count, max(0, Int((from - start) * IMUSample.sampleRate)))
        let upper = min(count, max(lower, Int((to - start) * IMUSample.sampleRate)))
        return Level(
            acceleration: MotionSignal.mean(acceleration[lower ..< upper]).squareRoot(),
            rotation: MotionSignal.mean(rotation[lower ..< upper]).squareRoot()
        )
    }

    /// Whether the shaking lasts. A bar that hits the rack rings for a moment.
    func isSustained(from: Double, to: Double, above ratio: Double, comparedWith fresh: Level) -> Bool {
        let step = 0.25
        let ratios = stride(from: from, through: to - step, by: step).map { level(from: $0, to: $0 + step).ratio(to: fresh) }
        return !ratios.isEmpty && MotionSignal.quantile(ratios, 0.3) >= ratio
    }
}
