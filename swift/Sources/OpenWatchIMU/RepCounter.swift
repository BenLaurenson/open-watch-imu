import Foundation

/// Counts repetitions of any exercise from wrist motion, without knowing which exercise it is.
///
/// Acceleration can peak twice per rep (once at each end of the movement), so the counter works on velocity,
/// which has one peak per direction. The six linear and angular velocity channels are band-passed to
/// 0.2...2.5 Hz and projected onto the axis that carries most of the motion. Autocorrelation gives the
/// cadence, and the cadence sets how far apart peaks must be.
///
/// In push-ups, pull-ups and dips the hand holds the floor or a bar, so it has no speed to count. The forearm
/// still rocks over the hand, and gravity shows that tilt without drift. A second pass counts those swings when
/// the hand stays put.
public struct RepCounter: Hashable, Sendable {
    public struct Rep: Hashable, Sendable {
        /// Sample timestamps in seconds.
        public let startedAt: Double
        /// When the wrist moved fastest.
        public let peakAt: Double
        public let endedAt: Double
    }

    public struct Analysis: Hashable, Sendable {
        /// Every rep found, even when there are fewer than the minimum.
        public let reps: [Rep]
        public let secondsPerRep: Double?
        /// How regularly the motion repeats, 0...1. Zero for fewer than two reps.
        public let periodicity: Double
        /// Set when the reps were counted from the tilt of the forearm over a hand that stayed put.
        public let fixedHand: FixedHandPosture?

        /// How alike neighbouring reps are on every channel, -1...1.
        let consistency: Double
        /// `RepSequence.quality`, to compare two ways of counting.
        let quality: Double
        /// How well the motion still matches itself after half of the reps, 0...1. Zero when the hand moves about.
        fileprivate(set) var coherence: Double

        init(
            reps: [Rep], secondsPerRep: Double?, periodicity: Double, consistency: Double = 0,
            quality: Double = -.infinity, coherence: Double = 0, fixedHand: FixedHandPosture? = nil
        ) {
            self.quality = quality
            self.coherence = coherence
            self.reps = reps
            self.secondsPerRep = secondsPerRep
            self.periodicity = periodicity
            self.consistency = consistency
            self.fixedHand = fixedHand
        }

        static let empty = Analysis(reps: [], secondsPerRep: nil, periodicity: 0)

        /// A hand on a bar whose arm moves as it does in a pull-up and not in a swing: only to one side of where it
        /// hung still, or more slowly than any body swings.
        var isPull: Bool {
            guard let fixedHand, fixedHand.isHanging, let secondsPerRep else { return false }
            return fixedHand.isOneSided ?? (secondsPerRep > Tuning.slowerThanSwings)
        }
    }

    /// How the arm is held while the hand grips the floor or a bar.
    public struct FixedHandPosture: Hashable, Sendable {
        /// Average direction of gravity in the wrist frame. `x` is near 1 when the hand is below the elbow, as in
        /// a push-up, and near -1 when it is above, as in a pull-up.
        public let meanGravity: SIMD3<Double>
        /// RMS speed of the wrist in metres per second.
        public let linearSpeed: Double
        /// How far the forearm rocks from one end of a rep to the other, in radians.
        public let tiltSpan: Double
        /// Whether the forearm leaves the angle it was held still at to one side only. Every rep starts and ends with
        /// straight arms, while a body that swings passes the spot where it hung still in both directions. Nil when
        /// the arm was never still, or does not hang.
        let isOneSided: Bool?

        init(meanGravity: SIMD3<Double>, linearSpeed: Double, tiltSpan: Double, isOneSided: Bool? = nil) {
            self.meanGravity = meanGravity
            self.linearSpeed = linearSpeed
            self.tiltSpan = tiltSpan
            self.isOneSided = isOneSided
        }

        /// The hand is above the elbow, as on a pull-up bar.
        var isHanging: Bool { meanGravity.x < RepCounter.Tuning.hanging }
    }

    public static let minimumRepRange = 1 ... 8

    /// Whether `analysis` could just as well be a body that swings from a bar without pulling itself up.
    ///
    /// Swinging tilts the forearm by a few degrees, like a strict pull-up, and the model often takes it for one.
    /// But a hanging body has a period of its own, between 1.8 and 3.1 s, and keeps it. Several swings later it is
    /// still in step with itself. Nobody lifts like that: every rep takes a little longer or shorter than the last,
    /// and the differences add up. A lifter who hung still before the first rep gives themselves away even sooner.
    /// - Parameter activity: What the model makes of it. A swing with something else mixed in is left to the model.
    static func isSwinging(_ analysis: Analysis, activity: Double) -> Bool {
        guard let posture = analysis.fixedHand, posture.isHanging, posture.isOneSided != true,
              posture.tiltSpan < Tuning.widestSwing, let period = analysis.secondsPerRep, Tuning.pendulum ~= period
        else { return false }
        return activity < Tuning.likelyPull
            || analysis.coherence > Tuning.pendulumCoherence(reps: analysis.reps.count)
    }

    /// Sets with fewer reps are ignored. Always within `minimumRepRange`.
    public let minimumReps: Int
    /// Rejects the rhythm of pushing wheel rims, the way walking is rejected for everyone.
    public let isWheelchairMode: Bool

    public init(minimumReps: Int = AutoDetectionConfig().minimumRepThreshold, isWheelchairMode: Bool = false) {
        self.minimumReps = min(max(minimumReps, Self.minimumRepRange.lowerBound), Self.minimumRepRange.upperBound)
        self.isWheelchairMode = isWheelchairMode
    }

    /// Reps in `samples`, or 0 when there are fewer than `minimumReps`.
    public func count(_ samples: [IMUSample]) -> Int {
        let reps = analyze(samples).reps.count
        return reps >= minimumReps ? reps : 0
    }

    public func analyze(_ samples: [IMUSample]) -> Analysis { analyze(samples, evidence: nil) }

    /// - Parameter evidence: What the model made of the same motion. It tells reps from the movements around them.
    func analyze(_ samples: [IMUSample], evidence: LiftingEvidence?) -> Analysis {
        guard Double(samples.count) >= IMUSample.sampleRate else { return .empty }
        let motion = WristMotion(samples)
        let travel = analyzeTravel(motion, evidence)
        guard let rocking = analyzeFixedHand(motion, evidence) else { return travel }
        // Tilt has one peak per rep where a slow hand gives a mixture of reps and wobble, so with the hand in
        // place it is trusted unless the usual count is clearly the more regular one.
        guard travel.reps.count >= minimumReps, travel.quality > rocking.quality + lead(of: rocking, over: travel),
              !Self.isElsewhere(travel, than: rocking, evidence)
        else { return rocking }
        return Analysis(
            reps: travel.reps, secondsPerRep: travel.secondsPerRep, periodicity: travel.periodicity,
            consistency: travel.consistency, quality: travel.quality, coherence: rocking.coherence,
            fixedHand: rocking.fixedHand
        )
    }

    /// `analysis` with the reps right before and after it that were left out.
    /// - Parameters:
    ///   - samples: The whole recording, which may reach beyond what was counted.
    ///   - isOver: The set has ended, so what was no rep at either end can go.
    func completed(
        _ analysis: Analysis, in samples: [IMUSample], evidence: LiftingEvidence?, isOver: Bool
    ) -> Analysis {
        let motion = WristMotion(samples)
        let counted = analysis.reps.compactMap { rep in motion.timestamps.firstIndex { $0 >= rep.peakAt - 1e-6 } }
        guard let ends = RepEnds(
            motion, peaks: counted, evidence: evidence, fixedHand: analysis.fixedHand
        ) else { return analysis }
        let peaks = ends.completed(isOver ? ends.trimmed(counted) : counted, outOf: counted)
        guard peaks != counted else { return analysis }
        return Analysis(
            reps: Self.reps(
                at: peaks, active: motion.timestamps.indices, cadence: analysis.secondsPerRep, motion: motion
            ),
            secondsPerRep: analysis.secondsPerRep, periodicity: analysis.periodicity,
            consistency: analysis.consistency, quality: analysis.quality, coherence: analysis.coherence,
            fixedHand: analysis.fixedHand
        )
    }

    /// Whether `travel` counted another movement than the lifting, such as the steps away from the bar.
    private static func isElsewhere(
        _ travel: Analysis, than rocking: Analysis, _ evidence: LiftingEvidence?
    ) -> Bool {
        guard let evidence, let first = travel.reps.first, let last = travel.reps.last,
              let start = rocking.reps.first, let end = rocking.reps.last else { return false }
        return evidence.mean(from: first.startedAt, to: last.endedAt)
            < evidence.mean(from: start.startedAt, to: end.endedAt) * Tuning.leastShareOfActivity
    }

    /// How much more trustworthy `travel` has to be. When both find the same pace but one follows it for longer,
    /// for example because the lifter moved a hand in the middle of the set, the longer one has the advantage.
    private func lead(of rocking: Analysis, over travel: Analysis) -> Double {
        guard let a = rocking.secondsPerRep, let b = travel.secondsPerRep, abs(a - b) < a * 0.2 else {
            return Tuning.travelLead
        }
        let share = Double(rocking.reps.count) / Double(travel.reps.count)
        return share < 0.85 ? -Tuning.longerLead : share > 1 / 0.85 ? Tuning.longerLead : Tuning.travelLead
    }

    /// Counts reps from the speed of the wrist and the angle of the forearm, for lifts that move the hand.
    private func analyzeTravel(_ motion: WristMotion, _ evidence: LiftingEvidence?) -> Analysis {
        guard let active = motion.activeRange else { return .empty }
        let duration = Double(active.count) / MotionSignal.rate
        let longestPeriod = min(Tuning.longestRep, duration * 0.7)

        let axis = motion.principalAxis(over: active)
        let speed = Array(MotionSignal.project(motion.velocity, onto: axis)[active])
        let swing = longestPeriod > Tuning.shortestRep
            ? MotionSignal.rhythm(of: speed[...], lagRange: Tuning.shortestRep ... longestPeriod) : nil
        // The model takes skipping for lunges and is sure of it, so this does not depend on what it says.
        guard !motion.isHopping(over: active, armSwing: swing),
              evidence?.isNamed == true || !isLocomotion(motion, active: active, rhythm: swing)
        else { return .empty }

        // Speed and tilt are both close to 1 in a full rep, in metres per second and in radians.
        let tilt = motion.tilt(over: active)
        let frames = MotionSignal.Frames(WristMotion.limited(motion.velocity.map { Array($0[active]) } + tilt))
        let period = longestPeriod > Tuning.shortestRep
            ? MotionSignal.rhythm(
                of: frames, lagRange: Tuning.shortestRep ... longestPeriod, closeness: Tuning.closeness
            ).flatMap { $0.strength >= Tuning.reliableRhythm ? $0.period : nil }
            : nil
        let context = RepSequence.Context(
            frames: frames, gravity: Array(motion.gravity[active]),
            activity: evidence.map { evidence in
                { evidence.activity(at: motion.timestamps[active.lowerBound + $0]) }
            }
        )
        var views = [(signal: speed, floor: Tuning.slowestPeak, level: [Double]?.none)]
        let leanAxis = MotionSignal.principalAxis(WristMotion.limited(tilt), over: 0 ..< active.count)
        let lean = MotionSignal.project(tilt, onto: leanAxis)
        if MotionSignal.rms(lean) >= Tuning.smallestLean / 2 {
            views.append((lean, Tuning.smallestLean, motion.gravity(over: active, along: leanAxis)))
        }
        // Without a period the peaks speak for themselves, which works better when the pace changes during the set.
        let periods = period == nil ? [nil] : [period, nil]
        let sequences = views.flatMap { view in
            Self.sequences(in: view.signal, periods: periods, floor: view.floor, level: view.level, context: context)
                .map { (signal: view.signal, sequence: $0) }
        }.filter { !$0.sequence.peaks.isEmpty }
        guard let best = Self.consensus(sequences.map(\.sequence)).map({ sequences[$0] }) else { return .empty }

        let peaks = best.sequence.peaks
        let cadence = RepSequence.typicalGap(peaks).map { $0 / MotionSignal.rate } ?? period
        return Analysis(
            reps: Self.reps(
                at: peaks.map { $0.index + active.lowerBound }, active: active, cadence: cadence, motion: motion
            ),
            secondsPerRep: cadence,
            periodicity: peaks.count > 1
                ? max(best.sequence.regularity, MotionSignal.repetition(of: best.signal, period: cadence ?? 0)) : 0,
            consistency: best.sequence.consistency, quality: best.sequence.quality
        )
    }

    /// Reps in the direction of `signal` that shows them more clearly, for each period.
    private static func sequences(
        in signal: [Double], periods: [Double?], floor: Double, level: [Double]? = nil, context: RepSequence.Context
    ) -> [RepSequence] {
        zip(
            RepSequence.sequences(in: signal, periods: periods, floor: floor, level: level, context: context),
            RepSequence.sequences(
                in: signal.map { -$0 }, periods: periods, floor: floor, level: level?.map { -$0 }, context: context
            )
        ).map(RepSequence.better)
    }

    /// Index of the best sequence among those whose count most views support.
    private static func consensus(_ sequences: [RepSequence]) -> Int? {
        func support(_ count: Int) -> Double {
            sequences.reduce(0) { sum, other in
                let difference = abs(other.peaks.count - count)
                return sum + (difference == 0 ? 1 : difference == 1 ? 0.5 : 0) * max(0.05, 1 + other.quality)
            }
        }
        return sequences.map { (support($0.peaks.count), $0.quality) }.enumerated()
            .max { $0.element < $1.element }?.offset
    }

    /// Counts reps from the tilt of the forearm, for lifts where the hand holds the floor or a bar.
    /// - Returns: Nil unless the hand stays put while the forearm rocks at a steady pace.
    private func analyzeFixedHand(_ motion: WristMotion, _ evidence: LiftingEvidence?) -> Analysis? {
        guard let rocking = FixedHandMotion(motion, evidence: evidence) else { return nil }
        let counts = zip(rocking.views, [rocking.level, nil]).compactMap {
            countRocking($0, level: $1, of: rocking, in: motion, evidence)
        }
        // The rhythm alone is often a tie.
        var best = counts.max { $0.periodicity + $0.quality < $1.periodicity + $1.quality }
        // Unsteadiness shows more in one view than in the other. The movement is as even as the better one says.
        best?.coherence = counts.map(\.coherence).max() ?? 0
        // Tilts this small are either a pull-up or a swinging body, which cannot be told apart by the angle.
        if rocking.mayBeSwing, best?.isPull == false { return nil }
        return best
    }

    private func countRocking(
        _ signal: [Double], level: [Double]?, of rocking: FixedHandMotion, in motion: WristMotion,
        _ evidence: LiftingEvidence?
    ) -> Analysis? {
        let active = rocking.range
        // Only a model that is sure of itself tells a very slow pull-up from someone who shifts about.
        let longestRep = evidence?.isNamed == true ? Tuning.slowestFixedHandRep : Tuning.fixedHandRep.upperBound
        let longestPeriod = min(longestRep, Double(active.count) / MotionSignal.rate * 0.7)
        guard longestPeriod > Tuning.fixedHandRep.lowerBound,
              let rhythm = MotionSignal.rhythm(
                  of: signal[...], lagRange: Tuning.fixedHandRep.lowerBound ... longestPeriod,
                  closeness: Tuning.tiltCloseness
              ),
              evidence?.isNamed == true || !isLocomotion(motion, active: active, rhythm: rhythm)
        else { return nil }

        let context = RepSequence.Context(
            frames: rocking.frames, gravity: Array(motion.gravity[active]),
            activity: evidence.map { evidence in
                { evidence.activity(at: motion.timestamps[active.lowerBound + $0]) }
            },
            isSymmetric: true
        )
        let isFaint = rocking.posture.tiltSpan < Tuning.smallestTilt
        let sequences = Self.sequences(
            in: signal, periods: [rhythm.period, nil], floor: rocking.leastTilt / 3, level: level, context: context
        )
        guard let sequence = Self.consensus(sequences).map({ sequences[$0] }),
              let cadence = RepSequence.typicalGap(sequence.peaks).map({ $0 / MotionSignal.rate })
        else { return nil }
        let strength = max(MotionSignal.repetition(of: signal, period: cadence), sequence.regularity)
        guard Tuning.fixedHandRep.lowerBound ... longestRep ~= cadence,
              strength >= (isFaint ? Tuning.faintRhythm : Tuning.fixedHandRhythm(reps: sequence.peaks.count))
        else { return nil }
        return Analysis(
            reps: Self.reps(
                at: sequence.peaks.map { $0.index + active.lowerBound }, active: active, cadence: cadence,
                motion: motion
            ),
            secondsPerRep: cadence,
            periodicity: strength,
            consistency: sequence.consistency, quality: sequence.quality,
            coherence: Self.coherence(of: signal, at: sequence.peaks), fixedHand: rocking.posture
        )
    }

    /// Correlation of the signal with itself, moved by about half of the reps.
    private static func coherence(of signal: [Double], at peaks: [MotionSignal.Peak]) -> Double {
        guard let first = peaks.first, let last = peaks.last, peaks.count > 1 else { return 0 }
        let gap = Double(last.index - first.index) / Double(peaks.count - 1)
        let lags = gap * (Double(peaks.count / 2) - 0.25) ... gap * (Double(peaks.count / 2) + 0.25)
        let correlation = MotionSignal.autocorrelation(
            signal[first.index ... last.index], maximumLag: Int(lags.upperBound)
        )
        let start = Int(lags.lowerBound)
        return start < correlation.count ? min(1, max(0, correlation[start...].max() ?? 0)) : 0
    }

    // MARK: - Peaks

    enum Tuning {
        static let shortestRep = 0.6
        static let longestRep = 10.0
        /// Nobody does a push-up faster than this. Quicker rocking is typing, shaking or a tremor.
        static let fixedHandRep = 0.8 ... 6.0
        /// Radians from one end of a rep to the other, about 6 degrees.
        static let smallestTilt = 0.1
        /// About 3.2 degrees. Small swings like that are also how a body sways on a bar, so they count only when
        /// the model is sure of the exercise and the reps are clearly alike.
        static let faintestTilt = 0.055
        static let faintRhythm = 0.6
        /// Average activity between which the smallest tilt that counts goes from the first to the second.
        static let certain = 0.5 ... 0.8
        /// The same for a hand that holds a bar, unless the arm rests in the middle of the swing.
        static let certainOfPull = 0.1 ... 0.3
        static let slowestFixedHandRep = 8.0
        /// Gravity along the forearm with the hand above the elbow.
        static let hanging = -0.65
        /// About 9 degrees from end to end.
        static let widestSwing = 0.16
        /// Seconds. A body hanging from its hands swings like a rod of about its own length.
        static let pendulum = 1.8 ... 3.1
        /// Three swings that are not quite even can seem to take longer than one does, but not longer than this.
        static let slowerThanSwings = 3.6
        /// Above this only a pendulum keeps in step. A person has little time to fall out of it in three or four reps.
        /// Of 100 real sets of push-ups and dips the best reached 0.96, and of 60 simulated pendulums the worst 0.99.
        static func pendulumCoherence(reps: Int) -> Double { reps < 5 ? 0.993 : reps < 8 ? 0.98 : 0.965 }
        static let likelyPull = 0.7
        /// How much more regular the speed of the hand must be to overrule the tilt of the forearm.
        static let travelLead = 0.1
        static let longerLead = 0.3
        /// Activity during one way of counting, compared with the other, below which it counts something else.
        static let leastShareOfActivity = 0.5
        /// The forearm can swing back a little at the bottom of a rep, which gives a tall and a short bump. Asking
        /// for a closer match than usual finds the period at which both bumps line up.
        static let tiltCloseness = 0.8
        /// Below this autocorrelation the cadence is a guess, so only the default spacing applies.
        static let reliableRhythm = 0.25
        /// Metres per second. Slower peaks are posture shifts and sensor noise.
        static let slowestPeak = 0.08
        /// Radians. Smaller swings of the forearm say little about lifts that move the hand.
        static let smallestLean = 0.06
        /// How close to the best match a shorter period has to come. Compared on every channel, half a rep hardly
        /// resembles the other half.
        static let closeness = 0.7

        /// Autocorrelation that a small tilt needs before it counts as reps. A short set looks regular by chance
        /// more often, so it has to be clearer.
        static func fixedHandRhythm(reps: Int) -> Double {
            switch reps {
            case ..<2: .infinity
            case 2: 0.6
            case 3 ..< 5: 0.48
            default: 0.38
            }
        }
    }

    private static func reps(
        at peaks: [Int], active: Range<Int>, cadence: Double?, motion: WristMotion
    ) -> [Rep] {
        let half = Int((cadence ?? 2) / 2 * MotionSignal.rate)
        return peaks.indices.map { i in
            let start = i > 0 ? (peaks[i - 1] + peaks[i]) / 2 : max(active.lowerBound, peaks[i] - half)
            let end = i < peaks.count - 1
                ? (peaks[i] + peaks[i + 1]) / 2
                : min(active.upperBound - 1, peaks[i] + half)
            return Rep(
                startedAt: motion.timestamps[start],
                peakAt: motion.timestamps[peaks[i]],
                endedAt: motion.timestamps[max(end, peaks[i])]
            )
        }
    }

    // MARK: - Locomotion

    private func isLocomotion(
        _ motion: WristMotion, active: Range<Int>, rhythm: (period: Double, strength: Double)?
    ) -> Bool {
        if motion.isWalking(over: active, armSwing: rhythm) { return true }
        guard isWheelchairMode, let rhythm else { return false }
        // Pushing the rims: quick, with the hand below the elbow, and mostly forward and back.
        return rhythm.period < 1.4
            && motion.meanGravity(over: active).x > 0.4
            && motion.verticalShare(over: active) < 0.6
    }
}

/// A recording prepared for analysis at `MotionSignal.rate`.
struct WristMotion {
    /// Turns wrist rotation into the speed of the hand, so both kinds of motion can share an axis. Metres.
    static let handRadius = 0.25
    /// Keeps 0.2...2.5 Hz. Filtering runs forward and backward, which narrows the band, so each pass is
    /// designed 1.25 times wider to end up at those limits. Otherwise 5 s reps would lose half their size.
    static let band = [
        MotionSignal.Biquad.highPass(0.2 / 1.25), MotionSignal.Biquad.lowPass(2.5 * 1.25),
    ]
    /// Metres per second. Sensor noise and tremor stay below this.
    private static let stillSpeed = 0.04
    /// Bounce in g that only running and jumping reach.
    private static let hardBounce = 0.75
    /// Seconds from one step to the next.
    private static let stepRange = 0.32 ... 0.88

    let timestamps: [Double]
    /// Three linear channels in the wrist frame, then three from rotation. All in metres per second.
    let velocity: [[Double]]
    /// True upward acceleration in g.
    let verticalAcceleration: [Double]
    let gravity: [SIMD3<Double>]
    /// Unfiltered rotation rate in rad/s.
    let rotation: [[Double]]

    init(_ samples: [IMUSample]) {
        let linear = (0 ..< 3).map { axis in
            MotionSignal.filterZeroPhase(
                MotionSignal.decimated(samples) {
                    Double($0.acceleration[axis]) * MotionSignal.metresPerSecondSquaredPerG
                },
                Self.band, integrating: true
            )
        }
        rotation = (0 ..< 3).map { axis in MotionSignal.decimated(samples) { Double($0.rotationRate[axis]) } }
        let angular = rotation.map { channel in
            MotionSignal.filterZeroPhase(channel.map { $0 * Self.handRadius }, Self.band)
        }
        velocity = linear + angular
        timestamps = stride(from: 0, to: samples.count - MotionSignal.decimation + 1, by: MotionSignal.decimation)
            .map { samples[$0].timestamp }
        verticalAcceleration = MotionSignal.decimated(samples, \.verticalAcceleration)
        gravity = stride(from: 0, to: samples.count - MotionSignal.decimation + 1, by: MotionSignal.decimation)
            .map { SIMD3<Double>(samples[$0].gravity).normalized }
    }

    /// How far gravity has turned in the wrist frame, band-passed. In g, which for small angles is in radians.
    func tilt(over range: Range<Int>) -> [[Double]] {
        (0 ..< 3).map { axis in
            MotionSignal.filterZeroPhaseHoldingEnds(gravity[range].map { $0[axis] }, Self.band)
        }
    }

    /// Gravity along `axis`, unfiltered. Shows where the forearm rests between and around the reps.
    func gravity(over range: Range<Int>, along axis: [Double]) -> [Double] {
        let axis = SIMD3(axis[0], axis[1], axis[2])
        return MotionSignal.smoothed(gravity[range].map { $0.dot(axis) }, seconds: 0.2)
    }

    /// The stretch that holds the set: the longest run of motion, including pauses between reps.
    ///
    /// Sitting down at a machine or racking a bar can move the wrist much harder than the reps do. Levels are
    /// therefore set by the typical speed, and each moment counts at most twice that.
    var activeRange: Range<Int>? {
        Self.mainStretch(of: Self.envelope(of: velocity), floor: Self.stillSpeed)
    }

    /// Size of the motion at each moment, over about half a second.
    static func envelope(of channels: [[Double]]) -> [Double] {
        guard let count = channels.first?.count else { return [] }
        let squared = (0 ..< count).map { i in channels.reduce(0) { $0 + $1[i] * $1[i] } }
        return MotionSignal.smoothed(squared, seconds: 0.6).map { $0.squareRoot() }
    }

    /// The longest run in which `speed` stays up, including pauses between reps.
    /// - Parameter floor: Levels below this are rest.
    static func mainStretch(of speed: [Double], floor: Double) -> Range<Int>? {
        let longestPause = Int(2.5 * MotionSignal.rate)
        let typical = MotionSignal.quantile(speed.filter { $0 > floor }, 0.5)
        let threshold = max(floor, typical * 0.25)

        var best: (range: Range<Int>, weight: Double)?
        var run: (start: Int, end: Int, weight: Double)?
        func close() {
            guard let finished = run else { return }
            if finished.weight > best?.weight ?? 0 { best = (finished.start ..< finished.end + 1, finished.weight) }
            run = nil
        }
        for (i, value) in speed.enumerated() where value >= threshold {
            if let current = run, i - current.end > longestPause { close() }
            run = (run?.start ?? i, i, (run?.weight ?? 0) + min(value, typical * 2))
        }
        close()
        return best?.range
    }

    /// The direction most of the motion follows.
    func principalAxis(over range: Range<Int>) -> [Double] {
        MotionSignal.principalAxis(Self.limited(velocity.map { Array($0[range]) }), over: 0 ..< range.count)
    }

    /// Scales bursts down to twice the typical level, so one hard movement cannot outweigh a set of gentle reps.
    static func limited(_ channels: [[Double]]) -> [[Double]] {
        guard let count = channels.first?.count else { return channels }
        let level = (0 ..< count).map { i in channels.reduce(0) { $0 + $1[i] * $1[i] }.squareRoot() }
        let limit = MotionSignal.quantile(level, 0.5) * 2
        let scale = level.map { $0 > limit && limit > 0 ? limit / $0 : 1 }
        return channels.map { channel in zip(channel, scale).map { $0 * $1 } }
    }

    func meanGravity(over range: Range<Int>) -> SIMD3<Double> {
        gravity[range].reduce(.zero, +) / Double(max(range.count, 1))
    }

    /// Distance of gravity from its median direction over `range`, in g. For small angles that is in radians.
    func lean(over range: Range<Int>) -> [Double] {
        let gravity = gravity[range]
        let typical = SIMD3<Double>(
            MotionSignal.quantile(gravity.map(\.x), 0.5), MotionSignal.quantile(gravity.map(\.y), 0.5),
            MotionSignal.quantile(gravity.map(\.z), 0.5)
        )
        return gravity.map { ($0 - typical).length }
    }

    /// Part of the linear motion that goes up and down, 0...1.
    func verticalShare(over range: Range<Int>) -> Double {
        let up = verticalVelocity
        let total = range.reduce(0) { sum, i in sum + velocity[0 ..< 3].reduce(0) { $0 + $1[i] * $1[i] } }
        guard total > 1e-9 else { return 0 }
        return min(1, range.reduce(0) { $0 + up[$1] * up[$1] } / total)
    }

    var verticalVelocity: [Double] {
        MotionSignal.filterZeroPhase(
            verticalAcceleration.map { $0 * MotionSignal.metresPerSecondSquaredPerG },
            Self.band, integrating: true
        )
    }

    /// The feet leave the ground twice in every "rep", as with a skipping rope. The wrist then falls and lands with
    /// the body, much harder than any weight is moved, and at twice the pace of the arms.
    func isHopping(over range: Range<Int>, armSwing: (period: Double, strength: Double)?) -> Bool {
        guard let armSwing, Double(range.count) >= 2 * MotionSignal.rate else { return false }
        let bounce = bounce
        guard MotionSignal.rms(bounce[range]) >= Self.hardBounce,
              let landings = MotionSignal.rhythm(of: bounce[range], lagRange: Self.stepRange)
        else { return false }
        return landings.strength > 0.6 && landings.period < armSwing.period * 0.65
    }

    /// Up and down acceleration at the pace of steps, in g.
    private var bounce: [Double] {
        MotionSignal.filterZeroPhase(verticalAcceleration, [.highPass(0.8), .lowPass(5)])
    }

    /// Steps bounce the body about twice a second, and the arm swings once for every two steps while the
    /// forearm keeps roughly the same orientation. Lifts repeat more slowly or turn the forearm further.
    ///
    /// - Parameter armSwing: The rhythm of the main motion, if it has one.
    func isWalking(over range: Range<Int>, armSwing: (period: Double, strength: Double)?) -> Bool {
        guard Double(range.count) >= 2 * MotionSignal.rate else { return false }
        if let armSwing, armSwing.period > 1.7, armSwing.strength > 0.6 { return false }
        guard forearmSwing(over: range) < 0.5 else { return false }

        let bounce = bounce
        let level = MotionSignal.rms(bounce[range])
        guard level > 0.05, level > MotionSignal.rms(verticalAcceleration[range]) * 0.6 else { return false }
        // Fast motion with the hand above the elbow is a lift, unless the bounce is as hard as in running.
        if meanGravity(over: range).x < 0.5, speed(over: range) > 0.75, level < Self.hardBounce { return false }
        guard let steps = MotionSignal.rhythm(of: bounce[range], lagRange: Self.stepRange) else { return false }
        guard let armSwing, armSwing.strength > 0.6 else { return steps.strength > 0.42 }
        // A quick lift bounces once per rep, not twice.
        return steps.strength > 0.9 || (steps.strength > 0.3 && steps.period < armSwing.period * 0.65)
    }

    /// RMS speed of the wrist, leaving out rotation. Metres per second.
    func linearSpeed(over range: Range<Int>) -> Double {
        velocity[0 ..< 3].reduce(0) { $0 + pow(MotionSignal.rms($1[range]), 2) }.squareRoot()
    }

    /// Typical speed along the main axis, in metres per second.
    private func speed(over range: Range<Int>) -> Double {
        MotionSignal.rms(MotionSignal.project(velocity, onto: principalAxis(over: range))[range])
    }

    /// How far the forearm turns around its average orientation, in radians.
    private func forearmSwing(over range: Range<Int>) -> Double {
        velocity[3...].reduce(0) { sum, channel in
            let angle = MotionSignal.cumulativeIntegral(
                channel[range].map { $0 / Self.handRadius }, step: 1 / MotionSignal.rate
            )
            let mean = MotionSignal.mean(angle)
            let spread = MotionSignal.rms(angle.map { $0 - mean })
            return sum + spread * spread
        }.squareRoot()
    }
}

/// A forearm that rocks over a hand holding the floor or a bar.
///
/// Rocking by 15 degrees moves the wrist only a few centimetres, but it turns gravity by a quarter of a g. Core
/// Motion's gravity is fused from every sensor, so that tilt neither drifts nor needs integrating.
struct FixedHandMotion {
    private enum Tuning {
        /// Metres per second. In real push-ups on a watch the wrist moves at 0.04...0.12, while presses and
        /// pulldowns start at 0.17 and the gestures of daily life at 0.25.
        static let fastestHand = 0.15
        /// The same when the model is sure. An arm that trembles or a bar that gives adds some speed.
        static let fastestTremblingHand = 0.2
        /// The hand is on its way to or from the floor or the bar above this.
        static let travelling = 0.35
        /// Change in the direction of gravity that means a new posture, about 35 degrees. Reps stay within 20
        /// degrees of their average.
        static let newPosture = 0.6
        /// Seconds the hand may be off the floor or the bar in the middle of a set.
        static let regrip = 1.5
        /// Leaning this many times further than in nearly all of the set is not part of a rep.
        static let widerThanReps = 1.5
        /// How long getting into position or out of it can take at either end of the set, in seconds.
        static let settling = 2.5
        /// Turns a rate into the angle it covers in this many seconds. At the pace of a push-up, tilt and rate are
        /// then about equally large.
        static let rateSeconds = 0.4
        /// Seconds of holding still that show where the arm rests, and how far it may move in that time as a share of
        /// a rep. A pendulum moves further while it turns around.
        static let stillness = 1.0
        static let stillShare = 0.2
        /// Seconds after taking the bar within which the arm has to come to rest.
        static let settled = 1.5
        /// Where the rest may lie between the two ends of a one-sided rep, as a share of the way.
        static let restAtTheEnd = 0.2
        /// Share of the angle that gravity must show. It is about half when the forearm only tilts.
        static let leastShown = 0.2
        /// Radians. The forearm counts as still below this.
        static let still = 0.012
        /// Part of the rotation that must lie at the pace of reps. Typing and vibration put theirs higher, but so
        /// does the tremor of hard, slow reps.
        static let lowFrequencyShare = 0.25
        static let repBand = [MotionSignal.Biquad.highPass(0.25 / 1.25), .lowPass(1.6 * 1.25)]
    }

    /// Where the hand stays put and the forearm rocks.
    let range: Range<Int>
    /// The rocking along its main axis over `range`, seen in two ways. As an angle, a slow rep is one smooth hump
    /// however unsteady the arm is. When the forearm swings back at the bottom, one rep has two humps, and the
    /// rate of turning shows the rhythm better.
    let views: [[Double]]
    /// Gravity over `range` along the axis of the first view, unfiltered. Nil when the forearm turns more than it
    /// tilts, which gravity does not show.
    let level: [Double]?
    /// The rocking over `range` on every channel, in radians.
    let frames: MotionSignal.Frames
    let posture: RepCounter.FixedHandPosture

    /// Smallest swing that counts, in radians from one end of a rep to the other.
    let leastTilt: Double
    /// The hand holds a bar and the swing is so small that only its period tells a pull-up from a swaying body.
    let mayBeSwing: Bool

    /// Nil when the hand moves about or the forearm tilts less than `leastTilt`.
    /// - Parameter evidence: The surer the model is that this is a set, the less the motion has to prove by itself.
    init?(_ motion: WristMotion, evidence: LiftingEvidence?) {
        guard let planted = Self.plantedRange(of: motion, evidence) else { return nil }
        // Filtered without what came before and after, because getting down to the floor turns gravity much
        // further than any rep and would ring into the first ones.
        let tilt = motion.tilt(over: planted)
        guard let rocking = WristMotion.mainStretch(of: WristMotion.envelope(of: tilt), floor: Tuning.still),
              Double(rocking.count) >= 2 * MotionSignal.rate
        else { return nil }
        range = planted.lowerBound + rocking.lowerBound ..< planted.lowerBound + rocking.upperBound

        func mainAxis(_ channels: [[Double]]) -> (signal: [Double], axis: [Double]) {
            let limited = WristMotion.limited(channels.map { Array($0[rocking]) })
            let axis = MotionSignal.principalAxis(limited, over: 0 ..< rocking.count)
            return (MotionSignal.project(limited, onto: axis), axis)
        }
        // Gravity cannot show a forearm that turns around the vertical, so the gyro adds that.
        let turning = tilt + Self.turn(of: motion, over: planted, integrating: false)
        let angle = mainAxis(tilt + Self.turn(of: motion, over: planted, integrating: true))
        views = [angle.signal, mainAxis(turning).signal]
        let shown = angle.axis.prefix(3).reduce(0) { $0 + $1 * $1 }
        level = shown >= Tuning.leastShown ? motion.gravity(over: range, along: angle.axis) : nil
        frames = MotionSignal.Frames(WristMotion.limited(turning.map { Array($0[rocking]) }))
        let lean = mainAxis(tilt)
        let speed = motion.linearSpeed(over: range)
        let limits = RepCounter.Tuning.self
        let gravity = motion.meanGravity(over: range)
        posture = RepCounter.FixedHandPosture(
            meanGravity: gravity, linearSpeed: speed,
            tiltSpan: MotionSignal.quantile(lean.signal, 0.95) - MotionSignal.quantile(lean.signal, 0.05),
            // Only a body that hangs can swing.
            isOneSided: gravity.x < limits.hanging ? Self.isOneSided(motion, along: lean.axis, over: range) : nil
        )
        let activity = evidence?.mean(
            from: motion.timestamps[range.lowerBound], to: motion.timestamps[range.upperBound - 1]
        ) ?? 0
        let certainty = Self.share(of: activity, in: limits.certain)
        let mayBePull = posture.isHanging && posture.isOneSided != false
        let certaintyOfTilt = mayBePull ? max(certainty, Self.share(of: activity, in: limits.certainOfPull)) : certainty
        func least(_ certainty: Double) -> Double {
            limits.smallestTilt + (limits.faintestTilt - limits.smallestTilt) * certainty
        }
        leastTilt = least(certaintyOfTilt)
        mayBeSwing = posture.isOneSided == nil && posture.tiltSpan < least(certainty)
        let fastestHand = Tuning.fastestHand + (Tuning.fastestTremblingHand - Tuning.fastestHand) * certainty
        guard speed < fastestHand, posture.tiltSpan >= leastTilt,
              Self.lowFrequencyShare(of: motion.rotation, over: range)
                  >= Tuning.lowFrequencyShare * (1 - certaintyOfTilt)
        else { return nil }
    }

    private static func share(of value: Double, in range: ClosedRange<Double>) -> Double {
        min(1, max(0, (value - range.lowerBound) / (range.upperBound - range.lowerBound)))
    }

    /// Whether the arm, once it has the bar, rests at one end of the rocking or in the middle of it. Nil when it does
    /// not rest there or when taking the bar was too long ago. Later on, a pendulum that turns around looks still too.
    ///
    /// Looks at gravity as it is. The way to the bar rings through the filters for longer than most people hang still.
    /// - Parameter axis: The direction in which gravity rocks over `range`.
    private static func isOneSided(_ motion: WristMotion, along axis: [Double], over range: Range<Int>) -> Bool? {
        let usual = motion.meanGravity(over: range)
        guard let grip = motion.gravity[..<range.lowerBound].lastIndex(where: {
            ($0 - usual).length > Tuning.newPosture
        }) else { return nil }
        let start = grip + 1
        let level = motion.gravity(over: start ..< range.upperBound, along: axis)
        let rocking = level.suffix(range.count)
        let low = MotionSignal.quantile(rocking, 0.05), high = MotionSignal.quantile(rocking, 0.95)
        let length = Int(Tuning.stillness * MotionSignal.rate)
        let latest = Int(Tuning.settled * MotionSignal.rate)
        for first in stride(from: 0, through: min(latest, level.count - length), by: 2) {
            let moment = level[first ..< first + length]
            guard let least = moment.min(), let most = moment.max(), most - least < (high - low) * Tuning.stillShare
            else { continue }
            let rest = (least + most) / 2
            return min(rest - low, high - rest) < (high - low) * Tuning.restAtTheEnd
        }
        return nil
    }

    /// Neighbouring moments in which the hand stays put and the arm keeps its posture.
    private struct Stretch {
        var range = 0 ..< 0
        /// Sum of the model's activity, or the number of moments without a model.
        var weight = 0.0
        private var isJudged = false
        private var gravity = SIMD3<Double>.zero

        init(range: Range<Int> = 0 ..< 0) { self.range = range }

        /// Compares the posture with this stretch alone. What the arm did before it got hold of the bar says nothing.
        func goesOn(at index: Int, _ direction: SIMD3<Double>) -> Bool {
            guard !range.isEmpty else { return false }
            let length = Double(range.count)
            // Without a model the gap could as well be the way to the floor or back up.
            let certainty = isJudged ? FixedHandMotion.share(of: weight / length, in: RepCounter.Tuning.certain) : 0
            return Double(index - range.upperBound) <= Tuning.regrip * certainty * MotionSignal.rate
                && (direction - gravity / length).length <= Tuning.newPosture
        }

        mutating func append(_ index: Int, _ direction: SIMD3<Double>, activity: Double?) {
            // The time in between belongs to the stretch as well.
            gravity += direction * Double(index + 1 - range.upperBound)
            weight += (activity ?? 1) * Double(index + 1 - range.upperBound)
            isJudged = activity != nil
            range = range.lowerBound ..< index + 1
        }
    }

    /// The stretch in which the hand does not travel and the arm keeps its posture. When there are several, the one
    /// the model takes for lifting, or without a model the longest.
    private static func plantedRange(of motion: WristMotion, _ evidence: LiftingEvidence?) -> Range<Int>? {
        let speed = WristMotion.envelope(of: Array(motion.velocity[0 ..< 3]))
        var best = Stretch(), current = Stretch(), paused = Stretch()
        for i in speed.indices where speed[i] <= Tuning.travelling {
            let gravity = motion.gravity[i], activity = evidence?.activity(at: motion.timestamps[i])
            if !current.goesOn(at: i, gravity) {
                // Lifting a hand for a moment to place it better does not end the set.
                if paused.goesOn(at: i, gravity) {
                    current = paused
                } else {
                    paused = current
                    current = Stretch(range: i ..< i)
                }
            }
            current.append(i, gravity, activity: activity)
            if current.weight > best.weight { best = current }
        }
        let range = best.range
        guard !range.isEmpty else { return nil }

        // Compared with the reps themselves, standing up shows long before it is a new posture. In the middle of a
        // set a deeper lean is only a deeper rep.
        let distances = motion.lean(over: range)
        let limit = max(RepCounter.Tuning.faintestTilt, MotionSignal.quantile(distances, 0.9) * Tuning.widerThanReps)
        let end = min(range.count / 2, Int(Tuning.settling * MotionSignal.rate))
        let lower = distances.prefix(end).lastIndex { $0 > limit }.map { $0 + 1 } ?? 0
        let upper = distances.suffix(end).firstIndex { $0 > limit } ?? distances.count
        guard Double(upper - lower) >= 2 * MotionSignal.rate else { return nil }
        return range.lowerBound + lower ..< range.lowerBound + upper
    }

    /// The gyro over `range`, band-passed. In radians.
    private static func turn(of motion: WristMotion, over range: Range<Int>, integrating: Bool) -> [[Double]] {
        motion.rotation.map { channel in
            MotionSignal.filterZeroPhase(
                channel[range].map { integrating ? $0 : $0 * Tuning.rateSeconds }, WristMotion.band,
                integrating: integrating
            )
        }
    }

    private static func lowFrequencyShare(of rotation: [[Double]], over range: Range<Int>) -> Double {
        var slow = 0.0, all = 0.0
        for channel in rotation {
            let mean = MotionSignal.mean(channel[range])
            let centred = channel[range].map { $0 - mean }
            slow += pow(MotionSignal.rms(MotionSignal.filterZeroPhase(centred, Tuning.repBand)), 2)
            all += pow(MotionSignal.rms(centred), 2)
        }
        return all > 0 ? slow / all : 0
    }
}
