import Foundation

/// Settles which movements at both ends of a set were reps.
///
/// Counting works well in the middle of a set, where every rep has a neighbour on both sides. The ends are where one
/// rep goes missing or one too many slips in. The model often loses interest during the last reps of a hard set, so
/// those lie outside the stretch that was counted. And taking the bar down or sitting up from the bench can pass for a
/// rep.
///
/// Here every movement is compared with the reps next to it on all channels at once, in size as well as in shape. The
/// model has a say, but being sure is not enough: it is just as sure of somebody who drops off the pull-up bar.
struct RepEnds {
    enum Tuning {
        /// Agreement with the neighbouring reps from which a movement is another rep, 0...1. In the validation
        /// recordings what followed a completely counted set reached 0.7, and reps that were left out 0.8 to 0.98.
        static let agreement = 0.8
        /// Letting go of the bar cuts the last rep short. The half towards the set is enough while the model still
        /// sees lifting.
        static let innerAgreement = 0.75
        static let activity = 0.8
        /// The other half may be cut short, but it is never something else altogether. Otherwise the arm only came from
        /// where it started, or went back there. Of the real reps that were left out all but one reached 0.34.
        static let leastOuterAgreement = 1.0 / 3

        // Which counted movements were no reps. Agreement, size and activity are each a share of what is usual among
        // the reps next to the movement, so 1 means "just like them". All of it comes from the validation recordings.

        /// The half towards the set is just like the others. That is a rep whatever the model says, because getting up
        /// right after the last push-up can hide that one from it.
        static let sameAgreement = 0.95

        /// Below this the model saw no lifting. When the movement also agrees less than `unlikeReps`, nothing speaks
        /// for a rep, not even in the middle of a set, where a careless one is the usual explanation.
        static let noActivity = 0.3
        static let unlikeReps = 1.0 / 3

        /// Below this, a movement on the other side of a pause was made before the set or after it. The pause is in
        /// typical gaps. That was true of all 25 such movements.
        static let activityAfterPause = 0.7
        static let longPause = 1.25

        /// Below this the model saw more of something else than of lifting. The less it saw, the more the whole
        /// movement has to look like a rep, also the half away from the set.
        static let littleActivity = 0.5
        static func leastWholeAgreement(activity: Double) -> Double { min(0.8, 1 - activity) }

        /// Below this the model has doubts, and the half towards the set decides.
        static let leastActivity = 0.85
        static let leastAgreement = 0.65

        /// A model that is sure can still be wrong about the bar, because it has seen few people take one or let go of
        /// it. Taking it down moves the arm less than a rep does, and in another way. Hardly any real rep did both.
        static let leastSize = 0.72
        static let leastSizedAgreement = 0.7
        /// A hand on a bar overhead can only do pull-ups, and those are all alike. Letting go of the bar reached 0.7,
        /// the first and last pull-up 0.85 and more.
        static let leastPullAgreement = 0.75

        /// With fewer reps it is not certain what a rep looks like, unless the model saw no lifting.
        static let leastReps = 5
        static let leastRepsWithoutActivity = 4
        /// Two reps are even less to go by, so here the model has to be sure that nobody lifted.
        static let certainlyNoActivity = 0.1
        /// Reps that agree less than this with each other are no measure for another.
        static let leastUsualAgreement = 0.3

        /// Where the next rep may lie, in typical gaps. Tired lifters rest between reps.
        static let distance = 0.6 ... 2.0
        /// Reps to compare with.
        static let neighbours = 5
        /// Tempo of the rep compared with the others.
        static let stretches = [0.8, 1, 1.25, 1.5]
        /// A peak can come a little early or late within a rep. In gaps.
        static let offsets = [-0.12, -0.06, 0, 0.06, 0.12]
        static let points = 15
        /// Step in which to look for the next rep, in gaps.
        static let step = 0.06

        // Parts of a rep, in gaps from its peak.
        static let whole = -0.5 ... 0.5
        static let peak = -0.15 ... 0.15
        static func inner(isFirst: Bool) -> ClosedRange<Double> { isFirst ? -0.12 ... 0.5 : -0.5 ... 0.12 }
    }

    /// Speed of the wrist in metres per second, and gravity in g measured from its average during the set. That is
    /// unfiltered, because getting off the bar would ring into the last rep.
    private let frames: MotionSignal.Frames
    /// Samples from one rep to the next.
    private let gap: Double
    /// The hand holds a bar above the lifter.
    private let isHanging: Bool
    /// What the model made of a moment. Nil without a model.
    private let activity: ((Int) -> Double)?

    /// - Parameters:
    ///   - peaks: The reps that were counted, as indices into `motion`.
    ///   - fixedHand: How the arm is held when the hand holds the floor or a bar. The hand then has no speed to
    ///     compare, and only the angle of the arm shows the rep.
    init?(_ motion: WristMotion, peaks: [Int], evidence: LiftingEvidence?, fixedHand: RepCounter.FixedHandPosture?) {
        guard let first = peaks.first, let last = peaks.last, peaks.count > 2 else { return nil }
        gap = MotionSignal.quantile(zip(peaks.dropFirst(), peaks).map { Double($0 - $1) }, 0.5)
        let mean = motion.meanGravity(over: first ..< last + 1)
        let speed = fixedHand != nil ? [] : motion.velocity
        isHanging = fixedHand?.isHanging ?? false
        frames = MotionSignal.Frames(speed + (0 ..< 3).map { axis in
            MotionSignal.smoothed(motion.gravity.map { $0[axis] - mean[axis] }, seconds: 0.2)
        })
        activity = evidence.map { evidence in { evidence.activity(at: motion.timestamps[$0]) } }
    }

    // MARK: Reps that were left out

    /// `peaks` with the reps before and after that belong to them.
    /// - Parameter counted: `peaks` before `trimmed` took some away. Where that was no rep, there are none beyond it.
    func completed(_ peaks: [Int], outOf counted: [Int]) -> [Int] {
        let mayStartEarlier = peaks.first == counted.first, mayGoOn = peaks.last == counted.last
        var peaks = peaks
        while mayGoOn, let last = peaks.last,
              let next = neighbour(of: last, among: peaks.suffix(Tuning.neighbours), isBefore: false) {
            peaks.append(next)
        }
        while mayStartEarlier,
              let previous = neighbour(of: peaks[0], among: peaks.prefix(Tuning.neighbours), isBefore: true) {
            peaks.insert(previous, at: 0)
        }
        return peaks
    }

    /// The moment beyond `edge` that looks most like the other reps, if it looks enough like them.
    private func neighbour(of edge: Int, among others: ArraySlice<Int>, isBefore: Bool) -> Int? {
        let moments = stride(from: Tuning.distance.lowerBound, through: Tuning.distance.upperBound, by: Tuning.step)
            .map { edge + Int(($0 * gap).rounded()) * (isBefore ? -1 : 1) }
            .filter { 0 ..< frames.count ~= $0 }
        func best(_ part: ClosedRange<Double>) -> (index: Int, agreement: Double)? {
            let shapes = others.map { shape(at: $0, part) }
            return moments.map { ($0, agreement(at: $0, with: shapes, part)) }.max { $0.1 < $1.1 }
        }
        if let whole = best(Tuning.whole), whole.agreement >= Tuning.agreement { return whole.index }
        guard let activity, let inner = best(Tuning.inner(isFirst: isBefore)), inner.agreement >= Tuning.innerAgreement,
              activity(inner.index) >= Tuning.activity else { return nil }
        let outer = Tuning.inner(isFirst: !isBefore)
        return bestAgreement(around: inner.index, with: Array(others), outer) >= Tuning.leastOuterAgreement
            ? inner.index : nil
    }

    // MARK: Movements that were no reps

    /// `peaks` without the movements that were none: at either end, or something that interrupted the set.
    func trimmed(_ peaks: [Int]) -> [Int] {
        guard peaks.count > 2, activity != nil else { return peaks }
        let middle = peaks[1 ..< peaks.count - 1]
        let hasFirst = isRep(
            peaks[0], among: Array(middle.prefix(Tuning.neighbours)), isFirst: true, count: peaks.count
        )
        let hasLast = isRep(
            peaks[peaks.count - 1], among: Array(middle.suffix(Tuning.neighbours)), isFirst: false, count: peaks.count
        )
        return Array(withoutInterruptions(peaks).dropFirst(hasFirst ? 0 : 1).dropLast(hasLast ? 0 : 1))
    }

    /// Whether the movement at one end of the set was a rep like those in `others` next to it.
    /// - Parameter count: Movements in the whole set.
    private func isRep(_ peak: Int, among others: [Int], isFirst: Bool, count: Int) -> Bool {
        guard let activity = share(ofActivityAt: peak, among: others) else { return true }
        let least = activity < Tuning.certainlyNoActivity ? 3
            : activity < Tuning.noActivity ? Tuning.leastRepsWithoutActivity : Tuning.leastReps
        guard count >= least else { return true }

        let whole = share(ofAgreementAt: peak, among: others, [Tuning.whole])
        if activity < Tuning.noActivity, whole < Tuning.unlikeReps { return false }
        let agreement = share(ofAgreementAt: peak, among: others, [Tuning.inner(isFirst: isFirst), Tuning.peak])
        if agreement >= Tuning.sameAgreement { return true }
        let pause = Double(abs(peak - (isFirst ? others[0] : others[others.count - 1]))) / gap
        if activity < Tuning.activityAfterPause, pause > Tuning.longPause { return false }
        if activity < Tuning.littleActivity { return whole >= Tuning.leastWholeAgreement(activity: activity) }
        if isHanging { return agreement >= Tuning.leastPullAgreement }
        if activity < Tuning.leastActivity { return agreement >= Tuning.leastAgreement }
        return agreement >= Tuning.leastSizedAgreement || share(ofSizeAt: peak, among: others) >= Tuning.leastSize
    }

    /// `peaks` without movements between the first and the last that nothing speaks for, such as shifting about on the
    /// bench.
    private func withoutInterruptions(_ peaks: [Int]) -> [Int] {
        guard peaks.count >= Tuning.leastReps else { return peaks }
        return peaks.indices.filter { i in
            guard i > 0, i < peaks.count - 1,
                  share(ofActivityAt: peaks[i], among: peaks) ?? 1 < Tuning.noActivity else { return true }
            let reach = Tuning.neighbours / 2
            let others = peaks[max(0, i - reach) ... min(peaks.count - 1, i + reach)].filter { $0 != peaks[i] }
            return share(ofAgreementAt: peaks[i], among: others, [Tuning.whole]) >= Tuning.unlikeReps
        }.map { peaks[$0] }
    }

    /// How sure the model is that somebody lifts at `peak`, compared with most of `others`. Nil without a model.
    private func share(ofActivityAt peak: Int, among others: [Int]) -> Double? {
        activity.map { $0(peak) / max(MotionSignal.quantile(others.map($0), 0.5), 1e-9) }
    }

    /// How much a movement looks like the reps in `others`, compared with how much those look like each other.
    private func share(ofAgreementAt peak: Int, among others: [Int], _ parts: [ClosedRange<Double>]) -> Double {
        func mean(_ peak: Int, _ others: [Int]) -> Double {
            MotionSignal.mean(parts.map { bestAgreement(around: peak, with: others, $0) })
        }
        let usual = others.count > 1 ? others.map { other in mean(other, others.filter { $0 != other }) } : [1]
        return mean(peak, others) / max(MotionSignal.quantile(usual, 0.5), Tuning.leastUsualAgreement)
    }

    /// Size of the smaller half of a movement, compared with that half of most of `others`.
    private func share(ofSizeAt peak: Int, among others: [Int]) -> Double {
        func share(_ part: ClosedRange<Double>) -> Double {
            func size(_ index: Int) -> Double {
                let shape = shape(at: index, part)
                return MotionSignal.dot(shape, shape).squareRoot()
            }
            return size(peak) / max(MotionSignal.quantile(others.map(size), 0.5), 1e-9)
        }
        return min(share(Tuning.inner(isFirst: true)), share(Tuning.inner(isFirst: false)))
    }

    // MARK: Comparing

    /// Best agreement with most of `others` when the peak may lie a little earlier or later.
    private func bestAgreement(around index: Int, with others: [Int], _ part: ClosedRange<Double>) -> Double {
        let shapes = others.map { shape(at: $0, part) }
        return Tuning.offsets.map { agreement(at: index + Int(($0 * gap).rounded()), with: shapes, part) }.max() ?? 0
    }

    /// Best agreement of the motion around `index`, at any tempo, with most of `shapes`.
    private func agreement(at index: Int, with shapes: [[Float]], _ part: ClosedRange<Double>) -> Double {
        Tuning.stretches.map { stretch in
            let shape = shape(at: index, part, stretch: stretch)
            return MotionSignal.quantile(shapes.map { Self.agreement(shape, $0) }, 0.5)
        }.max() ?? 0
    }

    /// The motion at a few points of a rep. Outside the recording everything is zero.
    private func shape(at index: Int, _ part: ClosedRange<Double>, stretch: Double = 1) -> [Float] {
        let length = part.upperBound - part.lowerBound
        return frames.values(at: (0 ..< Tuning.points).map { point in
            let position = part.lowerBound + length * Double(point) / Double(Tuning.points - 1)
            return index + Int((position * gap * stretch).rounded())
        })
    }

    /// 1 when both are the same. Unlike a correlation it falls when one is larger than the other.
    private static func agreement(_ a: [Float], _ b: [Float]) -> Double {
        2 * MotionSignal.dot(a, b) / max(MotionSignal.dot(a, a) + MotionSignal.dot(b, b), 1e-9)
    }
}
