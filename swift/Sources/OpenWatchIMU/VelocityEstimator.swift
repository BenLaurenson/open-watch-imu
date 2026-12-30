import Foundation

/// Measures how fast each rep was lifted and how much the set slowed down.
///
/// Integrating acceleration drifts within seconds. The wrist stops at both ends of every lift, so velocity is
/// integrated one lift at a time and corrected to be zero at both ends.
public struct VelocityEstimator: Sendable {
    /// Which way the wrist travels during the lifting (concentric) half of a rep.
    public enum ConcentricDirection: Hashable, Sendable {
        case up, down
        /// Up when the motion is mostly vertical. Otherwise whichever way is faster while the lifter is fresh.
        case automatic

        /// Cable pulldowns and pushdowns lift the weight while the hand goes down.
        public init(exerciseId: String?) {
            let id = exerciseId ?? ""
            self = ["pulldown", "pushdown", "rope-pullover"].contains(where: id.contains) ? .down : .automatic
        }
    }

    public struct Estimate: Hashable, Sendable {
        /// Mean lifting speed of each measured rep in metres per second, in order.
        public let repVelocities: [Double]
        public let meanConcentricVelocity: Double
        /// 0...100. Nil for fewer than three measured reps.
        public let velocityLossPercent: Double?
        /// 1...10. Nil for fewer than three measured reps.
        public let suggestedRPE: Int?
    }

    public init() {}

    /// Nil when no rep moved the wrist fast enough to measure, as in a dip, where the hands stay put.
    public func estimate(
        _ samples: [IMUSample],
        reps: [RepCounter.Rep],
        direction: ConcentricDirection = .automatic
    ) -> Estimate? {
        guard let first = reps.first, let last = reps.last else { return nil }
        let motion = WristMotion(samples)
        let range = motion.indices(from: first.startedAt, through: last.endedAt)
        guard range.count > 2 else { return nil }

        let axis = LiftAxis(motion, samples: samples, range: range, direction: direction)
        func velocities(_ sign: Double) -> [Double] {
            reps.compactMap { axis.meanSpeed(of: $0, in: motion, sign: sign) }
        }
        var speeds = velocities(1)
        if axis.isAmbiguous {
            let opposite = velocities(-1)
            if MotionSignal.mean(opposite.prefix(3)) > MotionSignal.mean(speeds.prefix(3)) { speeds = opposite }
        }
        guard !speeds.isEmpty else { return nil }
        let loss = Self.velocityLoss(speeds)
        return Estimate(
            repVelocities: speeds,
            meanConcentricVelocity: MotionSignal.mean(speeds),
            velocityLossPercent: loss,
            suggestedRPE: loss.map(Self.suggestedRPE)
        )
    }

    /// Reps at the start of a set among which the fastest are looked for.
    static let freshReps = 5

    /// How much slower the end of the set was than its fastest fresh reps, as a percentage.
    ///
    /// Both sides average two reps, because comparing the single fastest rep with the single last one
    /// reports a loss even when the difference is only measurement noise. For the same reason only the first reps
    /// count as fresh. The best two of forty are fast by chance: easy sets of 20 to 40 reps by people with a real
    /// Apple Watch seemed to lose 15%, and passed for sets with four reps left.
    static func velocityLoss(_ speeds: [Double]) -> Double? {
        guard speeds.count >= 3 else { return nil }
        let tail = speeds.count >= 4 ? 2 : 1
        let best = MotionSignal.mean(speeds.dropLast(tail).prefix(freshReps).sorted().suffix(2))
        guard best > 0 else { return nil }
        return min(100, max(0, (1 - MotionSignal.mean(speeds.suffix(tail)) / best) * 100))
    }

    /// Effort for a velocity loss. Lifters usually stop around 20% with about three reps left, and reach
    /// failure near 50%. Little or no loss only says the set was not hard, so it maps to 4.
    public static func suggestedRPE(forVelocityLoss percent: Double) -> Int {
        guard percent.isFinite else { return 4 }
        let curve: [(loss: Double, rpe: Double)] = [(0, 4), (10, 6), (20, 7), (30, 8), (40, 9), (50, 10)]
        guard let upper = curve.firstIndex(where: { $0.loss >= percent }) else { return 10 }
        guard upper > 0 else { return 4 }
        let (a, b) = (curve[upper - 1], curve[upper])
        return Int((a.rpe + (b.rpe - a.rpe) * (percent - a.loss) / (b.loss - a.loss)).rounded())
    }
}

/// The line the weight moves along.
struct LiftAxis {
    /// Drift-prone acceleration along the axis in m/s^2, positive in the lifting direction.
    let acceleration: [Double]
    /// Band-passed velocity along the axis, used only to find where each lift starts and stops.
    let velocity: [Double]
    let isAmbiguous: Bool

    init(
        _ motion: WristMotion, samples: [IMUSample], range: Range<Int>,
        direction: VelocityEstimator.ConcentricDirection
    ) {
        let smoothing = [MotionSignal.Biquad.lowPass(5)]
        if direction != .automatic || motion.verticalShare(over: range) >= 0.35 {
            let sign: Double = direction == .down ? -1 : 1
            acceleration = MotionSignal.filterZeroPhase(
                motion.verticalAcceleration.map { $0 * sign * MotionSignal.metresPerSecondSquaredPerG }, smoothing
            )
            velocity = motion.verticalVelocity.map { $0 * sign }
            isAmbiguous = false
        } else {
            let axis = MotionSignal.principalAxis(Array(motion.velocity[0 ..< 3]), over: range)
            acceleration = MotionSignal.filterZeroPhase(
                MotionSignal.decimated(samples) {
                    SIMD3<Double>($0.acceleration).dot(SIMD3(axis[0], axis[1], axis[2]))
                        * MotionSignal.metresPerSecondSquaredPerG
                },
                smoothing
            )
            velocity = MotionSignal.project(Array(motion.velocity[0 ..< 3]), onto: axis)
            isAmbiguous = true
        }
    }

    /// Mean speed over the strongest lift that overlaps `rep`, or nil when the wrist barely moved.
    func meanSpeed(of rep: RepCounter.Rep, in motion: WristMotion, sign: Double) -> Double? {
        let range = motion.indices(from: rep.startedAt, through: rep.endedAt)
        guard let peak = range.max(by: { velocity[$0] * sign < velocity[$1] * sign }),
              velocity[peak] * sign > 0.04
        else { return nil }
        var start = peak, end = peak
        while start > 0, velocity[start - 1] * sign > 0 { start -= 1 }
        while end < velocity.count - 1, velocity[end + 1] * sign > 0 { end += 1 }
        guard end - start >= 4 else { return nil }

        let raw = MotionSignal.cumulativeIntegral(
            acceleration[start ... end].map { $0 * sign }, step: 1 / MotionSignal.rate
        )
        let drift = (raw.last ?? 0) / Double(raw.count - 1)
        let mean = MotionSignal.mean(raw.enumerated().map { $1 - drift * Double($0) })
        return mean > 0.02 ? mean : nil
    }
}

extension WristMotion {
    func indices(from start: Double, through end: Double) -> Range<Int> {
        let lower = timestamps.firstIndex { $0 >= start } ?? timestamps.count
        let upper = timestamps.lastIndex { $0 <= end } ?? -1
        return lower ..< max(lower, upper + 1)
    }
}
