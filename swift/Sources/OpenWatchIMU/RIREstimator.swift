import Foundation

/// Exercises that slow down in the same way towards failure.
public enum ExerciseBiomechanicalGroup: String, Codable, CaseIterable, Sendable, Hashable {
    /// Squats, deadlifts and leg presses. They can be ground out slowly.
    case slowCompound
    case pressOrPull
    /// One joint, a light weight and a short grind.
    case isolation
    /// Push-ups, pull-ups and dips, where the hand stays put.
    case fixedHandBodyweight

    /// Goes by the words in the exercise id. An unknown exercise counts as `pressOrPull`, which is in the middle.
    public init(exerciseId: String?) {
        let id = exerciseId ?? ""
        func has(_ words: String...) -> Bool { words.contains(where: id.contains) }
        // Rowing or pressing the body with straps moves the hands as little as a push-up does.
        if has("push-up", "pull-up", "chin-up", "muscle-up", "inverted-row", "suspension-row", "suspension-chest-press")
            || (has("-dip") && !has("hip-dip")) || id == "dip" {
            self = .fixedHandBodyweight
        } else if has("curl", "raise", "fly", "extension", "pushdown",
                      "kickback", "skull-crusher", "crossover", "pull-apart", "face-pull", "rotation", "shrug",
                      "pullover", "crunch", "adduction", "abduction", "straight-arm", "tate-press") {
            self = .isolation
        } else if has("squat", "deadlift", "leg-press", "lunge", "step-up", "hip-thrust", "glute-bridge",
                      "good-morning", "rack-pull", "pull-through") {
            self = .slowCompound
        } else {
            self = .pressOrPull
        }
    }

    static func isBallistic(_ exerciseId: String?) -> Bool {
        ["swing", "snatch", "clean", "jump", "slam", "throw", "pass", "push-press", "high-pull", "wall-ball", "burpee",
         "plyometric", "jumping-jack"].contains { (exerciseId ?? "").contains($0) }
    }

    /// What to expect of somebody whose own numbers are not known yet.
    struct Prior {
        /// Loss of lifting speed at failure, in percent.
        let velocityLoss: Double
        /// Speed of the last possible rep and what every rep still left adds to it, in metres per second.
        let terminalVelocity: Double
        let velocityPerRIR: Double
        /// How much longer the last possible rep takes than a fresh one, in percent, and how much slower the forearm
        /// turns in it.
        let durationGrowth: Double
        let angularSpeedLoss: Double
    }

    var prior: Prior {
        switch self {
        case .slowCompound:
            Prior(velocityLoss: 48, terminalVelocity: 0.25, velocityPerRIR: 0.04, durationGrowth: 90, angularSpeedLoss: 48)
        case .pressOrPull:
            Prior(velocityLoss: 40, terminalVelocity: 0.17, velocityPerRIR: 0.045, durationGrowth: 67, angularSpeedLoss: 40)
        case .isolation:
            Prior(velocityLoss: 38, terminalVelocity: 0.2, velocityPerRIR: 0.05, durationGrowth: 61, angularSpeedLoss: 38)
        case .fixedHandBodyweight:
            Prior(velocityLoss: 40, terminalVelocity: 0.15, velocityPerRIR: 0.04, durationGrowth: 68, angularSpeedLoss: 40)
        }
    }
}

public struct RIREstimate: Hashable, Sendable {
    public enum Basis: String, Codable, CaseIterable, Sendable, Hashable {
        /// The user's own speed or tempo at failure.
        case personalLVP
        case velocityLoss
        /// How much longer the reps took and how much slower the forearm turned, with the hand in place.
        case fixedHandTempo
        case failedRep
        /// Too few reps, or signs that contradict each other.
        case lowConfidence
    }

    /// 0...6. 6 also stands for more than that.
    public let estimatedRIR: Double
    /// 0...1. Act on it from `SetSnapshot.usableRIRConfidence` on.
    public let confidence: Double
    /// 0 is easy and 1 is failure.
    public let failureProximity: Double
    public let reachedFailure: Bool
    /// 4...10
    public let suggestedRPE: Int
    public let basis: Basis

    public init(
        estimatedRIR: Double, confidence: Double, failureProximity: Double? = nil, reachedFailure: Bool = false,
        suggestedRPE: Int? = nil, basis: Basis
    ) {
        let rir = min(RIREstimator.mostRIR, max(0, estimatedRIR))
        self.estimatedRIR = rir
        self.confidence = min(1, max(0, confidence))
        self.failureProximity = failureProximity.map { min(1, max(0, $0)) } ?? 1 - rir / RIREstimator.mostRIR
        self.reachedFailure = reachedFailure
        self.suggestedRPE = suggestedRPE ?? Int((10 - rir).rounded())
        self.basis = basis
    }
}

/// Estimates how many reps were left at the end of a set.
///
/// Reps slow down towards failure in a way that is typical for the exercise. Without the user's own numbers the loss
/// of speed is compared with what is usual for this kind of exercise. Once a few hard sets are confirmed, their own
/// speed at failure takes over, which works for a single heavy rep as well.
public struct RIREstimator: Sendable {
    public static let mostRIR = 6.0

    enum Tuning {
        /// How the reps left shrink as the loss of speed approaches that at failure.
        static let curve = 1.15
        /// The last rep counts as the last possible one up to this much above the user's speed at failure.
        static let atFailure = 1.05
        static let leastConfidence = 0.1
    }

    public init() {}

    /// Nil when nothing about the set could be measured.
    /// - Parameter profile: What is known about this user and exercise.
    public func estimate(
        _ analysis: SetEffortAnalysis, exerciseId: String?, profile: PersonalLVPProfile? = nil
    ) -> RIREstimate? {
        let group = ExerciseBiomechanicalGroup(exerciseId: exerciseId)
        if analysis.failedRepDetected {
            return RIREstimate(estimatedRIR: 0, confidence: 0.9, reachedFailure: true, basis: .failedRep)
        }
        let guess = analysis.isFixedHand
            ? fixedHand(analysis, prior: group.prior, profile: profile)
            : moving(analysis, prior: group.prior, profile: profile)
        guard var guess else { return nil }
        // Swings, cleans and jumps are thrown and not pressed. They end long before the speed drops as it does in a grind.
        if ExerciseBiomechanicalGroup.isBallistic(exerciseId) {
            guess.confidence = min(0.3, guess.confidence * 0.4)
            guess.basis = .lowConfidence
        }
        return finished(guess, analysis)
    }

    /// Reps left when `share` of the slowdown that failure brings has happened.
    static func repsLeft(at share: Double) -> Double {
        mostRIR * pow(1 - min(1, max(0, share)), Tuning.curve)
    }

    /// The share of the slowdown at which `rir` reps are left.
    static func share(at rir: Double) -> Double {
        1 - pow(min(1, max(0, rir / mostRIR)), 1 / Tuning.curve)
    }

    private struct Guess {
        var rir: Double
        var confidence: Double
        var basis: RIREstimate.Basis
        /// The last rep was about as slow as the last possible one.
        var isAtLimit: Bool
    }

    /// More reps make the loss of speed more certain.
    private static func confidence(reps: Int) -> Double {
        switch reps {
        case ..<3: 0
        case 3: 0.45
        case 4: 0.55
        case 5 ..< 8: 0.65
        default: 0.7
        }
    }

    // MARK: Lifts that move the hand

    private func moving(
        _ analysis: SetEffortAnalysis, prior: ExerciseBiomechanicalGroup.Prior, profile: PersonalLVPProfile?
    ) -> Guess? {
        guard let last = analysis.lastRepVelocity, last > 0 else {
            // The lift was seen but too slow or too short to measure. Its duration still tells something.
            return fixedHand(analysis, prior: prior, profile: nil)
        }
        let best = analysis.repTelemetry.prefix(3).compactMap(\.concentricVelocity).max() ?? last
        let terminal = profile?.terminalVelocity.flatMap { $0 > 0.02 ? $0 : nil }
        // Someone who starts closer to their slowest speed loses less of it before they fail.
        let lossAtFailure = terminal.map { min(75, max(15, (1 - $0 / max(best, 0.05)) * 100)) } ?? prior.velocityLoss
        let byLoss = analysis.velocityLossPercent.map { Self.repsLeft(at: $0 / lossAtFailure) }

        if let terminal {
            let step = min(0.15, max(0.01, profile?.velocityPerRIR ?? prior.velocityPerRIR))
            let bySpeed = min(Self.mostRIR, max(0, (last - terminal) / step))
            let known = min(1, Double(profile?.calibrationCount ?? 0) / 4)
            let weight = byLoss == nil ? 1 : 0.5 + 0.25 * known
            let rir = bySpeed * weight + (byLoss ?? 0) * (1 - weight)
            // Two ways of looking at it that agree are worth more than either.
            let agreement = byLoss.map { 1 - min(1, abs($0 - bySpeed) / 4) } ?? 0.5
            return Guess(
                rir: rir, confidence: 0.5 + 0.2 * known + 0.2 * (agreement - 0.5), basis: .personalLVP,
                isAtLimit: last <= terminal * Tuning.atFailure || analysis.velocityLossPercent ?? 0 >= lossAtFailure
            )
        }
        if let byLoss, let loss = analysis.velocityLossPercent {
            return Guess(
                rir: byLoss, confidence: Self.confidence(reps: analysis.repTelemetry.count), basis: .velocityLoss,
                isAtLimit: loss >= lossAtFailure
            )
        }
        // One or two reps by somebody unknown: only their speed compared with what is usual.
        let rir = min(Self.mostRIR, max(0, (last - prior.terminalVelocity) / prior.velocityPerRIR))
        return Guess(rir: rir, confidence: 0.2, basis: .lowConfidence, isAtLimit: false)
    }

    // MARK: Lifts that do not

    private func fixedHand(
        _ analysis: SetEffortAnalysis, prior: ExerciseBiomechanicalGroup.Prior, profile: PersonalLVPProfile?
    ) -> Guess? {
        guard !analysis.repTelemetry.isEmpty else { return nil }
        let own = profile?.terminalDurationMultiplier.flatMap { $0 > 1.05 ? ($0 - 1) * 100 : nil }
        let growth = own ?? prior.durationGrowth
        // Twice as long is half as fast, so the two limits move together.
        let turnLoss = own.map { min(70, max(15, (1 - 1 / (1 + $0 / 100)) * 100)) } ?? prior.angularSpeedLoss
        let signs: [(share: Double, weight: Double)] = [
            analysis.concentricDurationGrowthPercent.map { (max(0, $0) / growth, 0.6) },
            analysis.angularSpeedLossPercent.map { ($0 / turnLoss, 0.4) },
        ].compactMap { $0 }
        guard !signs.isEmpty else {
            return Guess(rir: Self.mostRIR / 2, confidence: Tuning.leastConfidence, basis: .lowConfidence, isAtLimit: false)
        }
        let share = signs.reduce(0) { $0 + min(1.3, $1.share) * $1.weight } / signs.reduce(0) { $0 + $1.weight }
        let known = own == nil ? 0 : min(1, Double(profile?.calibrationCount ?? 0) / 4)
        let disagreement = signs.count == 2 ? min(1, abs(signs[0].share - signs[1].share)) : 0.5
        return Guess(
            rir: Self.repsLeft(at: share),
            confidence: Self.confidence(reps: analysis.repTelemetry.count) + 0.1 * known + (own == nil ? 0 : 0.05)
                - 0.15 * disagreement,
            basis: own == nil ? .fixedHandTempo : .personalLVP, isAtLimit: share >= 1
        )
    }

    // MARK: All together

    private func finished(_ guess: Guess, _ analysis: SetEffortAnalysis) -> RIREstimate {
        var guess = guess
        let grinder = analysis.grinderScore
        if analysis.repTelemetry.count >= 3 {
            // A grind means that hardly a rep was left, even if the speed held up. A smooth last rep that was slow
            // is less certain to have been the last one possible.
            if grinder >= 0.6 { guess.rir = max(0, guess.rir - (grinder - 0.5) * 2) }
            let agrees = (grinder >= 0.5) == (guess.rir <= 2)
            if guess.basis != .lowConfidence { guess.confidence += agrees ? 0.1 : -0.1 }
        }
        let isGrind = analysis.hasNewStickingPoint
            || analysis.peakTremorRatio ?? 0 > SetEffortAnalysis.clearTremor
        let reachedFailure = guess.isAtLimit && isGrind && analysis.isSlowdownGradual
            && !analysis.isLikelyIntentionalSlowTempo && guess.basis != .lowConfidence
        if reachedFailure {
            return RIREstimate(
                estimatedRIR: 0, confidence: max(0.75, guess.confidence), reachedFailure: true, basis: guess.basis
            )
        }
        if guess.isAtLimit, !analysis.isSlowdownGradual { guess.confidence -= 0.15 }
        if analysis.isLikelyIntentionalSlowTempo { guess.confidence = min(0.3, guess.confidence * 0.4) }
        let confidence = max(Tuning.leastConfidence, min(0.95, guess.confidence))
        return RIREstimate(
            estimatedRIR: (guess.rir * 10).rounded() / 10, confidence: confidence,
            basis: confidence < SetSnapshot.usableRIRConfidence ? .lowConfidence : guess.basis
        )
    }
}
