import Foundation

/// Combines the evidence for each exercise into one ranked list.
struct ExerciseRanking {
    struct Candidate: Hashable {
        let exerciseId: String
        /// Share of the total score, 0...1.
        let share: Double
    }

    /// Best first.
    let candidates: [Candidate]
    /// 0...1. At most 0.5 when nothing about the motion itself supports the top candidate.
    let confidence: Double

    private enum Weight {
        /// Every candidate starts with this much, so the routine can decide when the motion says nothing.
        static let floor = 0.02
        /// Most the user's own prototypes can count for against the base classifier.
        static let prototypes = 0.6
        /// Similarity at which a prototype starts to count, and at which it counts fully.
        static let similarity = 0.6 ... 0.9
        /// How sharply similarity differences separate exercises.
        static let temperature = 0.05
        /// Boost for the next exercise in the routine. Each later one gets 0.7 of the one before.
        static let nextInRoutine = 1.5
        static let routineDecay = 0.7
        static let sameAsLastSet = 0.5
        static let establishedSuperset = 1.5
        static let possibleSuperset = 0.5
        /// Boost and own evidence for the exercises that fit a hand holding the floor or a bar.
        static let posture = 0.5
        static let postureEvidence = 0.1
        /// Radians between the forearm and the vertical from which the direction of the lean is certain.
        static let leastLean = 0.1
        /// How sharply that direction separates push-ups from dips.
        static let directionScale = 0.1
        /// A window that cannot decide between exercises still counts a little.
        static let leastSharpness = 0.1
        /// A classifier this sure of an exercise is not second-guessed.
        static let confident = 0.65
        /// Metres per second. Up to the first the hand above the elbow certainly holds a bar that does not move, and
        /// from the second it may not. Real pull-ups stay below 0.06, and presses and pulldowns start at 0.13.
        static let heldBar = 0.07 ... 0.1
        /// What is left of an exercise that does not go with a held bar.
        static let leastPossible = 0.05
    }

    /// - Parameters:
    ///   - classProbabilities: From the base classifier. Empty when it cannot name exercises.
    ///   - matches: From the user's prototypes, best first.
    ///   - priorExerciseIds: What the routine expects, next exercise first.
    ///   - recentExerciseIds: Exercises of the sets already logged, oldest first.
    ///   - fixedHand: How the arm was held, when the hand stayed put during the set.
    init(
        classProbabilities: [String: Double],
        matches: [PersonalPrototypeStore.Match],
        priorExerciseIds: [String],
        recentExerciseIds: [String],
        fixedHand: RepCounter.FixedHandPosture? = nil
    ) {
        let named = classProbabilities.filter { $0.key != InferenceOutput.nullLabel && $0.value.isFinite && $0.value > 0 }
        let total = named.values.reduce(0, +)
        let possible = Self.reassigned(named, holdingBar: Self.holdsBar(fixedHand))
        let base = total > 0 ? possible.mapValues { $0 / total } : [:]

        var personal: [String: Double] = [:]
        var trust = 0.0
        if let best = matches.first {
            let range = Weight.similarity
            trust = min(1, max(0, (best.similarity - range.lowerBound) / (range.upperBound - range.lowerBound)))
            let likelihoods = matches.map { exp(($0.similarity - best.similarity) / Weight.temperature) }
            let sum = likelihoods.reduce(0, +)
            for (match, likelihood) in zip(matches, likelihoods) {
                personal[match.exerciseId] = trust * likelihood / sum
            }
        }
        let personalWeight = base.isEmpty ? 1 : Weight.prototypes
        let trusted = personal.values.reduce(0, +) * personalWeight

        let boosts = Self.boosts(routine: priorExerciseIds, recent: recentExerciseIds)
        // What the user taught the app and a sure classifier both know more than the posture does, unless the posture
        // rules out what the classifier is sure of.
        let known = Set(base.keys).union(personal.keys).union(boosts.keys)
        let postures = possible.values.max() ?? 0 > Weight.confident
            ? [:] : Self.postures(fixedHand, among: known).mapValues { $0 * (1 - trust) }
        let evidence = { (id: String) in
            let motion = base[id, default: 0] * (1 - trusted) + personal[id, default: 0] * personalWeight
            let posture = postures[id, default: 0]
            return motion * (1 + Weight.posture * posture) + Weight.postureEvidence * posture
        }
        let scores = known.union(postures.keys)
            .map { id in (id: id, score: (evidence(id) + Weight.floor) * (1 + boosts[id, default: 0])) }
            // Ties break by name so the same motion always gives the same answer.
            .sorted { $0.score != $1.score ? $0.score > $1.score : $0.id < $1.id }
        let sum = scores.reduce(0) { $0 + $1.score }
        candidates = scores.map { Candidate(exerciseId: $0.id, share: $0.score / sum) }

        guard let top = candidates.first else {
            confidence = 0
            return
        }
        let support = max(possible[top.exerciseId, default: 0], personal[top.exerciseId, default: 0])
        confidence = min(1, top.share * (0.5 + 0.5 * min(1, support)))
    }

    // MARK: - Windows of a set

    /// How much one window says about which exercise a set is, 0...1.
    ///
    /// The first and last windows still hold a part of unracking or standing up. A window whose probability is
    /// spread over many exercises, or that sees mostly "no exercise", caught a pause or a change of direction.
    /// - Parameter core: Share of the window that lies within the set, 0...1.
    static func weight(of output: InferenceOutput, core: Double = 1) -> Double {
        let named = output.classProbabilities.filter { $0.key != InferenceOutput.nullLabel && $0.value > 0 }.values
        let total = named.reduce(0, +)
        guard total > 0 else { return output.activeProbability * core }
        let entropy = named.count < 2 ? 0
            : -named.reduce(0) { $0 + $1 / total * log($1 / total) } / log(Double(named.count))
        let sharpness = max(Weight.leastSharpness, 1 - entropy)
        return output.activeProbability * core * min(1, total) * sharpness * sharpness
    }

    /// Weighted average of what the model made of several windows.
    struct Pool {
        private var probabilities: [String: Double] = [:]
        private var sum: [Float] = []
        private var total = 0.0

        mutating func add(_ output: InferenceOutput, core: Double = 1) {
            let weight = ExerciseRanking.weight(of: output, core: core)
            guard weight > 0 else { return }
            total += weight
            for (id, probability) in output.classProbabilities { probabilities[id, default: 0] += probability * weight }
            guard output.embedding.count == Embedding.dimension else { return }
            if sum.isEmpty { sum = [Float](repeating: 0, count: Embedding.dimension) }
            for i in sum.indices { sum[i] += output.embedding[i] * Float(weight) }
        }

        /// Empty when no window could name an exercise.
        var classProbabilities: [String: Double] { total > 0 ? probabilities.mapValues { $0 / total } : [:] }
        /// L2-normalised. Nil when no window had one.
        var embedding: [Float]? { Embedding.normalized(sum) }
    }

    private static func boosts(routine: [String], recent: [String]) -> [String: Double] {
        var boosts: [String: Double] = [:]
        func raise(_ id: String, to value: Double) {
            guard !id.isEmpty else { return }
            boosts[id] = max(boosts[id, default: 0], value)
        }
        var boost = Weight.nextInRoutine
        for id in routine where boosts[id] == nil {
            raise(id, to: boost)
            boost *= Weight.routineDecay
        }
        guard let last = recent.last else { return boosts }
        raise(last, to: Weight.sameAsLastSet)
        // Sets that alternate A-B-A make B the likely next one. A single A-B only hints at it.
        if recent.count >= 2 {
            let previous = recent[recent.count - 2]
            if previous != last {
                let isEstablished = recent.count >= 3 && recent[recent.count - 3] == last
                raise(previous, to: isEstablished ? Weight.establishedSuperset : Weight.possibleSuperset)
            }
        }
        return boosts
    }

    /// How well exercises fit an arm whose hand holds the floor or a bar, 0...1.
    ///
    /// Gravity along the forearm tells hanging from support. Among the supports, the back of the hand faces
    /// forward in a push-up and to the side in a dip, so only in a push-up does leaning over the hands tip gravity
    /// away from the watch face. How far it tips depends on how deep the reps are and where the hands stand, so only
    /// the direction counts: gravity's Z as a share of all that is not along the forearm. In the validation recordings
    /// that is -0.04 to -0.84 in push-ups and +0.13 to +0.88 in all but one set of dips.
    private static func postures(
        _ fixedHand: RepCounter.FixedHandPosture?, among known: Set<String>
    ) -> [String: Double] {
        guard let fixedHand else { return [:] }
        // Fades out towards the slowest presses and pulldowns, where the hand does travel.
        let planted = min(1, max(0, (0.15 - fixedHand.linearSpeed) / 0.05))
        let gravity = fixedHand.meanGravity
        if fixedHand.isHanging { return fit(planted, "pull-up", or: hanging, among: known) }
        guard gravity.x > 0.6 else { return [:] }
        // A forearm that hardly leans has no direction to speak of.
        let direction = gravity.z / max((gravity.y * gravity.y + gravity.z * gravity.z).squareRoot(), Weight.leastLean)
        let pushUp = 1 / (1 + exp(direction / Weight.directionScale))
        return fit(planted * pushUp, "push-up", or: ["push-up"], among: known)
            .merging(fit(planted * (1 - pushUp), "tricep-dip", or: ["-dip"], among: known)) { max($0, $1) }
    }

    private static let hanging = ["pull-up", "chin-up"]

    private static func hangs(_ exerciseId: String) -> Bool { hanging.contains(where: exerciseId.hasSuffix) }

    /// How certain it is that the hand holds a bar above the lifter that stays where it is, 0...1.
    private static func holdsBar(_ fixedHand: RepCounter.FixedHandPosture?) -> Double {
        guard let fixedHand, fixedHand.isHanging else { return 0 }
        let limits = Weight.heldBar
        return min(1, max(0, (limits.upperBound - fixedHand.linearSpeed) / (limits.upperBound - limits.lowerBound)))
    }

    /// No press or pulldown leaves the hand where it is, however sure the classifier is of one. When the hand holds a
    /// bar, what it gave to those belongs to the pull-up. A little stays, so that the user can still pick them.
    /// - Parameter certainty: 0...1
    private static func reassigned(_ named: [String: Double], holdingBar certainty: Double) -> [String: Double] {
        guard certainty > 0, !named.isEmpty else { return named }
        let pullUp = named.filter { hangs($0.key) }.max { ($0.value, $1.key) < ($1.value, $0.key) }?.key ?? "pull-up"
        var result = named
        for (id, probability) in named where !hangs(id) {
            let moved = probability * certainty * (1 - Weight.leastPossible)
            result[id] = probability - moved
            result[pullUp, default: 0] += moved
        }
        return result
    }

    /// Gives `value` to the common exercise and to its variants that are already in play, such as the chin-up a
    /// routine expects.
    private static func fit(
        _ value: Double, _ exerciseId: String, or variants: [String], among known: Set<String>
    ) -> [String: Double] {
        var result = [exerciseId: value]
        for id in known where variants.contains(where: id.hasSuffix) { result[id] = value }
        return result
    }
}
