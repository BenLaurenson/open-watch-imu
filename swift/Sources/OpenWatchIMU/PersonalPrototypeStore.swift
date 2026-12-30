import Foundation
import os

/// What the app has learned about how this user performs each exercise: one average embedding per exercise,
/// matched by cosine similarity. Safe to use from any thread.
///
/// The store lives in memory. Load it with `replaceAll`, and save the snapshots that `confirm`, `correct` and
/// `teach` return.
public final class PersonalPrototypeStore: Sendable {
    public struct Match: Hashable, Sendable {
        public let exerciseId: String
        /// Cosine similarity, -1...1.
        public let similarity: Double
        /// Confirmed sets behind this prototype.
        public let sampleCount: Int
    }

    private enum Learning {
        /// Each new set replaces at least this share, so a prototype follows the last five or so sets and
        /// keeps up with changes in form.
        static let slowestRate = 0.2
        /// The user went out of their way to fix a wrong guess, so the set counts for more.
        static let correctionRate = 0.5
        static let teachingRate = 0.6
        /// How far a wrongly matched prototype is pushed away from the corrected set.
        static let repulsion = 0.15
        /// A set this different from its stored prototype was made with another technique or another version of
        /// the model. Averaging the two would match neither, so learning starts over from the new set.
        static let unrelated = 0.2
    }

    private let state: OSAllocatedUnfairLock<[MovementPrototypeSnapshot]>

    public init(prototypes: [MovementPrototypeSnapshot] = []) {
        state = OSAllocatedUnfairLock(initialState: Self.usable(prototypes))
    }

    /// Everything learned so far, sorted by exercise.
    public var prototypes: [MovementPrototypeSnapshot] {
        state.withLock { $0 }.sorted { ($0.exerciseId, $0.id.uuidString) < ($1.exerciseId, $1.id.uuidString) }
    }

    /// Confirmed sets for an exercise, for the "Calibrated (N Sets)" badge.
    public func sampleCount(for exerciseId: String) -> Int {
        state.withLock { stored in
            stored.filter { $0.exerciseId == exerciseId }.reduce(0) { $0 + $1.sampleCount }
        }
    }

    /// Replaces everything, for example with what the database or the paired device holds. Prototypes with a
    /// damaged embedding are dropped.
    public func replaceAll(_ prototypes: [MovementPrototypeSnapshot]) {
        let usable = Self.usable(prototypes)
        state.withLock { $0 = usable }
    }

    /// Forgets everything the user taught the app.
    public func resetCache() {
        state.withLock { $0 = [] }
    }

    // MARK: - Matching

    /// The closest exercises, best first, with at most one entry per exercise.
    public func matches(for embedding: [Float], limit: Int = .max) -> [Match] {
        guard let query = Self.unit(embedding) else { return [] }
        var best: [String: Match] = [:]
        for prototype in state.withLock({ $0 }) {
            let similarity = Embedding.cosineSimilarity(query, prototype.embedding)
            if similarity > best[prototype.exerciseId]?.similarity ?? -.infinity {
                best[prototype.exerciseId] = Match(
                    exerciseId: prototype.exerciseId, similarity: similarity, sampleCount: prototype.sampleCount
                )
            }
        }
        return Array(
            best.values
                .sorted { $0.similarity != $1.similarity ? $0.similarity > $1.similarity : $0.exerciseId < $1.exerciseId }
                .prefix(max(0, limit))
        )
    }

    // MARK: - Learning

    /// The user accepted the detected exercise.
    /// - Returns: The prototype to save, or nil when `embedding` is unusable.
    @discardableResult
    public func confirm(
        exerciseId: String, embedding: [Float], at date: Date = Date()
    ) -> MovementPrototypeSnapshot? {
        learn(exerciseId, embedding, minimumRate: Learning.slowestRate, at: date)?.first
    }

    /// The user changed `predictedId` to `confirmedId`. Pulls the right exercise toward this set and pushes the
    /// wrong one away if it was the closer match.
    /// - Returns: Every prototype that changed, starting with the confirmed exercise. Empty when `embedding` is
    ///   unusable.
    @discardableResult
    public func correct(
        from predictedId: String, to confirmedId: String, embedding: [Float], at date: Date = Date()
    ) -> [MovementPrototypeSnapshot] {
        learn(
            confirmedId, embedding, minimumRate: Learning.correctionRate,
            pushingAway: predictedId == confirmedId ? nil : predictedId, at: date
        ) ?? []
    }

    /// "Teach Exercise": one recorded set is enough to recognise a new or custom exercise.
    @discardableResult
    public func teach(
        exerciseId: String, embedding: [Float], at date: Date = Date()
    ) -> MovementPrototypeSnapshot? {
        learn(exerciseId, embedding, minimumRate: Learning.teachingRate, at: date)?.first
    }

    private func learn(
        _ exerciseId: String, _ embedding: [Float], minimumRate: Double,
        pushingAway wrongId: String? = nil, at date: Date
    ) -> [MovementPrototypeSnapshot]? {
        guard !exerciseId.isEmpty, let sample = Self.unit(embedding) else { return nil }
        return state.withLock { stored in
            func nearest(_ id: String) -> (index: Int, similarity: Double)? {
                stored.indices.filter { stored[$0].exerciseId == id }
                    .map { ($0, Embedding.cosineSimilarity(sample, stored[$0].embedding)) }
                    .max { $0.1 < $1.1 }
            }

            var changed: [MovementPrototypeSnapshot] = []
            let right = nearest(exerciseId)
            if let wrongId, let wrong = nearest(wrongId), wrong.similarity > max(0, right?.similarity ?? 0),
               let moved = Embedding.weightedMean([
                   (stored[wrong.index].embedding, 1), (sample, -Learning.repulsion),
               ]) {
                stored[wrong.index].embedding = moved
                stored[wrong.index].updatedAt = date
                changed.append(stored[wrong.index])
            }

            guard let right else {
                let new = MovementPrototypeSnapshot(exerciseId: exerciseId, embedding: sample, updatedAt: date)
                stored.append(new)
                return [new] + changed
            }
            if right.similarity < Learning.unrelated {
                stored[right.index].embedding = sample
                stored[right.index].sampleCount = 1
            } else {
                // A plain average while there are few sets, then an exponential one.
                let rate = max(minimumRate, 1 / Double(stored[right.index].sampleCount + 1))
                let blend = [(stored[right.index].embedding, 1 - rate), (sample, rate)]
                stored[right.index].embedding = Embedding.weightedMean(blend) ?? sample
                stored[right.index].sampleCount += 1
            }
            stored[right.index].updatedAt = date
            return [stored[right.index]] + changed
        }
    }

    private static func unit(_ embedding: [Float]) -> [Float]? {
        embedding.count == Embedding.dimension ? Embedding.normalized(embedding) : nil
    }

    private static func usable(_ prototypes: [MovementPrototypeSnapshot]) -> [MovementPrototypeSnapshot] {
        prototypes.compactMap { prototype in
            guard !prototype.exerciseId.isEmpty, let embedding = unit(prototype.embedding) else { return nil }
            var copy = prototype
            copy.embedding = embedding
            copy.sampleCount = max(1, prototype.sampleCount)
            return copy
        }
    }
}
