import Foundation
import os

// MARK: - Reading a profile

extension PersonalLVPProfile {
    enum Fit {
        /// Days that count, and after how many an observation has lost two thirds of its weight.
        static let window = 60.0
        static let fading = 30.0
        /// The sensors' own guesses count for less than sets the user rated.
        static let unconfirmed = 0.7
        static let leastObservations = 3
        /// How far the weights must lie apart to show a slope, as a share of their average.
        static let leastSpread = 0.05
        /// Without a slope, only sets at nearly the same weight say what to expect.
        static let sameWeight = 0.03
        /// Hours. Sets of the workout in progress are what today is measured by, not what it is compared with.
        static let currentWorkout = 6.0
    }

    /// Straight line through the speed at each weight over the last 60 days. Nil when the weights hardly differ, or
    /// when heavier sets were not slower.
    static func fit(_ observations: [LVPObservation], now: Date) -> (slope: Double, intercept: Double)? {
        let recent = Self.recent(observations, now: now)
        guard recent.count >= Fit.leastObservations else { return nil }
        let total = recent.reduce(0) { $0 + $1.weight }
        let load = recent.reduce(0) { $0 + $1.weight * $1.observation.weightKg } / total
        let speed = recent.reduce(0) { $0 + $1.weight * $1.observation.rep1Velocity } / total
        let spread = recent.reduce(0) { $0 + $1.weight * pow($1.observation.weightKg - load, 2) }
        guard load > 0, (spread / total).squareRoot() >= load * Fit.leastSpread else { return nil }
        let slope = recent.reduce(0) {
            $0 + $1.weight * ($1.observation.weightKg - load) * ($1.observation.rep1Velocity - speed)
        } / spread
        guard slope < 0, slope.isFinite else { return nil }
        return (slope, speed - slope * load)
    }

    private static func recent(
        _ observations: [LVPObservation], now: Date
    ) -> [(observation: LVPObservation, weight: Double)] {
        observations.compactMap { observation in
            let age = max(0, now.timeIntervalSince(observation.date) / 86_400)
            guard age <= Fit.window, observation.weightKg > 0, observation.rep1Velocity > 0 else { return nil }
            return (observation, exp(-age / Fit.fading) * (observation.isConfirmed ? 1 : Fit.unconfirmed))
        }
    }

    /// Speed of the first rep to expect at a weight, in metres per second. Nil with fewer than three sets to go by.
    public func expectedVelocity(atWeightKg weightKg: Double, now: Date = Date()) -> Double? {
        guard weightKg.isFinite, weightKg > 0 else { return nil }
        let earlier = observations.filter { now.timeIntervalSince($0.date) > Fit.currentWorkout * 3600 }
        // Early on the current workout is all there is.
        let known = Self.recent(earlier, now: now).count >= Fit.leastObservations ? earlier : observations
        if let line = Self.fit(known, now: now) {
            let speed = line.intercept + line.slope * weightKg
            return speed > 0.02 ? speed : nil
        }
        let same = Self.recent(known, now: now).filter {
            abs($0.observation.weightKg - weightKg) <= weightKg * Fit.sameWeight
        }
        guard same.count >= Fit.leastObservations else { return nil }
        return same.reduce(0) { $0 + $1.weight * $1.observation.rep1Velocity } / same.reduce(0) { $0 + $1.weight }
    }

    /// How much faster than usual a weight moves today, in percent. Positive is a good day. Nil with fewer than three
    /// sets to compare with.
    public func readinessPercent(weightKg: Double, rep1Velocity: Double, now: Date = Date()) -> Double? {
        guard rep1Velocity.isFinite, rep1Velocity > 0,
              let expected = expectedVelocity(atWeightKg: weightKg, now: now) else { return nil }
        return ((rep1Velocity / expected - 1) * 1000).rounded() / 10
    }

    /// How much faster than usual the weights moved in the sets from `start` to `end`, in percent, compared with the 60
    /// days before. Nil without speeds from both.
    func speedChangePercent(from start: Date, to end: Date) -> Double? {
        var before = self
        before.observations = observations.filter { $0.date < start }
        let changes = observations.filter { start ... max(start, end) ~= $0.date }.compactMap {
            before.readinessPercent(weightKg: $0.weightKg, rep1Velocity: $0.rep1Velocity, now: start)
        }
        return changes.isEmpty ? nil : (MotionSignal.mean(changes) * 10).rounded() / 10
    }

    /// Today's one-rep max: the weight that would move at the user's slowest possible speed, if it goes on slowing down
    /// with every kilogram as it usually does. Nil until failure and the slope are known.
    public func estimatedOneRepMaxKg(weightKg: Double, rep1Velocity: Double) -> Double? {
        guard let terminalVelocity, let loadVelocitySlope, loadVelocitySlope < 0,
              weightKg.isFinite, weightKg > 0, rep1Velocity.isFinite, rep1Velocity > 0 else { return nil }
        // The weight was lifted, so the maximum is at least that.
        return min(weightKg * 4, max(weightKg, weightKg + (terminalVelocity - rep1Velocity) / loadVelocitySlope))
    }
}

// MARK: - Store

/// Load-velocity profiles of every exercise, learned from finished sets. Safe to use from any thread.
///
/// The store lives in memory. Load it with `replaceAll`, and save the profile that `recordSet` returns.
public final class PersonalLVPStore: Sendable {
    private enum Learning {
        /// Share of the old value that a set replaces, by the reps the user had left. Failure shows the speed at
        /// failure itself. Everything else is worked out from it, and three can also mean six.
        static func rate(rir: Double) -> Double { rir < 0.5 ? 0.5 : rir < 1.5 ? 0.35 : rir < 2.5 ? 0.25 : 0 }
        static let slopeRate = 0.3
        /// Metres per second, and times the length of a fresh rep.
        static let terminalVelocity = 0.03 ... 1.2
        static let velocityPerRIR = 0.01 ... 0.15
        static let durationMultiplier = 1.1 ... 4.0
    }

    private let state: OSAllocatedUnfairLock<[String: PersonalLVPProfile]>

    public init(profiles: [PersonalLVPProfile] = []) {
        state = OSAllocatedUnfairLock(initialState: Self.usable(profiles))
    }

    /// Everything learned so far, sorted by exercise.
    public var profiles: [PersonalLVPProfile] {
        state.withLock { $0 }.values.sorted { $0.exerciseId < $1.exerciseId }
    }

    /// The same by exercise id, as the engines take it.
    public var profilesById: [String: PersonalLVPProfile] { state.withLock { $0 } }

    public func profile(for exerciseId: String) -> PersonalLVPProfile? { state.withLock { $0[exerciseId] } }

    /// Replaces everything, for example with what the database or the paired device holds.
    public func replaceAll(_ profiles: [PersonalLVPProfile]) {
        let usable = Self.usable(profiles)
        state.withLock { $0 = usable }
    }

    /// Forgets everything.
    public func resetCache() { state.withLock { $0 = [:] } }

    // MARK: Learning

    /// Learns from a finished set.
    ///
    /// Without a rating from the user, and without failure, only the speed at this weight is remembered. The sensors'
    /// own guess never teaches the speed at failure, because the profile would then confirm itself.
    ///
    /// Call it once per set. When the user rates a set that was already recorded, call it again with the same `date`:
    /// the first entry is replaced.
    /// - Parameters:
    ///   - weightKg: 0 for bodyweight.
    ///   - confirmedRIR: What the user said. 3 stands for three or more.
    ///   - reachedFailure: The user or the sensors say that no other rep was possible.
    /// - Returns: The profile to save, or nil when the set taught nothing.
    @discardableResult
    public func recordSet(
        exerciseId: String,
        weightKg: Double,
        analysis: SetEffortAnalysis,
        confirmedRIR: Double? = nil,
        reachedFailure: Bool = false,
        at date: Date = Date()
    ) -> PersonalLVPProfile? {
        guard !exerciseId.isEmpty else { return nil }
        let confirmed = confirmedRIR.flatMap { $0.isFinite ? max(0, $0) : nil }
        let rir = reachedFailure ? 0 : confirmed
        return state.withLock { stored in
            var profile = stored[exerciseId] ?? PersonalLVPProfile(exerciseId: exerciseId, updatedAt: date)
            let isRepeat = profile.observations.contains { $0.date == date && $0.isConfirmed }
            var hasLearned = false

            // A slow tempo on purpose says nothing about how fast the weight could have moved.
            let isMeasured = !analysis.isLikelyIntentionalSlowTempo
            if isMeasured, let rir, !isRepeat, Self.calibrate(&profile, with: analysis, rir: rir) {
                profile.calibrationCount += 1
                hasLearned = true
            }
            if isMeasured, weightKg.isFinite, weightKg > 0,
               let speed = analysis.rep1Velocity, speed.isFinite, speed > 0 {
                profile.observations.removeAll { $0.date == date }
                profile.observations.append(LVPObservation(
                    date: date, weightKg: weightKg, rep1Velocity: speed,
                    estimatedRIR: rir ?? RIREstimator().estimate(
                        analysis, exerciseId: exerciseId, profile: stored[exerciseId]
                    )?.estimatedRIR,
                    isConfirmed: rir != nil
                ))
                profile.observations.sort { $0.date < $1.date }
                profile.observations = Array(profile.observations.suffix(PersonalLVPProfile.maximumObservations))
                hasLearned = true
            }
            guard hasLearned else { return nil }
            let line = PersonalLVPProfile.fit(profile.observations, now: date)
            profile.loadVelocitySlope = line?.slope
            profile.loadVelocityIntercept = line?.intercept
            profile.updatedAt = max(profile.updatedAt, date)
            stored[exerciseId] = profile
            return profile
        }
    }

    /// Moves the speed or the tempo at failure towards what a rated set shows.
    /// - Returns: False when the set shows neither.
    private static func calibrate(
        _ profile: inout PersonalLVPProfile, with analysis: SetEffortAnalysis, rir: Double
    ) -> Bool {
        func moved(_ old: Double?, to new: Double, rate: Double) -> Double {
            old.map { $0 + (new - $0) * rate } ?? new
        }
        let rate = Learning.rate(rir: rir)
        var hasLearned = false

        if !analysis.isFixedHand, let last = analysis.lastRepVelocity {
            let prior = ExerciseBiomechanicalGroup(exerciseId: profile.exerciseId).prior
            let step = profile.velocityPerRIR ?? prior.velocityPerRIR
            let shown = min(Learning.terminalVelocity.upperBound, max(Learning.terminalVelocity.lowerBound, last - rir * step))
            // How much each of the last reps cost is what each rep still left would have cost.
            let speeds = analysis.repTelemetry.compactMap(\.concentricVelocity)
            if rir < 2.5, speeds.count >= 4 {
                let cost = (speeds[speeds.count - 4] + speeds[speeds.count - 3] - speeds[speeds.count - 2] - last) / 4
                if Learning.velocityPerRIR ~= cost {
                    profile.velocityPerRIR = moved(step, to: cost, rate: Learning.slopeRate)
                }
            }
            if rate > 0 {
                profile.terminalVelocity = moved(profile.terminalVelocity, to: shown, rate: rate)
                hasLearned = true
            } else if let known = profile.terminalVelocity, shown < known {
                // At least three were left at this speed, so failure must be slower than thought.
                profile.terminalVelocity = moved(known, to: shown, rate: 0.25)
                hasLearned = true
            }
        }

        if let growth = analysis.concentricDurationGrowthPercent, growth > 5, rate > 0 {
            // Below failure only part of the slowdown shows.
            let whole = growth / max(0.3, RIREstimator.share(at: rir))
            let shown = min(Learning.durationMultiplier.upperBound, max(Learning.durationMultiplier.lowerBound, 1 + whole / 100))
            profile.terminalDurationMultiplier = moved(profile.terminalDurationMultiplier, to: shown, rate: rate)
            hasLearned = true
        }
        return hasLearned
    }

    // MARK: Today

    /// How much faster than usual a weight moves today, in percent: 9.5 is a good day, -11 a tired one. Nil with fewer
    /// than three sets to compare with.
    public func dailyReadinessPercent(
        exerciseId: String, weightKg: Double, rep1Velocity: Double, now: Date = Date()
    ) -> Double? {
        profile(for: exerciseId)?.readinessPercent(weightKg: weightKg, rep1Velocity: rep1Velocity, now: now)
    }

    /// Today's one-rep max from the speed of one set. Nil until failure and at least three sets at different weights
    /// are known.
    public func estimatedOneRepMaxKg(exerciseId: String, weightKg: Double, rep1Velocity: Double) -> Double? {
        profile(for: exerciseId)?.estimatedOneRepMaxKg(weightKg: weightKg, rep1Velocity: rep1Velocity)
    }

    private static func usable(_ profiles: [PersonalLVPProfile]) -> [String: PersonalLVPProfile] {
        Dictionary(
            profiles.filter { !$0.exerciseId.isEmpty }.map { ($0.exerciseId, $0) },
            uniquingKeysWith: { $0.updatedAt >= $1.updatedAt ? $0 : $1 }
        )
    }
}
