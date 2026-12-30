import Foundation

/// What a model sees at once.
public enum InferenceWindow {
    /// 2.56 s at 50 Hz.
    public static let sampleCount = 128
    /// New samples between two windows, 0.5 s.
    public static let hop = 25
    static let seconds = Double(sampleCount) / IMUSample.sampleRate
}

public struct InferenceOutput: Hashable, Sendable {
    /// The label for "not an exercise". Never a candidate.
    public static let nullLabel = "null"

    /// Probability that the user is lifting rather than resting or moving about, 0...1.
    public let activeProbability: Double
    /// Exercise id to probability. May include `nullLabel`. Empty when the backend cannot name exercises.
    public let classProbabilities: [String: Double]
    /// 64 values, L2-normalised. Empty when the window has no usable motion.
    public let embedding: [Float]

    public init(activeProbability: Double, classProbabilities: [String: Double], embedding: [Float]) {
        self.activeProbability = activeProbability.isFinite ? min(1, max(0, activeProbability)) : 0
        self.classProbabilities = classProbabilities
        self.embedding = embedding
    }
}

public enum InferenceError: Error, Equatable, Sendable {
    case wrongSampleCount(Int)
    case missingResource(String)
    /// The model does not match docs/CONTRACT_V2_MOTION_SYNC.md.
    case contractMismatch(String)
}

/// Turns one window of motion into an activity probability, class probabilities and an embedding.
///
/// Embeddings from different backends are not comparable, so prototypes learned with one mean nothing to another.
public protocol ExerciseInferenceBackend: Sendable {
    /// - Parameter window: Exactly `InferenceWindow.sampleCount` samples in the canonical wrist frame.
    func infer(_ window: [IMUSample]) throws -> InferenceOutput
}

// MARK: - Heuristic backend

/// Describes motion with fixed signal features instead of a trained model.
///
/// It tells lifting from rest and gives each movement a repeatable embedding, which is enough for "Teach
/// Exercise", unit tests and the simulator. It knows no exercises, so `classProbabilities` is always empty.
public struct SpectralHeuristicBackend: ExerciseInferenceBackend {
    public init() {}

    public func infer(_ window: [IMUSample]) throws -> InferenceOutput {
        guard window.count == InferenceWindow.sampleCount else {
            throw InferenceError.wrongSampleCount(window.count)
        }
        guard window.allSatisfy(\.isFinite) else {
            return InferenceOutput(activeProbability: 0, classProbabilities: [:], embedding: [])
        }
        let features = WindowFeatures(window)
        return InferenceOutput(
            activeProbability: features.activeProbability, classProbabilities: [:], embedding: features.embedding
        )
    }
}

private struct WindowFeatures {
    /// DFT bins per frequency band. One bin is 0.39 Hz, so the bands cover 0.4...3.1 Hz.
    private static let bands: [ClosedRange<Int>] = [1 ... 1, 2 ... 2, 3 ... 3, 4 ... 5, 6 ... 8]

    /// Cosine and sine of each bin under a Hann window.
    private static let basis: [(cos: [Double], sin: [Double])] = (0 ... 8).map { bin in
        let count = InferenceWindow.sampleCount
        let steps = (0 ..< count).map { 2 * Double.pi * Double($0) / Double(count) }
        let hann = steps.map { (1 - cos($0)) / 2 }
        return (
            zip(steps, hann).map { cos($0 * Double(bin)) * $1 },
            zip(steps, hann).map { sin($0 * Double(bin)) * $1 }
        )
    }

    let activeProbability: Double
    let embedding: [Float]

    init(_ window: [IMUSample]) {
        // Acceleration in g and rotation in units of 5 rad/s are about equally strong during a lift.
        let channels: [[Double]] = [\IMUSample.ax, \.ay, \.az].map { path in window.map { Double($0[keyPath: path]) } }
            + [\IMUSample.gx, \.gy, \.gz].map { path in window.map { Double($0[keyPath: path]) / 5 } }
        let centred = channels.map { channel in
            let mean = MotionSignal.mean(channel)
            return channel.map { $0 - mean }
        }
        let gravity = window.map { SIMD3<Double>($0.gravity).normalized }
        let meanGravity = gravity.reduce(.zero, +) / Double(gravity.count)
        let tilt = gravity.map { $0 - meanGravity }

        activeProbability = Self.activeProbability(window, centred: centred, tilt: tilt)

        let level = centred.map { MotionSignal.rms($0) }
        let total = level.reduce(0) { $0 + $1 * $1 }.squareRoot()
        guard total > 1e-4 else {
            // A resting arm still has an orientation.
            embedding = Embedding.normalized(
                [meanGravity.x, meanGravity.y, meanGravity.z].map(Float.init)
                    + [Float](repeating: 0, count: Embedding.dimension - 3)
            ) ?? []
            return
        }

        // Blocks are weighted by how well they separate exercises. Shares are centred on their average,
        // because features that are always positive would make every pair of movements look alike.
        var features: [Double] = [meanGravity.x, meanGravity.y, meanGravity.z]
        features += [
            tilt.map { $0.x * $0.x }, tilt.map { $0.y * $0.y }, tilt.map { $0.z * $0.z },
        ].map { MotionSignal.mean($0).squareRoot() }
        features += [
            tilt.map { $0.x * $0.y }, tilt.map { $0.x * $0.z }, tilt.map { $0.y * $0.z },
        ].map { 2 * MotionSignal.mean($0) }
        features += level.map { ($0 / total - 0.35) }

        for (channel, strength) in zip(centred, level) {
            let power = Self.bands.map { band in band.reduce(0) { $0 + Self.power(of: channel, bin: $1) } }
            let sum = max(power.reduce(0, +), 1e-12)
            features += power.map { ($0 / sum - 0.2) * 0.5 * strength / total }
        }
        for row in 0 ..< 6 {
            for column in row + 1 ..< 6 {
                let product = zip(centred[row], centred[column]).reduce(0) { $0 + $1.0 * $1.1 }
                features.append(product / Double(window.count) / (total * total) * 1.5)
            }
        }
        let linear = (level[0] * level[0] + level[1] * level[1] + level[2] * level[2]).squareRoot()
        let angular = (level[3] * level[3] + level[4] * level[4] + level[5] * level[5]).squareRoot()
        features += [
            (linear - angular) / (linear + angular) * 0.5,
            max(-1, min(1, log10(total / 0.15))) * 0.3,
            MotionSignal.rms(window.map(\.verticalAcceleration)) / max(linear, 1e-6) * 0.3 - 0.15,
            max(-1, min(1, log10(max(angular, 1e-4) / 0.15))) * 0.3,
        ]
        embedding = Embedding.normalized(features.map(Float.init)) ?? []
    }

    private static func power(of channel: [Double], bin: Int) -> Double {
        let basis = basis[bin]
        var re = 0.0, im = 0.0
        for i in channel.indices {
            re += channel[i] * basis.cos[i]
            im += channel[i] * basis.sin[i]
        }
        return re * re + im * im
    }

    /// High when the wrist moves with the speed and smoothness of a lift, or when the forearm rocks as slowly and
    /// smoothly as in a push-up or pull-up.
    private static func activeProbability(
        _ window: [IMUSample], centred: [[Double]], tilt: [SIMD3<Double>]
    ) -> Double {
        let step = 1 / IMUSample.sampleRate
        let speed = centred.enumerated().reduce(0) { sum, item in
            let velocity: [Double]
            if item.offset < 3 {
                let raw = MotionSignal.cumulativeIntegral(
                    item.element.map { $0 * MotionSignal.metresPerSecondSquaredPerG }, step: step
                )
                let mean = MotionSignal.mean(raw)
                velocity = raw.map { $0 - mean }
            } else {
                velocity = item.element.map { $0 * 5 * WristMotion.handRadius }
            }
            let level = MotionSignal.rms(velocity)
            return sum + level * level
        }.squareRoot()
        // Half likely at 0.09 m/s, which is a slow strict press.
        let moving = 1 / (1 + exp(-(speed - 0.09) / 0.018))

        // Knocks, typing and vibration put most of their energy above the frequencies people lift at.
        let slow = centred.reduce(0) { sum, channel in sum + (1 ... 8).reduce(0) { $0 + power(of: channel, bin: $1) } }
        // Spectral power of a Hann-windowed signal summed over all bins, from its variance.
        let scale = Double(window.count) * Double(window.count) * 3 / 16
        let all = centred.reduce(0) { $0 + pow(MotionSignal.rms($1), 2) } * scale
        let smoothness = all > 0 ? min(1, slow / all) : 0
        let smooth = 1 / (1 + exp(-(smoothness - 0.35) / 0.08))

        let motion = WristMotion(window)
        let walking = motion.isWalking(over: 0 ..< motion.timestamps.count, armSwing: nil)
        return max(moving * smooth, rocking(tilt)) * (walking ? 0.2 : 1)
    }

    /// High when gravity swings through at least 6 degrees at the pace of reps, 0.4...1.6 Hz. The hand holds the
    /// floor or a bar in push-ups and pull-ups, so its speed stays below that of a lift.
    private static func rocking(_ tilt: [SIMD3<Double>]) -> Double {
        let channels = (0 ..< 3).map { axis in tilt.map { $0[axis] } }
        let variance = channels.reduce(0) { $0 + pow(MotionSignal.rms($1), 2) }
        // A 6 degree swing has an RMS of 0.037 g.
        let level = 1 / (1 + exp(-(variance.squareRoot() - 0.03) / 0.004))
        let slow = channels.reduce(0) { sum, channel in sum + (1 ... 4).reduce(0) { $0 + power(of: channel, bin: $1) } }
        let all = variance * Double(tilt.count) * Double(tilt.count) * 3 / 16
        return all > 0 ? level * 1 / (1 + exp(-(min(1, slow / all) - 0.35) / 0.08)) : 0
    }
}
