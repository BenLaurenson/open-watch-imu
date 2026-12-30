import Foundation
import os
#if canImport(CoreML)
import CoreML

/// Runs the bundled `ExerciseEncoder` model. Inputs, outputs and labels follow
/// docs/CONTRACT_V2_MOTION_SYNC.md, section 2.
public final class CoreMLInferenceBackend: ExerciseInferenceBackend {
    public static let modelName = "ExerciseEncoder"
    public static let labelsName = "class_labels"

    /// Output order of the classifier. Index 0 is `InferenceOutput.nullLabel`.
    public let labels: [String]
    /// `MLModel` must not run two predictions at once.
    private let model: OSAllocatedUnfairLock<MLModel>

    /// Loads the model that Xcode compiled into the app.
    public convenience init(bundle: Bundle = .main) throws {
        guard let labels = bundle.url(forResource: Self.labelsName, withExtension: "json") else {
            throw InferenceError.missingResource("\(Self.labelsName).json")
        }
        guard let model = ["mlmodelc", "mlpackage"].lazy
            .compactMap({ bundle.url(forResource: Self.modelName, withExtension: $0) }).first
        else { throw InferenceError.missingResource("\(Self.modelName).mlmodelc") }
        try self.init(modelURL: model, labelsURL: labels)
    }

    /// - Parameter modelURL: A compiled `.mlmodelc`, or a `.mlpackage` on platforms that can compile one.
    public init(modelURL: URL, labelsURL: URL) throws {
        labels = try JSONDecoder().decode([String].self, from: Data(contentsOf: labelsURL))
        guard labels.first == InferenceOutput.nullLabel, Set(labels).count == labels.count else {
            throw InferenceError.contractMismatch(
                "class_labels.json must list unique labels and start with \"\(InferenceOutput.nullLabel)\""
            )
        }
        let configuration = MLModelConfiguration()
        // A workout runs in the background for an hour. The Neural Engine and CPU use far less power than the
        // GPU for a model this small.
        configuration.computeUnits = .cpuAndNeuralEngine
        let loaded = try MLModel(contentsOf: Self.compiled(modelURL), configuration: configuration)
        try Self.validate(loaded.modelDescription, labelCount: labels.count)
        model = OSAllocatedUnfairLock(uncheckedState: loaded)
    }

    public func infer(_ window: [IMUSample]) throws -> InferenceOutput {
        let count = InferenceWindow.sampleCount
        guard window.count == count else { throw InferenceError.wrongSampleCount(window.count) }

        // Channel-first: every value of ax, then every value of ay, and so on.
        var scalars = [Float](repeating: 0, count: 9 * count)
        for (i, sample) in window.enumerated() {
            for (channel, value) in sample.channels.enumerated() { scalars[channel * count + i] = value }
        }
        // Core ML autoreleases its output buffers. Tasks do not drain them between windows, and it raises an
        // exception once they run out, on a Mac after about 5,000 windows in a row.
        return try autoreleasepool {
            let input = MLMultiArray(MLShapedArray<Float>(scalars: scalars, shape: [1, 9, count]))
            let features = try MLDictionaryFeatureProvider(dictionary: [Feature.window: input])
            return try model.withLockUnchecked { model in
                let output = try model.prediction(from: features)
                let logits = try Self.values(of: Feature.logits, in: output, count: labels.count)
                let embedding = try Self.values(of: Feature.embedding, in: output, count: Embedding.dimension)
                let active = try Self.values(of: Feature.active, in: output, count: 1)
                return InferenceOutput(
                    activeProbability: Double(active[0]),
                    classProbabilities: Dictionary(uniqueKeysWithValues: zip(labels, Self.softmax(logits))),
                    embedding: Embedding.normalized(embedding) ?? []
                )
            }
        }
    }

    // MARK: - Contract

    private enum Feature {
        static let window = "imu_window"
        static let logits = "class_logits"
        static let embedding = "embedding"
        static let active = "active_prob"
    }

    /// Fails at launch rather than halfway through a workout.
    private static func validate(_ description: MLModelDescription, labelCount: Int) throws {
        let shape = description.inputDescriptionsByName[Feature.window]?.multiArrayConstraint?.shape.map(\.intValue)
        guard shape == [1, 9, InferenceWindow.sampleCount] else {
            throw InferenceError.contractMismatch("\(Feature.window) has shape \(shape ?? [])")
        }
        for (name, count) in [
            (Feature.logits, labelCount), (Feature.embedding, Embedding.dimension), (Feature.active, 1),
        ] {
            guard let output = description.outputDescriptionsByName[name] else {
                throw InferenceError.contractMismatch("the model has no output named \(name)")
            }
            // Converted models may leave output shapes unspecified. `values` checks the real size.
            let shape = output.multiArrayConstraint?.shape.map(\.intValue) ?? []
            guard shape.isEmpty || shape.reduce(1, *) == count else {
                throw InferenceError.contractMismatch("\(name) has shape \(shape) but \(count) values are needed")
            }
        }
    }

    private static func values(of name: String, in output: any MLFeatureProvider, count: Int) throws -> [Float] {
        guard let array = output.featureValue(for: name)?.multiArrayValue, array.count == count else {
            throw InferenceError.contractMismatch("\(name) did not return \(count) values")
        }
        // Converts from Float16 and handles padded strides.
        return MLShapedArray<Float>(converting: array).scalars
    }

    private static func softmax(_ logits: [Float]) -> [Double] {
        let top = Double(logits.max() ?? 0)
        let exponentials = logits.map { exp(Double($0) - top) }
        let sum = exponentials.reduce(0, +)
        guard sum.isFinite, sum > 0 else { return logits.map { _ in 0 } }
        return exponentials.map { $0 / sum }
    }

    private static func compiled(_ url: URL) throws -> URL {
        guard url.pathExtension != "mlmodelc" else { return url }
        #if os(watchOS)
        throw InferenceError.missingResource("\(modelName).mlmodelc (watchOS cannot compile a model package)")
        #else
        return try MLModel.compileModel(at: url)
        #endif
    }
}
#endif

/// Picks the backend for this device.
public enum ExerciseInference {
    private static let log = Logger(subsystem: "com.kinetix.strength", category: "motion")

    /// The Core ML model when the app ships one that loads, otherwise the heuristic backend.
    public static func makeBackend(bundle: Bundle = .main) -> any ExerciseInferenceBackend {
        #if canImport(CoreML)
        do {
            return try CoreMLInferenceBackend(bundle: bundle)
        } catch {
            log.error("Exercise model unavailable, using signal features instead: \(String(describing: error))")
        }
        #endif
        return SpectralHeuristicBackend()
    }
}
