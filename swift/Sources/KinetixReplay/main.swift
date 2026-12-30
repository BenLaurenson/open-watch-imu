import CoreML
import Foundation
import OpenWatchIMU

// Streams recordings through the live MotionDetectionPipeline, the way the watch does, and writes what it reports.
//
//   KinetixReplay --model M.mlmodelc --labels class_labels.json --stream dir/mmfit --out mmfit.jsonl
//   KinetixReplay --model M.mlmodelc --labels class_labels.json --stream dir/short --out short.jsonl --doubt 2
//   KinetixReplay --model M.mlmodelc --labels class_labels.json --stream dir/bigthree100_val --out val.jsonl --effort yes
//   KinetixReplay --model M.mlmodelc --labels class_labels.json --bench-latency [--stream dir/strict]
//
// `<prefix>.f32` holds little-endian Float32 samples, nine channels each, at 50 Hz. `<prefix>.json` lists the
// recordings in it. Offsets count Float32 values, not samples. Times are in seconds from the start of a recording.

let usage = """
usage: KinetixReplay --model <.mlmodelc> --labels <class_labels.json> --stream <prefix> --out <out.jsonl>
                     [--chunk 50] [--jobs N] [--filter <regex>] [--doubt <logits>] [--effort yes]
       KinetixReplay --model <.mlmodelc> --labels <class_labels.json> --bench-latency [N] [--stream <prefix>]
"""

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("KinetixReplay: \(message)\n".utf8))
    exit(1)
}

// MARK: - Arguments

struct Options {
    var model = ""
    var labels = ""
    var stream: String?
    var out: String?
    var chunk = 50
    var jobs = ProcessInfo.processInfo.activeProcessorCount
    var filter: String?
    var benchmark: Int?
    /// See `DoubtfulBackend`.
    var doubt = 0.0
    /// Writes how hard every set looked as well.
    var effort = false

    init(_ arguments: [String]) {
        var rest = arguments[...]
        func number(_ text: String, for flag: String) -> Int {
            guard let value = Int(text), value > 0 else { fail("\(flag) needs a positive number, not \(text)") }
            return value
        }
        while let flag = rest.popFirst() {
            if flag == "--bench-latency" {
                benchmark = rest.first.flatMap { Int($0) } ?? 1000
                if let next = rest.first, Int(next) != nil { rest.removeFirst() }
                continue
            }
            if flag == "--help" || flag == "-h" { print(usage); exit(0) }
            guard let value = rest.popFirst() else { fail("\(flag) needs a value\n\(usage)") }
            switch flag {
            case "--model": model = value
            case "--labels": labels = value
            case "--stream": stream = value
            case "--out": out = value
            case "--chunk": chunk = number(value, for: flag)
            case "--jobs": jobs = number(value, for: flag)
            case "--filter": filter = value
            case "--effort": effort = value == "yes"
            case "--doubt":
                guard let logits = Double(value), logits >= 0 else { fail("--doubt needs a number, not \(value)") }
                doubt = logits
            default: fail("unknown option \(flag)\n\(usage)")
            }
        }
        if model.isEmpty || labels.isEmpty { fail("--model and --labels are required\n\(usage)") }
    }

    func makeBackend() throws -> CoreMLInferenceBackend {
        try CoreMLInferenceBackend(modelURL: URL(filePath: model), labelsURL: URL(filePath: labels))
    }
}

/// The model as it would be with somebody whose form it has never seen: right, but less sure. It lowers the activity
/// and moves probability from the exercises to "no exercise", in the proportion the model itself does when it wavers.
struct DoubtfulBackend: ExerciseInferenceBackend {
    let base: CoreMLInferenceBackend
    /// How far the activity goes down, in logits. With 2, a model that was 97% sure is 81% sure.
    let doubt: Double

    func infer(_ window: [IMUSample]) throws -> InferenceOutput {
        let output = try base.infer(window)
        guard doubt > 0 else { return output }
        let null = output.classProbabilities[InferenceOutput.nullLabel] ?? 0
        let doubted = Self.shift(null, by: 1.5 * doubt)
        let kept = (1 - doubted) / max(1 - null, 1e-6)
        return InferenceOutput(
            activeProbability: Self.shift(output.activeProbability, by: -doubt),
            classProbabilities: Dictionary(uniqueKeysWithValues: output.classProbabilities.map {
                ($0.key, $0.key == InferenceOutput.nullLabel ? doubted : $0.value * kept)
            }),
            embedding: output.embedding
        )
    }

    private static func shift(_ probability: Double, by logits: Double) -> Double {
        let p = min(max(probability, 1e-6), 1 - 1e-6)
        return 1 / (1 + exp(-(log(p / (1 - p)) + logits)))
    }
}

// MARK: - Files

struct LabelledSet: Codable, Sendable {
    let start, end: Double
    let reps: Int
    let name: String
    let slug: String?
}

struct Recording: Decodable, Sendable {
    let name: String
    let offset, count: Int
    let sets: [LabelledSet]
}

struct Corpus: Sendable {
    let recordings: [Recording]
    private let data: Data

    init(prefix: String, filter: String?) throws {
        let all = try JSONDecoder().decode([Recording].self, from: Data(contentsOf: URL(filePath: prefix + ".json")))
        let data = try Data(contentsOf: URL(filePath: prefix + ".f32"), options: .alwaysMapped)
        for r in all where r.offset < 0 || r.count < 0 || (r.offset + r.count * 9) * 4 > data.count {
            fail("\(r.name) reaches past the end of \(prefix).f32")
        }
        self.data = data
        if let filter {
            let pattern = try Regex(filter)
            recordings = all.filter { $0.name.contains(pattern) }
        } else {
            recordings = all
        }
    }

    func samples(of recording: Recording) -> [IMUSample] {
        data.withUnsafeBytes { raw in
            let values = raw.bindMemory(to: Float.self)
            return (0 ..< recording.count).map { i in
                let v = values[(recording.offset + i * 9)...]
                let o = v.startIndex
                return IMUSample(
                    timestamp: Double(i) / IMUSample.sampleRate,
                    ax: v[o], ay: v[o + 1], az: v[o + 2],
                    gx: v[o + 3], gy: v[o + 4], gz: v[o + 5],
                    gravX: v[o + 6], gravY: v[o + 7], gravZ: v[o + 8]
                )
            }
        }
    }
}

struct Report: Encodable, Sendable {
    struct Event: Encodable, Sendable {
        let start, end: Double
        /// When the watch would have shown the finished set.
        let reportedAt: Double
        let reps: Int
        let exerciseId: String
        let confidence: Double
        let candidates: [String]
        var effort: Effort?
    }

    /// What `SetEffortAnalyzer` and `RIREstimator` make of the set. Only written with `--effort`.
    struct Effort: Encodable, Sendable {
        let rir, rirConfidence: Double?
        /// The same estimate had the watch known the exercise from the start, as with a routine. From the same measurements.
        let rirWithName, rirWithNameConfidence: Double?
        let reachedFailure, reachedFailureWithName, failedRep: Bool
        let suggestedRPE: Int?
        let basis: String?
        let velocities: [Double?]
        let seconds, pauses: [Double]
        let velocityLoss, durationGrowth, angularSpeedLoss, pauseGrowth, grinder, sticking, tremor: Double?
        let gradual, slowOnPurpose, fixedHand: Bool?
    }

    /// A stretch in which the watch showed a set in progress, whether or not it was reported in the end.
    struct Opening: Encodable, Sendable {
        let start: Double
        var end: Double
        var liveReps: Int
    }

    let name: String
    let seconds: Double
    let sets: [LabelledSet]
    var events: [Event] = []
    var openings: [Opening] = []
}

// MARK: - Replay

func effort(of event: DetectedSetEvent, in sets: [LabelledSet]) -> Report.Effort {
    let start = event.startedAt.timeIntervalSinceReferenceDate, end = event.endedAt.timeIntervalSinceReferenceDate
    let truth = sets.first { min($0.end, end) - max($0.start, start) > 0.4 * ($0.end - $0.start) }?.slug
    let named = event.effort.flatMap { analysis in truth.flatMap { RIREstimator().estimate(analysis, exerciseId: $0) } }
    let guess = event.effort.flatMap { RIREstimator().estimate($0, exerciseId: event.exerciseId) }
    return .init(
        rir: event.estimatedRIR, rirConfidence: event.rirConfidence,
        rirWithName: named?.estimatedRIR, rirWithNameConfidence: named?.confidence,
        reachedFailure: event.reachedFailure, reachedFailureWithName: named?.reachedFailure ?? false,
        failedRep: event.failedRepDetected, suggestedRPE: event.suggestedRPE, basis: guess?.basis.rawValue,
        velocities: event.repTelemetry.map(\.concentricVelocity), seconds: event.repTelemetry.map(\.concentricSeconds),
        pauses: event.repTelemetry.map(\.pauseBeforeSeconds),
        velocityLoss: event.effort?.velocityLossPercent, durationGrowth: event.effort?.concentricDurationGrowthPercent,
        angularSpeedLoss: event.effort?.angularSpeedLossPercent, pauseGrowth: event.effort?.pauseGrowthPercent,
        grinder: event.effort?.grinderScore, sticking: event.effort?.stickingPointMinRatio,
        tremor: event.effort?.peakTremorRatio, gradual: event.effort?.isSlowdownGradual,
        slowOnPurpose: event.effort?.isLikelyIntentionalSlowTempo, fixedHand: event.effort?.isFixedHand
    )
}

func replay(
    _ recording: Recording, of corpus: Corpus, backend: some ExerciseInferenceBackend, chunk: Int, withEffort: Bool
) async -> Report {
    let samples = corpus.samples(of: recording)
    let seconds = Double(recording.count) / IMUSample.sampleRate
    // A stream starts at zero, so event dates are seconds into the recording.
    let pipeline = MotionDetectionPipeline(backend: backend, date: { Date(timeIntervalSinceReferenceDate: $0) })
    var report = Report(name: recording.name, seconds: seconds, sets: recording.sets)
    var isOpen = false

    func note(_ state: MotionDetectorState, at time: Double) {
        switch state {
        case .detecting(_, let liveReps, _):
            if !isOpen { report.openings.append(.init(start: time, end: time, liveReps: liveReps)) }
            isOpen = true
            report.openings[report.openings.count - 1].end = time
            report.openings[report.openings.count - 1].liveReps = liveReps
        case .setCompleted(let event):
            add(event, at: time)
            isOpen = false
        default:
            isOpen = false
        }
    }
    func add(_ event: DetectedSetEvent, at time: Double) {
        report.events.append(.init(
            start: event.startedAt.timeIntervalSinceReferenceDate,
            end: event.endedAt.timeIntervalSinceReferenceDate,
            reportedAt: time, reps: event.reps, exerciseId: event.exerciseId,
            confidence: event.confidence, candidates: event.candidateExerciseIds,
            effort: withEffort ? effort(of: event, in: recording.sets) : nil
        ))
    }

    for start in stride(from: 0, to: samples.count, by: chunk) {
        let end = min(start + chunk, samples.count)
        let time = Double(end) / IMUSample.sampleRate
        for state in await pipeline.process(Array(samples[start ..< end])) { note(state, at: time) }
    }
    if let event = await pipeline.finishCurrentSet() { add(event, at: seconds) }
    return report
}

func replayAll(_ corpus: Corpus, options: Options) async throws -> [Report] {
    // The longest first, so no core is left alone with a long one at the end.
    let order = corpus.recordings.indices.sorted { corpus.recordings[$0].count > corpus.recordings[$1].count }
    // An MLModel runs one prediction at a time, so every worker gets its own.
    var idle = try (0 ..< max(1, min(options.jobs, order.count))).map { _ in
        DoubtfulBackend(base: try options.makeBackend(), doubt: options.doubt)
    }
    return await withTaskGroup(of: (Int, DoubtfulBackend, Report).self) { group in
        var reports: [Int: Report] = [:]
        var next = order.makeIterator()
        func startOne() {
            guard let backend = idle.popLast() else { return }
            guard let index = next.next() else { return }
            let recording = corpus.recordings[index], chunk = options.chunk, withEffort = options.effort
            group.addTask {
                (index, backend, await replay(recording, of: corpus, backend: backend, chunk: chunk, withEffort: withEffort))
            }
        }
        for _ in idle.indices { startOne() }
        while let (index, backend, report) = await group.next() {
            reports[index] = report
            idle.append(backend)
            startOne()
        }
        return corpus.recordings.indices.compactMap { reports[$0] }
    }
}

// MARK: - Latency

struct Latency: Encodable {
    let predictions: Int
    /// Milliseconds for one window through `CoreMLInferenceBackend.infer`, with the copying in and out.
    let inferMedian, inferMean, inferP95: Double
    /// Milliseconds for the Core ML call alone.
    let modelMedian, modelMean, modelP95: Double
}

func milliseconds(_ body: () throws -> Void) rethrows -> Double {
    let duration = try ContinuousClock().measure(body)
    return Double(duration.components.seconds) * 1e3 + Double(duration.components.attoseconds) / 1e15
}

func benchmark(_ options: Options, predictions: Int) throws -> Latency {
    // Real motion when there is a stream, otherwise noise. The network does the same arithmetic either way.
    var samples: [IMUSample] = []
    if let prefix = options.stream {
        let corpus = try Corpus(prefix: prefix, filter: options.filter)
        for recording in corpus.recordings where samples.count < 128 * 64 { samples += corpus.samples(of: recording) }
    }
    if samples.count < InferenceWindow.sampleCount {
        samples = (0 ..< 128 * 64).map { i in
            func noise() -> Float { .random(in: -1 ... 1) }
            return IMUSample(
                timestamp: Double(i) / 50, ax: noise(), ay: noise(), az: noise(), gx: noise(), gy: noise(), gz: noise(),
                gravX: -1, gravY: 0, gravZ: 0
            )
        }
    }
    let size = InferenceWindow.sampleCount
    let windows = stride(from: 0, through: samples.count - size, by: size).map { Array(samples[$0 ..< $0 + size]) }

    let backend = try options.makeBackend()
    let configuration = MLModelConfiguration()
    configuration.computeUnits = .cpuAndNeuralEngine // as CoreMLInferenceBackend does
    let model = try MLModel(contentsOf: URL(filePath: options.model), configuration: configuration)
    let inputs = try windows.map { window -> MLDictionaryFeatureProvider in
        let scalars = (0 ..< 9).flatMap { channel in window.map { $0.channels[channel] } }
        let array = MLMultiArray(MLShapedArray<Float>(scalars: scalars, shape: [1, 9, size]))
        return try MLDictionaryFeatureProvider(dictionary: ["imu_window": array])
    }

    var infer: [Double] = [], raw: [Double] = []
    let warmUp = 50
    for i in 0 ..< predictions + warmUp {
        // Core ML autoreleases its output buffers and raises an exception when they run out.
        try autoreleasepool {
            let a = try milliseconds { _ = try backend.infer(windows[i % windows.count]) }
            let b = try milliseconds { _ = try model.prediction(from: inputs[i % inputs.count]) }
            if i >= warmUp { infer.append(a); raw.append(b) }
        }
    }
    func summary(_ values: [Double]) -> (median: Double, mean: Double, p95: Double) {
        let sorted = values.sorted()
        return (sorted[sorted.count / 2], sorted.reduce(0, +) / Double(sorted.count), sorted[sorted.count * 95 / 100])
    }
    let (a, b) = (summary(infer), summary(raw))
    return Latency(
        predictions: predictions, inferMedian: a.median, inferMean: a.mean, inferP95: a.p95,
        modelMedian: b.median, modelMean: b.mean, modelP95: b.p95
    )
}

// MARK: - Run

let options = Options(Array(CommandLine.arguments.dropFirst()))
let encoder = JSONEncoder()
encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
do {
    if let predictions = options.benchmark {
        print(String(decoding: try encoder.encode(benchmark(options, predictions: predictions)), as: UTF8.self))
    } else {
        guard let prefix = options.stream, let out = options.out else { fail("--stream and --out are required\n\(usage)") }
        let corpus = try Corpus(prefix: prefix, filter: options.filter)
        let clock = ContinuousClock(), started = clock.now
        let reports = try await replayAll(corpus, options: options)
        let lines = try reports.map { String(decoding: try encoder.encode($0), as: UTF8.self) }
        try (lines.joined(separator: "\n") + "\n").write(toFile: out, atomically: true, encoding: .utf8)
        let hours = reports.reduce(0) { $0 + $1.seconds } / 3600
        print("\(reports.count) recordings, \(String(format: "%.1f", hours)) h, in \(started.duration(to: clock.now))")
    }
} catch {
    fail(String(describing: error))
}
