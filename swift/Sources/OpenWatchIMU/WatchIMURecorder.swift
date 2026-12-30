import Foundation

/// Records labelled wrist motion for retraining the model on a Mac. `ml/` reads the CSV this writes.
public struct WatchIMURecorder: Sendable {
    public static let csvHeader = "timestamp,ax,ay,az,gx,gy,gz,grav_x,grav_y,grav_z,exercise_id,set_id,rep_index"

    /// Samples that share a label.
    public struct Segment: Hashable, Sendable {
        /// `InferenceOutput.nullLabel` for motion between sets.
        public let exerciseId: String
        /// Unique across recordings, so files can be concatenated.
        public let setId: String
        public fileprivate(set) var samples: [IMUSample] = []
        public fileprivate(set) var reps: [RepCounter.Rep] = []

        /// 1 for samples in the first rep, 2 for the second and so on. 0 outside every rep.
        func repIndex(at timestamp: Double) -> Int {
            (reps.firstIndex { $0.startedAt <= timestamp && timestamp < $0.endedAt } ?? -1) + 1
        }
    }

    public private(set) var segments: [Segment] = []
    private var isRecordingSet = false

    public init() {}

    public var sampleCount: Int { segments.reduce(0) { $0 + $1.samples.count } }
    public var isEmpty: Bool { sampleCount == 0 }

    /// Labels everything recorded from now on as one set of `exerciseId`.
    public mutating func beginSet(exerciseId: String, setId: String = UUID().uuidString) {
        segments.append(Segment(exerciseId: exerciseId, setId: setId))
        isRecordingSet = true
    }

    /// Records samples into the current set, or as unlabelled motion when no set is open. Rest and walking
    /// teach the model what a set does not look like.
    public mutating func record(_ samples: [IMUSample]) {
        guard !samples.isEmpty else { return }
        if !isRecordingSet, segments.last?.exerciseId != InferenceOutput.nullLabel {
            segments.append(Segment(exerciseId: InferenceOutput.nullLabel, setId: UUID().uuidString))
        }
        segments[segments.count - 1].samples += samples
    }

    /// Closes the current set and marks its reps.
    /// - Parameter reps: From `RepCounter`, which runs on the recorded samples when this is nil.
    /// - Returns: The finished set, or nil when no set was open.
    @discardableResult
    public mutating func endSet(reps: [RepCounter.Rep]? = nil) -> Segment? {
        guard isRecordingSet, let last = segments.indices.last else { return nil }
        isRecordingSet = false
        segments[last].reps = reps ?? RepCounter().analyze(segments[last].samples).reps
        return segments[last]
    }

    /// Drops the last set, for when the user repeats it.
    public mutating func discardLastSet() {
        isRecordingSet = false
        if let last = segments.lastIndex(where: { $0.exerciseId != InferenceOutput.nullLabel }) {
            segments.remove(at: last)
        }
    }

    public mutating func reset() {
        self = WatchIMURecorder()
    }

    // MARK: - CSV

    public func csv() -> String {
        var text = Self.csvHeader + "\n"
        for segment in segments { Self.append(segment, to: &text) }
        return text
    }

    /// Writes one set at a time. An hour of motion is about 20 MB of text, too much to build in memory on a watch.
    public func writeCSV(to url: URL) throws {
        // Written to the side first, so a failure cannot leave half a file under the final name.
        let partial = url.appendingPathExtension("partial")
        try Data((Self.csvHeader + "\n").utf8).write(to: partial)
        do {
            let file = try FileHandle(forWritingTo: partial)
            defer { try? file.close() }
            try file.seekToEnd()
            for segment in segments {
                var text = ""
                Self.append(segment, to: &text)
                try file.write(contentsOf: Data(text.utf8))
            }
        } catch {
            try? FileManager.default.removeItem(at: partial)
            throw error
        }
        if FileManager.default.fileExists(atPath: url.path) {
            _ = try FileManager.default.replaceItemAt(url, withItemAt: partial)
        } else {
            try FileManager.default.moveItem(at: partial, to: url)
        }
    }

    private static func append(_ segment: Segment, to text: inout String) {
        let labels = "\(quoted(segment.exerciseId)),\(quoted(segment.setId))"
        for sample in segment.samples {
            // Interpolating a Float ignores the locale and keeps full precision.
            text += "\(sample.timestamp)"
            for value in sample.channels { text += ",\(value)" }
            text += ",\(labels),\(segment.repIndex(at: sample.timestamp))\n"
        }
    }

    private static func quoted(_ field: String) -> String {
        guard field.contains(where: { $0 == "," || $0 == "\"" || $0.isNewline }) else { return field }
        return "\"\(field.replacingOccurrences(of: "\"", with: "\"\""))\""
    }
}
