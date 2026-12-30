import Foundation
import Testing
@testable import OpenWatchIMU

@Suite("Community Dataset")
struct CommunityDatasetTests {
    @Test("GzipCompressor produces valid RFC 1952 gzip payload")
    func gzipCompressesValidHeader() throws {
        let sample = String(repeating: "0.0200,0.01,-0.02,0.03,0.1,0.2,0.3,0.0,-1.0,0.0,barbell-bench-press,a1b2c3d4,1\n", count: 100)
        let raw = Data(sample.utf8)
        let compressed = try GzipCompressor.compress(raw)
        #expect(compressed.count > 20)
        #expect(compressed.count < raw.count / 3)
        #expect(compressed[0] == 0x1f)
        #expect(compressed[1] == 0x8b)
    }

    @Test("scrubIMUCSV zeroes timestamps, scrubs custom exercise IDs, and anonymizes set IDs")
    func scrubsCSVCompletely() {
        let builtIn: Set<String> = ["barbell-bench-press"]
        var lines = [WatchIMURecorder.csvHeader]
        for i in 0..<60 {
            let ts = 12345.67 + Double(i) * 0.02
            let ex = i < 20 ? "null" : (i < 40 ? "barbell-bench-press" : "bens-secret-press")
            let sid = i < 20 ? "rest1111" : (i < 40 ? "realSet1" : "realSet2")
            let rep = i < 20 ? 0 : (i < 40 ? 1 : 2)
            lines.append("\(ts),0.1,0.2,0.3,0.4,0.5,0.6,0.0,-1.0,0.0,\(ex),\(sid),\(rep)")
        }
        let raw = Data(lines.joined(separator: "\n").utf8)
        let result = CommunityDataset.scrubIMUCSV(raw, builtInExerciseIds: builtIn)
        #expect(result != nil)
        guard let result else { return }

        #expect(result.sampleCount == 60)
        #expect(abs(result.firstTimestamp - 12345.67) < 0.001)
        let text = String(decoding: result.csvData, as: UTF8.self)
        #expect(text.hasPrefix(WatchIMURecorder.csvHeader + "\n0.0000,"))
        #expect(!text.contains("12345"))
        #expect(!text.contains("bens-secret-press"))
        #expect(!text.contains("realSet1"))
        #expect(!text.contains("realSet2"))
        #expect(text.contains(",barbell-bench-press,"))
        #expect(text.contains(",custom-exercise,"))
        #expect(text.contains(",null,"))
    }

    @Test("anonymizeMetadata aligns set IDs and relative offsets and scrubs custom exercises")
    func anonymizesMetadataAndAlignsOffsets() throws {
        let builtIn: Set<String> = ["barbell-bench-press", "incline-barbell-bench-press"]
        var lines = [WatchIMURecorder.csvHeader]
        for i in 0..<60 {
            let ts = 5000.0 + Double(i) * 0.02
            lines.append("\(ts),0.1,0.2,0.3,0.4,0.5,0.6,0.0,-1.0,0.0,barbell-bench-press,orig1234,1")
        }
        let scrubbed = try #require(CommunityDataset.scrubIMUCSV(Data(lines.joined(separator: "\n").utf8), builtInExerciseIds: builtIn))

        let rawMeta = CommunityDataset.SubmissionMetadata(
            appVersion: "1.0.0 (9)",
            watch: CommunityDataset.WatchInfo(hardwareModel: "Watch7,5", watchOSVersion: "11.2", wristLocation: "left", crownOrientation: "right"),
            workoutSummary: CommunityDataset.WorkoutSummary(durationSeconds: 1.2, totalSamples: 60, sampleRateHz: 50),
            sets: [
                CommunityDataset.SetEvent(
                    setId: "orig1234",
                    outcome: .correctedExercise,
                    startOffsetSeconds: 5000.1,
                    endOffsetSeconds: 5001.1,
                    detected: CommunityDataset.DetectedPrediction(
                        exerciseId: "incline-barbell-bench-press",
                        topCandidates: [
                            .init(exerciseId: "incline-barbell-bench-press", rank: 1),
                            .init(exerciseId: "my-private-lift", rank: 2),
                        ],
                        reps: 8,
                        confidence: 0.72,
                        meanConcentricVelocityMps: 0.45,
                        velocityLossPercent: 22.0,
                        estimatedRIR: 2.0,
                        rirConfidence: 0.8,
                        suggestedRPE: 8,
                        reachedFailureDetected: false,
                        failedRepDetected: false,
                        grinderScore: 0.2,
                        detectionSource: "wrist",
                        repTelemetry: []
                    ),
                    final: CommunityDataset.FinalSet(
                        exerciseId: "my-private-lift",
                        reps: 8,
                        setType: "regular",
                        userRPE: 8,
                        reachedFailure: false,
                        isAutoDetected: true
                    )
                ),
            ]
        )

        let clean = CommunityDataset.anonymizeMetadata(rawMeta, scrubbed: scrubbed, builtInExerciseIds: builtIn)
        let encoded = String(decoding: try JSONEncoder().encode(clean), as: UTF8.self)
        #expect(!encoded.contains("my-private-lift"))
        #expect(!encoded.contains("orig1234"))
        #expect(clean.sets[0].setId == scrubbed.setIdMap["orig1234"])
        #expect(abs((clean.sets[0].startOffsetSeconds ?? -1) - 0.1) < 0.005)
        #expect(clean.sets[0].final?.exerciseId == "custom-exercise")
        #expect(clean.sets[0].detected?.topCandidates[1].exerciseId == "custom-exercise")
    }

    @Test("outcome classifies all detector vs confirmation cases")
    func outcomeClassification() {
        #expect(CommunityDataset.outcome(detectedExerciseId: "a", detectedReps: 8, detectionSource: "wrist", finalExerciseId: "a", finalReps: 8) == .confirmedExact)
        #expect(CommunityDataset.outcome(detectedExerciseId: "a", detectedReps: 8, detectionSource: "wrist", finalExerciseId: "b", finalReps: 8) == .correctedExercise)
        #expect(CommunityDataset.outcome(detectedExerciseId: "a", detectedReps: 8, detectionSource: "wrist", finalExerciseId: "a", finalReps: 10) == .correctedReps)
        #expect(CommunityDataset.outcome(detectedExerciseId: "a", detectedReps: 8, detectionSource: "wrist", finalExerciseId: "b", finalReps: 10) == .correctedBoth)
        #expect(CommunityDataset.outcome(detectedExerciseId: "a", detectedReps: 8, detectionSource: "wrist", finalExerciseId: nil, finalReps: nil) == .deletedFalsePositive)
        #expect(CommunityDataset.outcome(detectedExerciseId: nil, detectedReps: nil, detectionSource: nil, finalExerciseId: "a", finalReps: 8) == .manualUnrecognized)
        #expect(CommunityDataset.outcome(detectedExerciseId: "a", detectedReps: 8, detectionSource: "machine", finalExerciseId: "a", finalReps: 8) == .assistedMachine)
    }
}
