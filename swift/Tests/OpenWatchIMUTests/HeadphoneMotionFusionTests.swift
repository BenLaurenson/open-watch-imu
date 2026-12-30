import Foundation
import Testing
@testable import OpenWatchIMU

private let now = Date(timeIntervalSinceReferenceDate: 800_000_000)
private let ohp = "barbell-overhead-press"

private typealias Rep = HeadSimulator.Rep

/// What a tracker said about a recording.
private struct Heard {
    var events: [DetectedSetEvent] = []
    var summaries: [HeadphoneMotionSummary] = []

    var mostReps: Int { summaries.map(\.repCount).max() ?? 0 }
    /// The last one that still knows about the set.
    var last: HeadphoneMotionSummary? { summaries.last { $0.repCount > 1 } }
}

/// Feeds half a second at a time, as the apps do.
private func listen(
    to simulator: HeadSimulator, rate: Double = 25, seed: UInt64 = 11, planned: String? = nil, minimumReps: Int = 3
) async -> Heard {
    let tracker = HeadphoneMotionTracker(minimumReps: minimumReps, date: { now.addingTimeInterval($0) })
    await tracker.setPlannedExercise(id: planned)
    let samples = simulator.samples(rate: rate, seed: seed), batch = Int(rate / 2)
    var heard = Heard()
    for start in stride(from: 0, to: samples.count, by: batch) {
        heard.events += await tracker.process(Array(samples[start ..< min(start + batch, samples.count)]))
        heard.summaries.append(await tracker.summary)
    }
    return heard
}

private func simulate(_ pose: HeadSimulator.Pose = .init(), _ motion: (inout HeadSimulator) -> Void) -> HeadSimulator {
    var simulator = HeadSimulator(pose)
    motion(&simulator)
    return simulator
}

/// Each rep a little slower than the one before.
private func tiring(_ count: Int, from first: Double, to last: Double, down: Double, pause: Double = 0.4) -> [Rep] {
    (0 ..< count).map { i in
        Rep(up: first + (last - first) * Double(i) / Double(max(1, count - 1)), down: down, pause: pause)
    }
}

// MARK: - Samples

@Suite("Headphone samples")
struct HeadphoneSampleTests {
    private func sample(
        acceleration: SIMD3<Float> = .zero, gravity: SIMD3<Float> = [0, 0, -1]
    ) -> HeadphoneMotionSample {
        HeadphoneMotionSample(timestamp: 1, userAcceleration: acceleration, rotationRate: .zero, gravity: gravity)
    }

    @Test("Up is positive with Core Motion's signs, however the head is held")
    func verticalSign() {
        // In free fall the whole reading is zero, so user acceleration is minus gravity and the head speeds up downwards.
        #expect(abs(sample(acceleration: [0, 0, 1]).verticalAccelerationG + 1) < 1e-6)
        #expect(abs(sample(acceleration: [0, 0, -0.2]).verticalAccelerationG - 0.2) < 1e-6)
        #expect(abs(sample(acceleration: [0.3, 0.3, 0]).verticalAccelerationG) < 1e-6, "sideways is not up")
        #expect(abs(sample(acceleration: [0, 0.2, 0], gravity: [0, 1, 0]).verticalAccelerationG - 0.2) < 1e-6)
        // The simulator agrees: the head rises, so it speeds up first and slows down later.
        let rise = simulate { $0.move(seconds: 1) { $0.height += 0.4 } }.samples(rate: 100, noise: 0)
        #expect(rise[20].verticalAccelerationG > 0.1 && rise[80].verticalAccelerationG < -0.1)
    }

    @Test("Pitch is 0 upright, 90 face down and -90 face up, whichever way the head is turned", arguments: [
        (0.0, HeadPosture.upright), (-30, .upright), (20, .upright), (45, .hinged), (85, .prone), (-90, .supine),
        (-70, .supine), (170, .unknown),
    ])
    func posture(pitch: Double, expected: HeadPosture) {
        for yaw in [0.0, 80, -140] {
            let sample = simulate(.init(pitch: pitch, yaw: yaw)) { $0.hold(1) }.samples(noise: 0)[5]
            #expect(abs(sample.headPitchDegrees - pitch) < 1)
            #expect(HeadPosture(gravity: SIMD3<Double>(sample.gravity)) == expected)
        }
    }

    @Test("Lying on the side or without gravity the posture is not known")
    func unknownPosture() {
        #expect(HeadPosture(gravity: [1, 0, 0]) == .unknown)
        #expect(HeadPosture(gravity: .zero) == .unknown)
        #expect(HeadPosture(gravity: [0.3, 0, -0.95]) == .upright, "an ear towards the shoulder")
    }

    @Test("A summary is small and survives the round trip, and missing values get defaults")
    func summaryCoding() throws {
        let summary = HeadphoneMotionSummary(
            timestamp: now, isConnected: true, isMovingVertically: true, verticalDisplacementMeters: 0.432,
            meanConcentricVelocityMps: 0.415, velocityLossPercent: 21.5, headPosture: .upright, repCount: 12,
            isHeadTurnArtifact: false, repDisplacementMeters: 0.441
        )
        let data = try KinetixJSON.encode(summary)
        #expect(data.count <= 150)
        #expect(try KinetixJSON.decode(HeadphoneMotionSummary.self, from: data) == summary)
        let bare = try KinetixJSON.decode(HeadphoneMotionSummary.self, from: Data(#"{"t":800000000}"#.utf8))
        #expect(bare == HeadphoneMotionSummary(timestamp: now, isConnected: false))
        let sample = sample(acceleration: [0.1, 0.2, 0.3])
        #expect(try KinetixJSON.decode(HeadphoneMotionSample.self, from: KinetixJSON.encode(sample)) == sample)
    }
}

// MARK: - Tracker

@Suite("Headphone tracker")
struct HeadphoneTrackerTests {
    static let rates = [25.0, 50, 100]

    @Test("Looking around, nodding and tipping the head are no reps", arguments: [nil, "standing-calf-raise", "hack-squat"])
    func headTurns(planned: String?) async {
        let motions: [(String, (inout HeadSimulator.Pose, Double) -> Void)] = [
            ("looking around", { $0.yaw += 50 * sin(2.4 * $1); $0.pitch += 12 * sin(2.4 * $1 + 1); $0.roll += 8 * sin(3.7 * $1) }),
            ("nodding", { $0.pitch += 30 * sin(3.5 * $1) }),
            ("tipping to the side", { $0.roll += 30 * sin(2.1 * $1) }),
        ]
        for (name, motion) in motions {
            for rate in [25.0, 50] {
                let heard = await listen(to: simulate { $0.hold(2); $0.follow(25, motion); $0.hold(15) }, rate: rate, planned: planned)
                #expect(heard.mostReps == 0 && heard.events.isEmpty, "\(name)")
                let during = heard.summaries.dropFirst(10).prefix(40)
                #expect(during.filter { $0.isHeadTurnArtifact && !$0.isMovingVertically }.count >= 38, "\(name)")
                #expect(heard.summaries.last?.isHeadTurnArtifact == false)
            }
        }
    }

    @Test("Walking, running, sitting down and picking up plates make no set", arguments: ["standing-calf-raise", "hack-squat"])
    func otherMotion(planned: String) async {
        let motions: [(String, (inout HeadSimulator) -> Void)] = [
            ("walking", { $0.walk(30); $0.hold(3); $0.walk(20, step: 0.75) }),
            ("running", { $0.follow(30) { $0.height += 0.045 * cos(17 * $1) } }),
            ("sitting down", { $0.move(seconds: 1.2) { $0.height -= 0.45 }; $0.hold(20); $0.move(seconds: 1.2) { $0.height += 0.45 } }),
            ("loading the bar", { simulator in
                for pause in [2.0, 6, 3.5, 5] {
                    simulator.move(seconds: 1.2) { $0.height -= 0.6; $0.pitch = 65 }
                    simulator.hold(0.5)
                    simulator.move(seconds: 1.3) { $0.height += 0.6; $0.pitch = 5 }
                    simulator.hold(pause)
                }
            }),
        ]
        for (name, motion) in motions {
            let heard = await listen(to: simulate { $0.hold(2); motion(&$0); $0.hold(16) }, planned: planned)
            #expect(heard.events.isEmpty && heard.mostReps < 3, "\(name)")
        }
    }

    struct Machine: Sendable, CustomTestStringConvertible {
        let id: String
        let reps: Int, up: Double, down: Double, travel: Double, pitch: Double, lowersFirst: Bool
        var start = HeadSimulator.Pose()
        var testDescription: String { id }
    }

    static let machines = [
        Machine(id: "hack-squat", reps: 8, up: 1.3, down: 1.8, travel: 0.5, pitch: 0, lowersFirst: true, start: .init(pitch: -12)),
        Machine(id: "belt-squat", reps: 10, up: 1.1, down: 1.4, travel: 0.4, pitch: 0, lowersFirst: true),
        Machine(id: "machine-standing-calf-raise", reps: 15, up: 0.8, down: 1, travel: 0.085, pitch: 0, lowersFirst: false),
        Machine(id: "smith-machine-calf-raise", reps: 12, up: 0.9, down: 1.1, travel: 0.075, pitch: 0, lowersFirst: false),
        Machine(id: "crunch", reps: 12, up: 0.9, down: 1.1, travel: 0.18, pitch: 40, lowersFirst: false, start: .init(height: 0.08, pitch: -90)),
        Machine(id: "sit-up", reps: 10, up: 1.2, down: 1.4, travel: 0.6, pitch: 95, lowersFirst: false, start: .init(height: 0.08, pitch: -90)),
        Machine(id: "back-extension", reps: 12, up: 1.2, down: 1.5, travel: 0.6, pitch: -80, lowersFirst: true),
        Machine(id: "ab-wheel-rollout", reps: 8, up: 1.5, down: 2, travel: 0.35, pitch: -20, lowersFirst: true, start: .init(height: 0.7, pitch: 60)),
    ]

    @Test("Counts and measures sets that only the head shows, at any sample rate", arguments: machines)
    func headOnly(machine: Machine) async throws {
        let simulator = simulate {
            $0.walk(5)
            $0.move(to: machine.start, seconds: 2)
            $0.hold(1.5)
            $0.lift(
                tiring(machine.reps, from: machine.up, to: machine.up * 1.4, down: machine.down), travel: machine.travel,
                pitch: machine.pitch, lowersFirst: machine.lowersFirst
            )
            $0.hold(2)
            $0.move(to: .init(), seconds: 2)
            $0.walk(14)
        }
        for rate in Self.rates {
            let heard = await listen(to: simulator, rate: rate, planned: machine.id)
            #expect(heard.events.count == 1)
            let event = try #require(heard.events.first)
            #expect(event.exerciseId == machine.id && event.candidateExerciseIds == [machine.id])
            #expect(event.reps == machine.reps && event.repTelemetry.count == machine.reps, "\(rate) Hz")
            #expect(abs(event.startedAt.timeIntervalSince(now) - 108.5) < 0.7, "the walk and getting ready are not part of it")
            #expect(event.confidence > 0.7)
            // The headphones sit above the joint of the neck and go further than it when the head tips.
            if machine.pitch == 0 {
                let error = try #require(event.meanConcentricVelocity) / (machine.travel / (machine.up * 1.19)) - 1
                #expect(abs(error) < (machine.travel < 0.2 ? 0.15 : 0.06), "the slow ends of a small movement drown in noise")
            }
            #expect(15 ... 40 ~= event.velocityLossPercent ?? 0)
            #expect(1 ... 5 ~= event.estimatedRIR ?? 0 && event.rirConfidence ?? 0 >= SetSnapshot.usableRIRConfidence)
            #expect(event.suggestedRPE != nil && !event.reachedFailure)
            #expect(event.embedding.count == 64 && event.embedding.allSatisfy { $0 == 0 }, "nothing to learn about the wrist")
        }
    }

    @Test("A grind on the hack squat reads as a hard set")
    func grind() async throws {
        let ups = [1.6, 1.7, 2.0, 2.6, 4.2], pauses = [1, 1.5, 2.5, 3.5, 0.5]
        let simulator = simulate {
            $0.hold(4)
            $0.lift(zip(ups, pauses).map { Rep(up: $0, down: 2.5, pause: $1) }, travel: 0.45, lowersFirst: true)
            $0.hold(2)
            $0.walk(14)
        }
        let heard = await listen(to: simulator, planned: "hack-squat")
        let event = try #require(heard.events.first)
        #expect(event.reps == 5 && event.velocityLossPercent ?? 0 > 40 && event.estimatedRIR ?? 6 < 1)
        #expect(event.effort?.isFixedHand == false && event.effort?.lastRepVelocity ?? 1 < 0.13)
    }

    @Test("Measures the reps of a pull-up while the hands stay on the bar, and keeps them for a while")
    func bodyweight() async throws {
        let reps = tiring(8, from: 1, to: 1.6, down: 1.4)
        let simulator = simulate {
            $0.walk(5)
            $0.move(seconds: 0.8) { $0.height += 0.3; $0.pitch = -15 }
            $0.hold(1)
            $0.lift(reps, travel: 0.45, lowersFirst: false)
            $0.move(seconds: 0.6) { $0.height -= 0.3; $0.pitch = 0 }
            $0.hold(25)
        }
        for rate in Self.rates {
            let heard = await listen(to: simulator, rate: rate, planned: "pull-up")
            #expect(heard.events.isEmpty, "the wrist reports pull-ups")
            let last = try #require(heard.last)
            #expect(last.repCount == 8, "not the jump to the bar")
            #expect(abs(try #require(last.meanConcentricVelocityMps) - 0.355) < 0.03)
            #expect(abs(try #require(last.velocityLossPercent) - 33) < 6)
            #expect(abs(try #require(last.repDisplacementMeters) - 0.45) < 0.03)
            #expect(!last.isMovingVertically && last.verticalDisplacementMeters < 0.05, "the lifter stands still by now")
            #expect(heard.summaries.last?.repCount == 0 && heard.summaries.last?.meanConcentricVelocityMps == nil)
            #expect(heard.summaries[30].isMovingVertically && heard.summaries[30].headPosture == .upright)
        }
    }

    @Test("Fewer reps than the user wants make no set")
    func minimumReps() async {
        let simulator = simulate { $0.hold(4); $0.lift(tiring(4, from: 1.2, to: 1.3, down: 1.6), travel: 0.5, lowersFirst: true); $0.hold(14) }
        #expect(await listen(to: simulator, planned: "hack-squat", minimumReps: 4).events.map(\.reps) == [4])
        #expect(await listen(to: simulator, planned: "hack-squat", minimumReps: 5).events.isEmpty)
        #expect(await listen(to: simulator, planned: "leg-extension").events.isEmpty)
    }

    @Test("A set can be ended at once, and a new plan starts over")
    func finishing() async {
        let samples = simulate { $0.hold(4); $0.lift(tiring(6, from: 1.2, to: 1.3, down: 1.6), travel: 0.5, lowersFirst: true); $0.hold(1) }.samples()
        let tracker = HeadphoneMotionTracker(date: { now.addingTimeInterval($0) })
        await tracker.setPlannedExercise(id: "hack-squat")
        #expect(await tracker.process(samples).isEmpty)
        #expect(await tracker.finishCurrentSet()?.reps == 6)
        #expect(await tracker.finishCurrentSet() == nil, "only once")

        await tracker.reset()
        _ = await tracker.process(samples)
        #expect(await tracker.summary.repCount == 6)
        await tracker.setPlannedExercise(id: "crunch")
        #expect(await tracker.finishCurrentSet() == nil)
    }

    @Test("Headphones that are taken out end the set, and damaged samples are skipped")
    func connection() async {
        let samples = simulate { $0.hold(4); $0.lift(tiring(6, from: 1.2, to: 1.3, down: 1.6), travel: 0.5, lowersFirst: true); $0.hold(1) }.samples()
        let tracker = HeadphoneMotionTracker(date: { now.addingTimeInterval($0) })
        #expect(await !tracker.summary.isConnected)
        await tracker.setPlannedExercise(id: "hack-squat")
        let broken = [
            HeadphoneMotionSample(timestamp: .nan, userAcceleration: .zero, rotationRate: .zero, gravity: [0, 0, -1]),
            HeadphoneMotionSample(timestamp: 90, userAcceleration: [.infinity, 0, 0], rotationRate: .zero, gravity: [0, 0, -1]),
            HeadphoneMotionSample(timestamp: 90, userAcceleration: .zero, rotationRate: .zero, gravity: .zero),
        ]
        #expect(await tracker.process(broken + samples).isEmpty)
        #expect(await tracker.summary.isConnected)
        let later = HeadphoneMotionSample(timestamp: 200, userAcceleration: .zero, rotationRate: .zero, gravity: [0, 0, -1])
        #expect(await tracker.process([later]).map(\.reps) == [6])
        await tracker.setConnected(false, at: now)
        #expect(await tracker.summary == HeadphoneMotionSummary(timestamp: now, isConnected: false))
    }

    @Test("Knows which exercises the head shows")
    func support() throws {
        let supported = [
            "hack-squat", "belt-squat", "standing-calf-raise", "machine-standing-calf-raise", "smith-machine-calf-raise",
            "crunch", "sit-up", "decline-sit-up", "back-extension", "ab-wheel-rollout", "leg-press",
        ]
        let others = [
            "machine-seated-calf-raise", "leg-press-calf-raise", "leg-extension", "lying-leg-curl", "reverse-crunch",
            "bicycle-crunch", "reverse-hyperextension", "pull-up", "push-up", "tricep-dip", "barbell-back-squat", "", "unknown",
        ]
        for id in supported { #expect(HeadphoneMotionTracker.supportsHeadOnlyTracking(exerciseId: id), "\(id)") }
        for id in others { #expect(!HeadphoneMotionTracker.supportsHeadOnlyTracking(exerciseId: id), "\(id)") }
    }
}

// MARK: - Fusion

@Suite("Headphones and wrist")
struct HeadphoneWristFusionTests {
    private typealias Wrist = HeadphoneWristFusion.WristPosture

    private static let onTheBar = Wrist(meanGravity: [-0.97, 0.05, 0.2], speed: 0.04)
    private static let onTheFloor = Wrist(meanGravity: [0.97, 0.05, -0.2], speed: 0.05)

    private func event(
        _ id: String, _ others: [String] = [], confidence: Double = 0.6, reps: Int = 8, velocity: Double? = nil,
        rir: Double? = nil, rirConfidence: Double? = nil, failed: Bool = false
    ) -> DetectedSetEvent {
        DetectedSetEvent(
            exerciseId: id, candidateExerciseIds: [id] + others, confidence: confidence, reps: reps, startedAt: now,
            endedAt: now.addingTimeInterval(24), meanConcentricVelocity: velocity, embedding: [], estimatedRIR: rir,
            rirConfidence: rirConfidence, failedRepDetected: failed
        )
    }

    private func head(
        _ travel: Double, _ posture: HeadPosture = .upright, reps: Int = 0, velocity: Double? = nil, loss: Double? = nil,
        isConnected: Bool = true, isTurning: Bool = false
    ) -> HeadphoneMotionSummary {
        HeadphoneMotionSummary(
            timestamp: now, isConnected: isConnected, isMovingVertically: travel > 0.04, verticalDisplacementMeters: travel,
            meanConcentricVelocityMps: velocity, velocityLossPercent: loss, headPosture: posture, repCount: reps,
            isHeadTurnArtifact: isTurning
        )
    }

    @Test("Without headphones, or with a head that only looks around, nothing changes at all")
    func passthrough() {
        for event in [event("pull-up", [ohp]), event(ohp, ["pull-up"], velocity: 0.4, rir: 2), event("push-up"), event("tricep-dip")] {
            for wrist in [Self.onTheBar, Self.onTheFloor, nil] {
                for summary in [
                    nil, head(0.5, .prone, reps: 8, velocity: 0.5, loss: 30, isConnected: false),
                    head(0.5, .prone, reps: 8, velocity: 0.5, loss: 30, isTurning: true),
                ] {
                    #expect(HeadphoneWristFusion.fuse(event, wrist: wrist, summary: summary) == event)
                }
            }
        }
    }

    @Test("A head that rises to the bar makes it a pull-up", arguments: [ohp, "dumbbell-shoulder-press", "lat-pulldown"])
    func pullUp(guess: String) {
        for wrist in [Self.onTheBar, Wrist(meanGravity: Self.onTheBar.meanGravity)] {
            let fused = HeadphoneWristFusion.fuse(event(guess, ["pull-up", "barbell-bench-press"]), wrist: wrist, summary: head(0.45))
            #expect(fused.exerciseId == "pull-up" && fused.confidence > 0.8)
            #expect(fused.candidateExerciseIds.first == "pull-up" && fused.candidateExerciseIds.count == 3)
            #expect(fused.reps == 8)
        }
        let sure = HeadphoneWristFusion.fuse(event("pull-up", [guess]), wrist: Self.onTheBar, summary: head(0.45))
        #expect(sure.exerciseId == "pull-up" && sure.confidence > 0.8, "both agree")
        let routine = HeadphoneWristFusion.fuse(event(guess, ["chin-up"]), wrist: Self.onTheBar, summary: head(0.45))
        #expect(routine.exerciseId == "chin-up", "the variant that is already in play")
    }

    @Test("A head that stays where it is rules the pull-up out")
    func press() {
        let moving = Wrist(meanGravity: Self.onTheBar.meanGravity, speed: 0.4)
        for wrist in [moving, Wrist(meanGravity: Self.onTheBar.meanGravity)] {
            let fused = HeadphoneWristFusion.fuse(event("pull-up", [ohp, "lat-pulldown"]), wrist: wrist, summary: head(0.02))
            #expect(fused.exerciseId == ohp && fused.candidateExerciseIds == [ohp, "lat-pulldown", "pull-up"])
            #expect(fused.confidence <= 0.6)
            let right = HeadphoneWristFusion.fuse(event(ohp, ["pull-up", "lat-pulldown"]), wrist: wrist, summary: head(0.02))
            #expect(right.exerciseId == ohp && right.confidence > 0.6 && right.candidateExerciseIds.last == "pull-up")
        }
        // The hand did not move either, so it was no press. The user has to say what it was.
        let still = HeadphoneWristFusion.fuse(event("pull-up", [ohp]), wrist: Self.onTheBar, summary: head(0.02))
        #expect(still.exerciseId == "pull-up" && still.confidence < 0.4)
        let between = event("pull-up", [ohp])
        #expect(HeadphoneWristFusion.fuse(between, wrist: Self.onTheBar, summary: head(0.15)) == between, "could be either")
    }

    @Test("Face down it is a push-up, upright a dip")
    func pushUpOrDip() {
        for wrist in [Self.onTheFloor, Wrist(meanGravity: Self.onTheFloor.meanGravity)] {
            let pushUp = HeadphoneWristFusion.fuse(event("tricep-dip", ["push-up"]), wrist: wrist, summary: head(0.28, .prone))
            #expect(pushUp.exerciseId == "push-up" && pushUp.confidence > 0.8 && pushUp.candidateExerciseIds == ["push-up", "tricep-dip"])
            let dip = HeadphoneWristFusion.fuse(event("push-up", ["tricep-dip"]), wrist: wrist, summary: head(0.28, .upright))
            #expect(dip.exerciseId == "tricep-dip" && dip.confidence > 0.8 && dip.candidateExerciseIds == ["tricep-dip", "push-up"])
        }
        let leaning = event("push-up", ["tricep-dip"])
        #expect(HeadphoneWristFusion.fuse(leaning, wrist: Self.onTheFloor, summary: head(0.28, .hinged)) == leaning)
        #expect(HeadphoneWristFusion.fuse(leaning, wrist: Self.onTheFloor, summary: head(0.05, .upright)) == leaning)
        let known = HeadphoneWristFusion.fuse(event("push-up", ["chest-dip"]), wrist: Self.onTheFloor, summary: head(0.28))
        #expect(known.exerciseId == "chest-dip")
    }

    @Test("Lifts that move the hand and the head together keep their name", arguments: [
        ("barbell-back-squat", -0.8), ("barbell-thruster", -0.9), ("dumbbell-squat", 0.98), ("barbell-deadlift", 0.99),
        ("dumbbell-lunge", 0.97), ("dumbbell-calf-raise", 0.98),
    ])
    func movingHand(id: String, gravity: Double) {
        let event = event(id, ["pull-up", "tricep-dip", "push-up"], velocity: 0.5)
        for speed in [0.35, nil] {
            for posture in HeadPosture.allCases {
                let wrist = Wrist(meanGravity: [gravity, 0.1, 0.1], speed: speed)
                #expect(HeadphoneWristFusion.fuse(event, wrist: wrist, summary: head(0.5, posture)) == event)
            }
        }
    }

    @Test("Lying below the bar it is a row, and an unknown set gets a name")
    func rowsAndUnknown() {
        let row = event("inverted-row", ["pull-up"])
        #expect(HeadphoneWristFusion.fuse(row, wrist: Self.onTheBar, summary: head(0.35, .supine)) == row)
        let unknown = DetectedSetEvent(
            exerciseId: DetectedSetEvent.unknownExerciseId, candidateExerciseIds: [], confidence: 0, reps: 6,
            startedAt: now, endedAt: now, embedding: []
        )
        let named = HeadphoneWristFusion.fuse(unknown, wrist: Self.onTheBar, summary: head(0.4))
        #expect(named.exerciseId == "pull-up" && named.candidateExerciseIds == ["pull-up"])
    }

    @Test("Body-weight lifts get the speed of the body, its loss and the reps left", arguments: ["pull-up", "push-up", "tricep-dip"])
    func effort(id: String) throws {
        let hard = HeadphoneWristFusion.fuse(event(id), wrist: nil, summary: head(0.4, reps: 8, velocity: 0.36, loss: 38))
        #expect(hard.meanConcentricVelocity == 0.36 && hard.velocityLossPercent == 38)
        #expect(try #require(hard.estimatedRIR) < 1 && hard.suggestedRPE ?? 0 >= 9)
        #expect(try #require(hard.rirConfidence) >= SetSnapshot.usableRIRConfidence)
        let easy = HeadphoneWristFusion.fuse(event(id), wrist: nil, summary: head(0.4, reps: 8, velocity: 0.55, loss: 4))
        #expect(try #require(easy.estimatedRIR) > 4.5 && easy.suggestedRPE ?? 10 <= 5)
    }

    @Test("Two sensors that agree are surer than one, and the head counts for more when they do not")
    func combinedEffort() throws {
        let summary = head(0.4, reps: 8, velocity: 0.4, loss: 20)
        let alone = try #require(HeadphoneWristFusion.fuse(event("pull-up"), wrist: nil, summary: summary).estimatedRIR)
        let agreeing = HeadphoneWristFusion.fuse(event("pull-up", rir: alone, rirConfidence: 0.6), wrist: nil, summary: summary)
        #expect(abs(try #require(agreeing.estimatedRIR) - alone) < 0.1)
        let doubting = HeadphoneWristFusion.fuse(event("pull-up", rir: 0.2, rirConfidence: 0.6), wrist: nil, summary: summary)
        let rir = try #require(doubting.estimatedRIR)
        #expect(rir < alone && rir > (alone + 0.2) / 2)
        #expect(try #require(agreeing.rirConfidence) > #require(doubting.rirConfidence))
    }

    @Test("Speed is taken over only where it belongs")
    func effortLimits() {
        let full = head(0.4, reps: 8, velocity: 0.4, loss: 30)
        let bench = event("barbell-bench-press", velocity: 0.5, rir: 3, rirConfidence: 0.6)
        #expect(HeadphoneWristFusion.fuse(bench, wrist: nil, summary: full) == bench, "the wrist measures the bar itself")
        let long = event("pull-up", reps: 20)
        #expect(HeadphoneWristFusion.fuse(long, wrist: nil, summary: full) == long, "the head missed most of it")
        let plain = event("pull-up")
        #expect(HeadphoneWristFusion.fuse(plain, wrist: nil, summary: head(0.4, reps: 8, velocity: .nan, loss: 30)) == plain)
        let short = HeadphoneWristFusion.fuse(event("pull-up", reps: 2), wrist: nil, summary: head(0.4, reps: 2, velocity: 0.4))
        #expect(short.meanConcentricVelocity == 0.4 && short.velocityLossPercent == nil && short.estimatedRIR == nil)
        let failed = HeadphoneWristFusion.fuse(event("pull-up", rir: 0, rirConfidence: 0.9, failed: true), wrist: nil, summary: full)
        #expect(failed.velocityLossPercent == 30 && failed.estimatedRIR == 0, "a failed rep has the last word")
    }
}

// MARK: - Pipeline

@Suite("Headphones in the detection pipeline")
struct HeadphonePipelineTests {
    /// A model that sees the same exercises in every window that moves.
    private struct Model: ExerciseInferenceBackend {
        let probabilities: [String: Double]

        func infer(_ window: [IMUSample]) throws -> InferenceOutput {
            InferenceOutput(
                activeProbability: 0.95, classProbabilities: probabilities,
                embedding: [Float](repeating: 0.125, count: 64)
            )
        }
    }

    private static let clock: @Sendable (Double) -> Date = { now.addingTimeInterval($0) }

    private func pipeline(_ model: [String: Double], isEnabled: Bool = true) -> MotionDetectionPipeline {
        MotionDetectionPipeline(
            backend: Model(probabilities: model), config: AutoDetectionConfig(airPodsMotionFusionEnabled: isEnabled),
            date: Self.clock
        )
    }

    /// The same reps seen from the wrist and from the head.
    private func recordings(
        _ lift: LiftSimulator.Lift, travel: Double, pose: HeadSimulator.Pose = .init(), tail: Double = 9
    ) -> (wrist: [IMUSample], head: [HeadphoneMotionSample]) {
        let ups = (0 ..< 8).map { 1 + 0.09 * Double($0) }
        let wrist = LiftSimulator.set(lift, ups.map { LiftSimulator.Rep(up: $0, down: 1.3, pause: 0.3) }, tail: tail)
        let head = simulate(pose) {
            $0.hold(3)
            $0.lift(ups.map { Rep(up: $0, down: 1.3, pause: 0.3) }, travel: travel, lowersFirst: lift.isLoweredFirst)
            $0.hold(tail)
        }
        return (wrist, head.samples())
    }

    private enum Feed { case nothing, tracker, disconnected, late }

    private func run(
        _ recordings: (wrist: [IMUSample], head: [HeadphoneMotionSample]), on pipeline: MotionDetectionPipeline,
        _ feed: Feed = .tracker
    ) async throws -> DetectedSetEvent {
        let tracker = HeadphoneMotionTracker(date: Self.clock)
        var events: [DetectedSetEvent] = []
        for start in stride(from: 0, to: recordings.wrist.count, by: 25) {
            let batch = recordings.wrist[start ..< min(start + 25, recordings.wrist.count)]
            let first = try #require(batch.first).timestamp, last = try #require(batch.last).timestamp
            _ = await tracker.process(recordings.head.filter { first ..< last + 0.01 ~= $0.timestamp })
            var summary = await tracker.summary
            switch feed {
            case .nothing: break
            case .tracker: await pipeline.updateHeadphoneSummary(summary)
            case .disconnected:
                summary.isConnected = false
                await pipeline.updateHeadphoneSummary(summary)
            case .late:
                summary.timestamp -= 16
                await pipeline.updateHeadphoneSummary(summary)
            }
            for case .setCompleted(let event) in await pipeline.process(Array(batch)) { events.append(event) }
        }
        #expect(events.count == 1)
        return try #require(events.first)
    }

    /// Everything but the identity, which is new for every event.
    private func same(_ a: DetectedSetEvent, _ b: DetectedSetEvent) -> Bool {
        func bare(_ event: DetectedSetEvent) -> DetectedSetEvent {
            DetectedSetEvent(
                id: UUID(uuidString: "00000000-0000-0000-0000-000000000001") ?? UUID(), exerciseId: event.exerciseId,
                candidateExerciseIds: event.candidateExerciseIds, confidence: event.confidence, reps: event.reps,
                startedAt: event.startedAt, endedAt: event.endedAt, meanConcentricVelocity: event.meanConcentricVelocity,
                velocityLossPercent: event.velocityLossPercent, suggestedRPE: event.suggestedRPE, embedding: event.embedding,
                estimatedRIR: event.estimatedRIR, rirConfidence: event.rirConfidence, reachedFailure: event.reachedFailure,
                failedRepDetected: event.failedRepDetected, grinderScore: event.grinderScore,
                repTelemetry: event.repTelemetry, effort: event.effort
            )
        }
        return bare(a) == bare(b)
    }

    @Test("Without usable headphones every set comes out exactly as before", arguments: [
        LiftSimulator.Lift.press, .curl, .pushUp, .pullUp,
    ])
    func zeroRegression(lift: LiftSimulator.Lift) async throws {
        // With more exercises, sums depend on the random order of a dictionary in their last digit.
        let model = [ohp: 0.6, "pull-up": 0.3]
        let recordings = recordings(lift, travel: 0.4)
        let before = try await run(recordings, on: pipeline(model), .nothing)
        #expect(try await same(run(recordings, on: pipeline(model), .disconnected), before))
        #expect(try await same(run(recordings, on: pipeline(model), .late), before), "older than 15 s")
        #expect(try await same(run(recordings, on: pipeline(model, isEnabled: false), .tracker), before))
        let forgotten = pipeline(model)
        await forgotten.updateHeadphoneSummary(HeadphoneMotionSummary(timestamp: Self.clock(110), isConnected: true, verticalDisplacementMeters: 0.5))
        await forgotten.updateHeadphoneSummary(nil)
        #expect(try await same(run(recordings, on: forgotten, .nothing), before))
    }

    @Test("Pull-ups get their lifting speed, although the head is still again when the set is reported")
    func pullUps() async throws {
        let recordings = recordings(.pullUp, travel: 0.45, pose: .init(height: 1.9, pitch: -15))
        let plain = try await run(recordings, on: pipeline([ohp: 0.5, "pull-up": 0.4]), .nothing)
        let fused = try await run(recordings, on: pipeline([ohp: 0.5, "pull-up": 0.4]))
        #expect(fused.exerciseId == "pull-up" && fused.reps == plain.reps && fused.confidence > plain.confidence)
        #expect(fused.startedAt == plain.startedAt && fused.endedAt == plain.endedAt)
        #expect(abs(try #require(fused.meanConcentricVelocity) - 0.35) < 0.03)
        #expect(25 ... 42 ~= fused.velocityLossPercent ?? 0)
        #expect(try #require(fused.estimatedRIR) < 3 && fused.rirConfidence ?? 0 >= SetSnapshot.usableRIRConfidence)
        #expect(fused.repTelemetry == plain.repTelemetry && fused.effort == plain.effort, "what the wrist measured stays")
    }

    @Test("A sure model gives way to a head that is upright or face down")
    func pushUpsAndDips() async throws {
        let dips = recordings(.pushUp, travel: 0.3, pose: .init(height: 1.9, pitch: 8))
        #expect(try await run(dips, on: pipeline(["push-up": 0.9]), .nothing).exerciseId == "push-up")
        let dip = try await run(dips, on: pipeline(["push-up": 0.9]))
        #expect(dip.exerciseId == "tricep-dip" && dip.meanConcentricVelocity ?? 0 > 0.15)

        let pushUps = recordings(.pushUp, travel: 0.3, pose: .init(height: 0.5, pitch: 78))
        #expect(try await run(pushUps, on: pipeline(["tricep-dip": 0.9]), .nothing).exerciseId == "tricep-dip")
        let pushUp = try await run(pushUps, on: pipeline(["tricep-dip": 0.9]))
        #expect(pushUp.exerciseId == "push-up" && pushUp.velocityLossPercent != nil && pushUp.estimatedRIR != nil)
    }

    @Test("A press that the model takes for a pull-up is measured as a press")
    func presses() async throws {
        let model = ["pull-up": 0.6, ohp: 0.35]
        let press = recordings(.press, travel: 0.01)
        let wrong = try await run(press, on: pipeline(model), .nothing)
        #expect(wrong.exerciseId == "pull-up" && wrong.effort?.isFixedHand == true)
        let fused = try await run(press, on: pipeline(model))
        #expect(fused.exerciseId == ohp && fused.effort?.isFixedHand == false)
        #expect(abs(try #require(fused.meanConcentricVelocity) - 0.35) < 0.05)
        #expect(fused.repTelemetry.allSatisfy { $0.concentricVelocity != nil })
    }

    @Test("The next set knows the corrected exercise")
    func remembersTheCorrection() async throws {
        let pipeline = pipeline(["push-up": 0.9])
        let dip = try await run(recordings(.pushUp, travel: 0.3, pose: .init(height: 1.9, pitch: 8)), on: pipeline)
        #expect(dip.exerciseId == "tricep-dip")
        #expect(await pipeline.recordUserCorrection(event: dip, confirmedExerciseId: "tricep-dip").map(\.exerciseId) == ["tricep-dip"])
    }
}

@Suite("Head motion during a set")
struct HeadphoneMotionHistoryTests {
    private func summary(
        at seconds: Double, _ travel: Double, _ posture: HeadPosture = .upright, reps: Int = 0, isTurning: Bool = false
    ) -> HeadphoneMotionSummary {
        HeadphoneMotionSummary(
            timestamp: now.addingTimeInterval(seconds), isConnected: true, verticalDisplacementMeters: travel,
            meanConcentricVelocityMps: reps > 0 ? 0.4 : nil, headPosture: posture, repCount: reps,
            isHeadTurnArtifact: isTurning, repDisplacementMeters: reps > 0 ? 0.42 : nil
        )
    }

    private func merged(_ summaries: [HeadphoneMotionSummary], now seconds: Double = 25) -> HeadphoneMotionSummary? {
        var history = HeadphoneMotionHistory()
        summaries.forEach { history.append($0) }
        return history.summary(from: now, to: now.addingTimeInterval(20), now: now.addingTimeInterval(seconds))
    }

    @Test("Describes the set and not the rest after it")
    func duringTheSet() throws {
        let set = stride(from: 0.5, through: 20, by: 0.5).map { summary(at: $0, 0.3, .prone, reps: Int($0 / 2.5)) }
        let rest = stride(from: 20.5, through: 25, by: 0.5).map { summary(at: $0, $0 < 23 ? 1.1 : 0, .upright, reps: 8) }
        let head = try #require(merged(set + rest))
        #expect(head.verticalDisplacementMeters == 0.3 && head.headPosture == .prone && head.repCount == 8)
        #expect(!head.isHeadTurnArtifact && head.repDisplacementMeters == 0.42)
    }

    @Test("A glance to the side does not matter, but a head that keeps turning says nothing")
    func turning() {
        let times = Array(stride(from: 2.0, through: 20, by: 0.5))
        #expect(merged(times.map { summary(at: $0, 0.3, isTurning: $0 < 6) })?.isHeadTurnArtifact == false)
        #expect(merged(times.map { summary(at: $0, 0.03, isTurning: $0 < 15) })?.isHeadTurnArtifact == true)
    }

    @Test("Only the reps count when nothing arrived during the set")
    func afterTheSet() throws {
        let late = try #require(merged([summary(at: 24, 0.02, .upright, reps: 8)]))
        #expect(late.repDisplacementMeters == 0.42 && late.headPosture == .unknown && late.repCount == 8)
        #expect(merged([summary(at: 24, 0.02)]) == nil, "a head that is still after the set proves nothing")
        #expect(merged([]) == nil)
    }

    @Test("Old summaries and lost headphones say nothing, and a clock that was set back starts over")
    func stale() {
        let set = stride(from: 2.0, through: 20, by: 0.5).map { summary(at: $0, 0.3) }
        #expect(merged(set, now: 34) != nil && merged(set, now: 36) == nil)
        #expect(merged(set + [HeadphoneMotionSummary(timestamp: now.addingTimeInterval(21), isConnected: false)]) == nil)
        #expect(merged([summary(at: 5000, 0.9)] + set)?.verticalDisplacementMeters == 0.3)
    }
}

@Suite("Headphone settings")
struct HeadphoneSettingsTests {
    @Test("Settings from before this version turn it on, and the choice survives")
    func config() throws {
        let old = try KinetixJSON.decode(AutoDetectionConfig.self, from: Data(#"{"minimumRepThreshold":5}"#.utf8))
        #expect(old.airPodsMotionFusionEnabled && old == AutoDetectionConfig(minimumRepThreshold: 5))
        let off = AutoDetectionConfig(airPodsMotionFusionEnabled: false)
        #expect(try !KinetixJSON.decode(AutoDetectionConfig.self, from: KinetixJSON.encode(off)).airPodsMotionFusionEnabled)
    }
}
