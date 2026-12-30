import XCTest
@testable import OpenWatchIMU

// MARK: - Simulated wrist motion

/// Builds wrist motion from the path of the hand and the angle of the forearm, so acceleration, rotation and
/// gravity always agree with each other. Signs follow Core Motion: gravity points down and `userAcceleration`
/// points opposite to the real acceleration.
private struct WristSimulator {
    static let rate = IMUSample.sampleRate

    struct Rep {
        var down = 1.2
        var bottomPause = 0.0
        var up = 1.0
        var topPause = 0.0

        /// - Parameter seconds: Length of the whole rep.
        static func tempo(_ seconds: Double) -> Rep { Rep(down: seconds * 0.55, up: seconds * 0.45) }
    }

    private(set) var samples: [IMUSample] = []
    private var time = 100.0
    private var random = SplitMix64(seed: 7)

    /// 0 hangs straight down, pi points straight up.
    private var restingAngle: Double
    /// Unsteadiness of the forearm in degrees, spread over several rhythms faster than a rep.
    var wobble = 0.0
    /// How far the wrist is turned about the forearm, in degrees. The grip decides that, and how tight the strap is.
    var roll = 0.0

    init(restingAngle: Double = .pi) {
        self.restingAngle = restingAngle
    }

    mutating func rest(_ seconds: Double) {
        append(count: Int(seconds * Self.rate)) { [restingAngle] _ in (0, 0, restingAngle) }
    }

    /// The hand moves straight down and up again with the forearm vertical, as in a bench press.
    mutating func press(_ reps: [Rep], range: Double = 0.45) {
        append(Self.progress(reps)) { (0, -range * $0, .pi - 0.12 * $0) }
    }

    /// The forearm turns around a fixed elbow, starting with the hand at the thigh.
    mutating func curl(_ reps: [Rep], forearm: Double = 0.27) {
        restingAngle = 0.1
        append(Self.progress(reps)) { progress in
            let angle = 0.1 + 2.3 * progress
            return (forearm * sin(angle), -forearm * cos(angle), angle)
        }
    }

    /// Any lift that moves the hand: how far it goes up, and how far the forearm turns on the way.
    mutating func haul(_ reps: [Rep], up: Double, forward: Double, turn: Double) {
        let start = restingAngle
        append(Self.progress(reps)) { (forward * $0, up * $0, start + turn * $0) }
    }

    /// Small circles of the hands while the feet leave the ground twice in each of them.
    mutating func skipRope(_ seconds: Double, turn: Double = 1.04) {
        restingAngle = 0.9
        append(count: Int(seconds * Self.rate)) { time in
            let phase = 2 * Double.pi * time / turn
            // Between two landings the body is in free fall.
            let flight = time.truncatingRemainder(dividingBy: turn / 2) - turn / 4
            let height = 0.5 * 9.8 * (turn * turn / 16 - flight * flight)
            return (0.08 * cos(phase), 0.6 * height + 0.08 * sin(phase), 0.9 + 0.3 * sin(phase))
        }
    }

    mutating func walk(_ seconds: Double, stride: Double = 1.1) {
        restingAngle = 0.2
        append(count: Int(seconds * Self.rate)) { time in
            let phase = 2 * Double.pi * time / stride
            let angle = 0.2 + 0.28 * sin(phase)
            // The body rises and falls once per step, twice per arm swing, and each heel strike adds a jolt.
            let body = 0.025 * cos(2 * phase) + 0.003 * cos(4 * phase + 1)
            return (0.55 * sin(angle), -0.55 * cos(angle) + body, angle)
        }
    }

    /// Level strokes with the hands low, as on wheel rims.
    mutating func pushWheels(_ seconds: Double, stroke: Double = 1.1) {
        restingAngle = 0.6
        append(count: Int(seconds * Self.rate)) { time in
            let phase = 2 * Double.pi * time / stroke
            return (0.18 * sin(phase), 0.02 * cos(phase), 0.6 + 0.25 * sin(phase))
        }
    }

    // MARK: The hand holds the floor or a bar

    /// Hands on the floor, arms straight below the shoulders.
    static let plank = 0.12
    /// Hands on parallel bars. The forearm leans the other way, as the shoulders come forward over the hands.
    static let bars = -0.12
    /// Hanging from a bar.
    static let hang = Double.pi - 0.15
    /// The same with the palms towards the face, as for a chin-up. The forearm then leans the other way.
    static let underhand = Double.pi + 0.15

    /// Reps in which the forearm rocks over a hand that stays put. The watch sits 8 cm from the hand.
    /// - Parameters:
    ///   - posture: Angle of the forearm between reps. The rest of the wrist's path follows from it.
    ///   - degrees: How far the forearm leans in the middle of a rep.
    ///   - swingBack: Part of the lean that is lost again at the turning point, as when the elbows flare.
    mutating func rock(_ reps: [Rep], from posture: Double, degrees: Double, swingBack: Double = 0) {
        restingAngle = posture
        let lean = degrees * .pi / 180 * (posture < 0 || (posture > 2 && posture < .pi) ? -1 : 1)
        append(Self.progress(reps)) { progress in
            Self.planted(posture + lean * (progress - swingBack * pow(progress, 6)))
        }
    }

    private static func planted(_ angle: Double) -> (Double, Double, Double) {
        (-0.08 * sin(angle), 0.08 * cos(angle), angle)
    }

    /// Reps that all take about `seconds`, but never exactly.
    static func uneven(_ count: Int, seconds: Double) -> [Rep] {
        let drift = [0, 0.07, -0.05, 0.04, -0.08, 0.02, 0.09, -0.03]
        return (0 ..< count).map { i in .tempo(seconds * (1 + drift[i % drift.count] + 0.01 * Double(i))) }
    }

    /// Reps that get slower, each of them never exactly as long as planned.
    /// - Parameter last: How much longer the last one takes than the first.
    static func tiring(_ count: Int, seconds: Double, last: Double) -> [Rep] {
        let drift = [0.02, -0.04, 0.03, -0.02, 0.04]
        return (0 ..< count).map { i in
            let tired = count > 1 ? Double(i) / Double(count - 1) : 0
            return .tempo(seconds * (1 + (last - 1) * tired) * (1 + drift[i % drift.count]))
        }
    }

    /// Moves the hand and the forearm to a new place, as when getting down to the floor or reaching for a bar.
    mutating func move(to angle: Double, forward: Double, up: Double, seconds: Double) {
        let start = restingAngle
        restingAngle = angle
        append(Self.progress([.init(down: seconds, up: 0)])) { progress in
            (forward * progress, up * progress, start + (angle - start) * progress)
        }
    }

    /// Standing, then a whole set, then standing again. Getting into position and out of it moves the wrist far
    /// more than the reps do.
    static func plantedSet(
        _ reps: [Rep], from posture: Double, degrees: Double, wobble: Double = 0.5, swingBack: Double = 0
    ) -> [IMUSample] {
        var simulator = WristSimulator(restingAngle: 0.15)
        simulator.wobble = wobble
        simulator.rest(5)
        if posture > 2 {
            simulator.move(to: posture, forward: 0.3, up: 1.4, seconds: 1.1)
        } else {
            simulator.move(to: 1.1, forward: 0.4, up: -0.5, seconds: 1)
            simulator.move(to: posture, forward: 0.2, up: -0.3, seconds: 0.9)
        }
        simulator.rest(1.2)
        simulator.rock(reps, from: posture, degrees: degrees, swingBack: swingBack)
        simulator.rest(0.8)
        if posture > 2 {
            simulator.move(to: 0.3, forward: -0.3, up: -1.4, seconds: 0.7)
        } else {
            simulator.move(to: 1.2, forward: -0.2, up: 0.4, seconds: 0.9)
            simulator.move(to: 0.15, forward: -0.4, up: 0.4, seconds: 0.9)
        }
        simulator.rest(1)
        simulator.walk(8)
        simulator.rest(5)
        return simulator.samples
    }

    // MARK: Not a set

    mutating func run(_ seconds: Double, stride: Double = 0.74) {
        restingAngle = 1.4
        append(count: Int(seconds * Self.rate)) { time in
            let phase = 2 * Double.pi * time / stride
            let angle = 1.4 + 0.45 * sin(phase)
            return (0.27 * sin(angle), -0.27 * cos(angle) + 0.04 * cos(2 * phase), angle)
        }
    }

    /// Wrists on a desk, twitching with every key.
    mutating func type(_ seconds: Double) {
        restingAngle = 1.55
        append(count: Int(seconds * Self.rate)) { time in
            let keys = sin(2 * .pi * 5.3 * time) + 0.7 * sin(2 * .pi * 3.9 * time + 1)
            let burst = max(0, sin(2 * .pi * time / 3.7))
            return (0, 0.0006 * burst * keys, 1.55 + 0.012 * burst * keys + 0.02 * sin(2 * .pi * time / 9))
        }
    }

    mutating func shake(_ seconds: Double) {
        restingAngle = 0.5
        append(count: Int(seconds * Self.rate)) { time in
            let angle = 0.5 + 0.35 * sin(2 * .pi * 4.2 * time)
            return (0.3 * sin(angle), -0.3 * cos(angle), angle)
        }
    }

    /// Lifts the forearm, holds it there and lets it down again, with uneven breaks.
    mutating func raise(to angle: Double, holding seconds: [Double], breaks: [Double]) {
        for (hold, rest) in zip(seconds, breaks) {
            let start = restingAngle
            move(to: angle, forward: 0.2, up: 0.3, seconds: 0.7)
            self.rest(hold)
            move(to: start, forward: -0.2, up: -0.3, seconds: 0.8)
            self.rest(rest)
        }
    }

    /// Holds a plank or hangs still while breathing.
    mutating func hold(_ seconds: Double, posture: Double, breath: Double = 1.2) {
        restingAngle = posture
        append(count: Int(seconds * Self.rate)) { time in
            Self.planted(posture + breath * .pi / 180 * sin(2 * .pi * time / 3.6))
        }
    }

    /// Hangs from a bar while the body swings like a pendulum, which keeps its period to the hundredth of a second.
    /// - Parameter fading: Seconds after which the swing has lost two thirds of its size.
    mutating func swing(_ seconds: Double, degrees: Double, period: Double, fading: Double = .infinity) {
        restingAngle = Self.hang
        append(count: Int(seconds * Self.rate)) { time in
            let size = degrees / 2 * .pi / 180 * exp(-time / fading)
            return Self.planted(Self.hang + size * sin(2 * .pi * time / period))
        }
    }

    /// Hangs or holds a plank while drifting about without any rhythm.
    mutating func drift(_ seconds: Double, posture: Double, degrees: Double) {
        restingAngle = posture
        append(count: Int(seconds * Self.rate)) { time in
            let wander = sin(0.83 * time) + 0.8 * sin(1.31 * time + 1) + 0.7 * sin(2.17 * time + 2) + 0.5 * sin(3.05 * time)
            return Self.planted(posture + degrees / 2 * .pi / 180 * wander / 2.2)
        }
    }

    /// Everyday motion that must never look like a set.
    static let hardNegatives: [(name: String, samples: [IMUSample])] = {
        func simulate(from angle: Double = 0.15, _ activity: (inout WristSimulator) -> Void) -> [IMUSample] {
            var simulator = WristSimulator(restingAngle: angle)
            simulator.wobble = 0.5
            simulator.rest(4)
            activity(&simulator)
            simulator.rest(8)
            return simulator.samples
        }
        return [
            ("resting", simulate { $0.rest(45) }),
            ("resting on the thighs", simulate(from: 1.3) { $0.rest(45) }),
            ("typing", simulate(from: 1.55) { $0.type(60) }),
            ("walking", simulate { $0.walk(60) }),
            ("running", simulate { $0.run(60) }),
            ("checking the time", simulate { $0.raise(to: 1.7, holding: [2, 3.5, 1.6, 2.8], breaks: [6, 4, 9, 5]) }),
            ("shaking the arms", simulate { $0.shake(5); $0.rest(6); $0.shake(4) }),
            ("drinking", simulate { $0.raise(to: 2.4, holding: [3.2, 2.1, 4.4], breaks: [5, 9, 6]) }),
            ("plank", simulate { $0.move(to: plank, forward: 0.4, up: -0.8, seconds: 1.5); $0.hold(45, posture: plank) }),
            ("hanging", simulate { $0.move(to: hang, forward: 0.2, up: 1.4, seconds: 1); $0.hold(30, posture: hang) }),
        ]
    }()

    /// Timestamp of the next sample.
    var now: Double { time }

    /// Leaves a hole in the stream, as when the sensor stops.
    mutating func skip(_ seconds: Double) { time += seconds }

    /// How far each rep is from its start, 0...1, at every sample.
    private static func progress(_ reps: [Rep]) -> [Double] {
        var values: [Double] = []
        func ease(_ seconds: Double, _ shape: (Double) -> Double) {
            let count = Int((seconds * rate).rounded())
            values += (0 ..< count).map { shape(Double($0) / Double(max(count, 1))) }
        }
        for rep in reps {
            ease(rep.down) { (1 - cos(.pi * $0)) / 2 }
            ease(rep.bottomPause) { _ in 1 }
            ease(rep.up) { (1 + cos(.pi * $0)) / 2 }
            ease(rep.topPause) { _ in 0 }
        }
        return values
    }

    private mutating func append(_ progress: [Double], _ pose: (Double) -> (Double, Double, Double)) {
        append(count: progress.count) { time in
            pose(progress[min(progress.count - 1, max(0, Int((time * Self.rate).rounded())))])
        }
    }

    /// - Parameter path: Forward position and height in metres, and forearm angle, at a time in seconds.
    private mutating func append(count: Int, _ path: (Double) -> (forward: Double, up: Double, angle: Double)) {
        let step = 1 / Self.rate
        let clock = time
        let wobble = wobble * .pi / 180
        func pose(_ t: Double) -> (forward: Double, up: Double, angle: Double) {
            var result = path(max(0, t))
            guard wobble > 0 else { return result }
            for (rhythm, share) in [(0.83, 0.8), (1.37, 0.6), (2.3, 0.4)] {
                result.angle += wobble * share * sin(2 * .pi * rhythm * (clock + t) + 7 * rhythm)
            }
            return result
        }
        for i in 0 ..< count {
            let t = Double(i) * step
            let (a, b, c) = (pose(t - step), pose(t), pose(t + step))
            let forward = (a.forward - 2 * b.forward + c.forward) / (step * step) / 9.80665
            let up = (a.up - 2 * b.up + c.up) / (step * step) / 9.80665
            let turn = (c.angle - a.angle) / (2 * step)
            // +X runs along the forearm to the hand, +Z out of the watch face.
            let (sine, cosine) = (sin(b.angle), cos(b.angle))
            let (tipped, level) = (sin(roll * .pi / 180), cos(roll * .pi / 180))
            let outward = -(forward * cosine + up * sine)
            samples.append(IMUSample(
                timestamp: time,
                ax: noise(0.008, -(forward * sine - up * cosine)),
                ay: noise(0.008, outward * tipped),
                az: noise(0.008, outward * level),
                gx: noise(0.02, 0),
                gy: noise(0.02, -turn * level),
                gz: noise(0.02, turn * tipped),
                gravX: Float(cosine), gravY: Float(-sine * tipped), gravZ: Float(-sine * level)
            ))
            time += step
        }
    }

    private mutating func noise(_ level: Double, _ value: Double) -> Float {
        Float(value + level * (random.unit() + random.unit() + random.unit() - 1.5) * 2)
    }

    static func press(_ reps: Int, tempo: Double = 2.4, lead: Double = 3, tail: Double = 6) -> [IMUSample] {
        var simulator = WristSimulator()
        simulator.rest(lead)
        simulator.press(Array(repeating: .tempo(tempo), count: reps))
        simulator.rest(tail)
        return simulator.samples
    }

    static func curl(_ reps: Int, tempo: Double = 2.4, lead: Double = 3, tail: Double = 6) -> [IMUSample] {
        var simulator = WristSimulator(restingAngle: 0.1)
        simulator.rest(lead)
        simulator.curl(Array(repeating: .tempo(tempo), count: reps))
        simulator.rest(tail)
        return simulator.samples
    }
}

/// A bodyweight exercise in which the hand stays put. Ranges cover strict, slow form.
private struct PlantedLift {
    let exerciseId: String
    let posture: Double
    let degrees: [Double]
    let tempos: [Double]
    let reps: [Int]

    static let pushUp = PlantedLift(
        exerciseId: "push-up", posture: WristSimulator.plank, degrees: [10, 15, 25], tempos: [1.6, 2.4, 3.5], reps: [5, 12]
    )
    static let pullUp = PlantedLift(
        exerciseId: "pull-up", posture: WristSimulator.hang, degrees: [8, 14, 20], tempos: [2.4, 3.2, 4], reps: [3, 10]
    )
    static let dip = PlantedLift(
        exerciseId: "tricep-dip", posture: WristSimulator.bars, degrees: [12, 20, 28], tempos: [2, 2.6, 3.4], reps: [5, 10]
    )
    static let all = [pushUp, pullUp, dip]
    static let chinUp = PlantedLift(
        exerciseId: "pull-up", posture: WristSimulator.underhand, degrees: [8, 14, 20], tempos: [2.4, 3.2, 4], reps: [3, 10]
    )

    /// Calls `body` with every combination.
    func forEach(_ body: (_ degrees: Double, _ tempo: Double, _ reps: Int) -> Void) {
        for degrees in degrees { for tempo in tempos { for reps in reps { body(degrees, tempo, reps) } } }
    }

    /// The strictest, slowest and longest sets, and an easy one.
    var sessions: [(degrees: Double, tempo: Double, reps: Int)] {
        [
            (degrees[0], tempos[1], reps[1]), (degrees[1], tempos[2], reps[0]),
            (degrees[1], tempos[0], reps[1]), (degrees[2], tempos[1], reps[0]),
        ]
    }

    /// Only the reps, with a moment of holding still on either side.
    func reps(_ count: Int, tempo: Double, degrees: Double, swingBack: Double = 0) -> [IMUSample] {
        var simulator = WristSimulator(restingAngle: posture)
        simulator.wobble = 0.5
        simulator.rest(2)
        simulator.rock(WristSimulator.uneven(count, seconds: tempo), from: posture, degrees: degrees, swingBack: swingBack)
        simulator.rest(2)
        return simulator.samples
    }

    /// From standing to standing.
    func session(_ count: Int, tempo: Double, degrees: Double) -> [IMUSample] {
        WristSimulator.plantedSet(WristSimulator.uneven(count, seconds: tempo), from: posture, degrees: degrees)
    }
}

/// A handful of reps, the way people do them: stand about, get hold of the bar, keep still for a moment, lift, let go
/// and walk off.
private struct ShortSet {
    let name: String
    let exerciseId: String
    let reps: Int
    let samples: [IMUSample]
    let time: ClosedRange<Double>

    /// Seconds per rep, and how much longer the last one takes than the first.
    struct Pace {
        let name: String
        let seconds, last: Double

        static let all = [
            Pace(name: "brisk", seconds: 1.4, last: 1), Pace(name: "normal", seconds: 2.2, last: 1),
            Pace(name: "strict", seconds: 3.5, last: 1), Pace(name: "tiring", seconds: 2, last: 1.35),
        ]
    }

    /// - Parameter roll: Turns the wrist about the forearm, in degrees.
    init(_ name: String, _ lift: PlantedLift, reps: Int, pace: Pace, degrees: Double, still: Double = 1.8, roll: Double = 0) {
        var simulator = WristSimulator(restingAngle: 0.15)
        simulator.wobble = 0.5
        simulator.roll = roll
        simulator.rest(4)
        if lift.posture > 2 {
            simulator.move(to: lift.posture, forward: 0.3, up: 1.4, seconds: 1.1)
        } else {
            simulator.move(to: 1.1, forward: 0.4, up: -0.5, seconds: 1)
            simulator.move(to: lift.posture, forward: 0.2, up: -0.3, seconds: 0.9)
        }
        simulator.rest(still)
        let start = simulator.now
        simulator.rock(WristSimulator.tiring(reps, seconds: pace.seconds, last: pace.last), from: lift.posture, degrees: degrees)
        let end = simulator.now
        simulator.rest(0.5)
        if lift.posture > 2 {
            simulator.move(to: 0.3, forward: -0.3, up: -1.4, seconds: 0.7)
        } else {
            simulator.move(to: 1.2, forward: -0.2, up: 0.4, seconds: 0.9)
            simulator.move(to: 0.15, forward: -0.4, up: 0.4, seconds: 0.9)
        }
        simulator.rest(2.5)
        simulator.walk(6)
        simulator.rest(6)
        self.init(name: "\(name), \(pace.name)", exerciseId: lift.exerciseId, reps: reps, samples: simulator.samples, time: start ... end)
    }

    private init(name: String, exerciseId: String, reps: Int, samples: [IMUSample], time: ClosedRange<Double>) {
        (self.name, self.exerciseId, self.reps, self.samples, self.time) = ("\(name) x\(reps)", exerciseId, reps, samples, time)
    }

    /// Heavy sets with a barbell. The last rep takes half as long again.
    static func heavy(reps: Int) -> [ShortSet] {
        let lifts: [(id: String, angle: Double, pause: Double, up: Double, forward: Double, turn: Double)] = [
            ("barbell-bench-press", .pi, 0.2, -0.38, 0.05, -0.12),
            ("barbell-overhead-press", .pi - 0.3, 0.2, 0.48, 0.08, 0.25),
            ("barbell-back-squat", 2.5, 0.5, -0.5, 0.05, 0.3),
            ("barbell-deadlift", 0.12, 0.6, 0.52, -0.05, -0.1),
            ("barbell-bicep-curl", 0.12, 0.1, 0.42, 0.24, 2),
        ]
        return lifts.map { lift in
            var simulator = WristSimulator(restingAngle: 0.15)
            simulator.wobble = 0.6
            simulator.rest(4)
            simulator.move(to: lift.angle, forward: 0.3, up: lift.angle > 2 ? 0.2 : -0.2, seconds: 1.4)
            simulator.rest(2)
            let start = simulator.now
            simulator.haul(WristSimulator.tiring(reps, seconds: 2.4, last: 1.5).map { rep in
                var rep = rep
                rep.topPause = lift.pause
                return rep
            }, up: lift.up, forward: lift.forward, turn: lift.turn)
            let end = simulator.now
            simulator.rest(0.6)
            simulator.move(to: 0.15, forward: -0.3, up: lift.angle > 2 ? -0.2 : 0.2, seconds: 1.3)
            simulator.rest(2.5)
            simulator.walk(6)
            simulator.rest(6)
            return ShortSet(name: lift.id, exerciseId: lift.id, reps: reps, samples: simulator.samples, time: start ... end)
        }
    }

    /// Pull-ups with every grip, push-ups and dips at every pace.
    static func planted(reps: [Int]) -> [ShortSet] {
        let neutral = PlantedLift(exerciseId: "pull-up", posture: WristSimulator.hang, degrees: [], tempos: [], reps: [])
        var sets: [ShortSet] = []
        for (i, pace) in Pace.all.enumerated() {
            for (j, count) in reps.enumerated() {
                let turned = [-25.0, 0, 25][(i + j) % 3]
                func degrees(_ options: [Double]) -> Double { options[(i + j) % options.count] }
                sets += [
                    ShortSet("overhand", .pullUp, reps: count, pace: pace, degrees: degrees([9, 14, 22]), roll: turned),
                    ShortSet("chin-up", .chinUp, reps: count, pace: pace, degrees: degrees([14, 22, 9]), roll: turned),
                    ShortSet("neutral grip", neutral, reps: count, pace: pace, degrees: degrees([22, 9, 14]), roll: 90 + turned),
                    ShortSet("push-up", .pushUp, reps: count, pace: pace, degrees: degrees([12, 18, 25]), roll: turned / 2),
                    ShortSet("dip", .dip, reps: count, pace: pace, degrees: degrees([14, 20, 28]), roll: turned / 2),
                ]
            }
        }
        return sets
    }
}

private struct SplitMix64 {
    private var state: UInt64
    init(seed: UInt64) { state = seed }

    mutating func unit() -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return Double((z ^ (z >> 31)) >> 11) / Double(1 << 53)
    }
}

/// A unit vector that is `similarity` alike to `axis(first)`.
private func embedding(_ first: Int, mixedWith second: Int? = nil, similarity: Float = 1) -> [Float] {
    var vector = [Float](repeating: 0, count: 64)
    vector[first] = similarity
    if let second { vector[second] = (1 - similarity * similarity).squareRoot() }
    return vector
}

private func norm(_ vector: [Float]) -> Float { vector.reduce(0) { $0 + $1 * $1 }.squareRoot() }

private let bench = "barbell-bench-press"
private let curl = "barbell-bicep-curl"
private let row = "barbell-bent-over-row"
private let now = Date(timeIntervalSince1970: 1_800_000_000)

// MARK: - Samples

final class WristOrientationNormalizerTests: XCTestCase {
    private let acceleration = SIMD3<Float>(0.1, 0.2, 0.3)
    private let rotation = SIMD3<Float>(1, 2, 3)
    private let gravity = SIMD3<Float>(-0.6, 0.64, -0.48)

    private func normalize(_ wrist: WristPlacement.Side, _ crown: WristPlacement.Side) -> IMUSample {
        WristOrientationNormalizer(placement: WristPlacement(wrist: wrist, crown: crown)).normalize(
            timestamp: 5, userAcceleration: acceleration, rotationRate: rotation, gravity: gravity
        )
    }

    func testCanonicalPlacementIsUnchanged() {
        let sample = normalize(.left, .right)
        XCTAssertEqual(sample.acceleration, acceleration)
        XCTAssertEqual(sample.rotationRate, rotation)
        XCTAssertEqual(sample.gravity, gravity)
        XCTAssertEqual(sample.timestamp, 5)
    }

    func testCrownLeftTurnsTheFrameHalfway() {
        let sample = normalize(.left, .left)
        XCTAssertEqual(sample.acceleration, acceleration * [-1, -1, 1])
        XCTAssertEqual(sample.rotationRate, rotation * [-1, -1, 1])
        XCTAssertEqual(sample.gravity, gravity * [-1, -1, 1])
    }

    func testRightWristMirrorsTheFrame() {
        let sample = normalize(.right, .right)
        XCTAssertEqual(sample.acceleration, acceleration * [-1, 1, 1])
        XCTAssertEqual(sample.rotationRate, rotation * [1, -1, -1])
        XCTAssertEqual(sample.gravity, gravity * [-1, 1, 1])
    }

    func testRightWristCrownLeftCombinesBoth() {
        let sample = normalize(.right, .left)
        XCTAssertEqual(sample.acceleration, acceleration * [1, -1, 1])
        XCTAssertEqual(sample.rotationRate, rotation * [-1, 1, -1])
        XCTAssertEqual(sample.gravity, gravity * [1, -1, 1])
    }

    /// Gravity seen from a turning watch changes as `dg/dt = -w x g`. A wrong sign for the mirrored rotation
    /// rate breaks this even though each vector on its own still looks plausible.
    func testRotationAndGravityStayConsistentInEveryPlacement() {
        func cross(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> SIMD3<Float> {
            [a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x]
        }
        let change = -cross(rotation, gravity)
        for placement in WristPlacement.allCases {
            let normalizer = WristOrientationNormalizer(placement: placement)
            let sample = normalizer.normalize(
                timestamp: 0, userAcceleration: change, rotationRate: rotation, gravity: gravity
            )
            let expected = -cross(sample.rotationRate, sample.gravity)
            for axis in 0 ..< 3 {
                XCTAssertEqual(sample.acceleration[axis], expected[axis], accuracy: 1e-5, "\(placement)")
            }
        }
    }

    func testDecimatorAveragesAcrossBatches() {
        var decimator = IMUDecimator(sensorRate: 200)
        let raw = (0 ..< 10).map { i in
            IMUSample(
                timestamp: 1000 + Double(i) / 200, acceleration: SIMD3(repeating: Float(i)),
                rotationRate: .zero, gravity: [0, 0, -1]
            )
        }
        let first = decimator.decimate(Array(raw[..<6]))
        let second = decimator.decimate(Array(raw[6...]))
        XCTAssertEqual(first.map(\.ax), [1.5])
        XCTAssertEqual(second.map(\.ax), [5.5])
        XCTAssertEqual(second[0].timestamp - first[0].timestamp, 0.02, accuracy: 1e-9)
        XCTAssertEqual(first[0].gravity, [0, 0, -1])
    }

    func testDecimatorPassesNativeRateThrough() {
        var decimator = IMUDecimator(sensorRate: 50)
        let samples = WristSimulator.press(1)
        XCTAssertEqual(decimator.decimate(samples), samples)
    }
}

// MARK: - Rep counter

final class RepCounterTests: XCTestCase {
    func testCountsPressesAndCurlsAtEveryTempo() {
        var errors: [Int] = []
        for reps in [5, 10, 12] {
            for tempo in [1.3, 2.4, 3.5, 5.0] {
                for (name, samples) in [
                    ("press", WristSimulator.press(reps, tempo: tempo)), ("curl", WristSimulator.curl(reps, tempo: tempo)),
                ] {
                    let count = RepCounter().count(samples)
                    errors.append(abs(count - reps))
                    XCTAssertLessThanOrEqual(abs(count - reps), 1, "\(name): \(count) of \(reps) reps at \(tempo) s")
                }
            }
        }
        XCTAssertLessThan(Double(errors.reduce(0, +)) / Double(errors.count), 0.25)
    }

    func testPausesDoNotSplitReps() {
        var simulator = WristSimulator()
        simulator.rest(3)
        simulator.press(Array(repeating: .init(down: 1.5, bottomPause: 1, up: 1, topPause: 1), count: 8))
        simulator.rest(4)
        XCTAssertEqual(RepCounter().count(simulator.samples), 8, accuracy: 1)
    }

    func testCountsASetThatSlowsDown() {
        var simulator = WristSimulator()
        simulator.rest(3)
        simulator.press((0 ..< 10).map { .init(down: 1.2, up: 0.8 + 0.15 * Double($0)) })
        simulator.rest(4)
        XCTAssertEqual(RepCounter().count(simulator.samples), 10, accuracy: 1)
    }

    func testReportsCadenceAndRepTimes() throws {
        let samples = WristSimulator.press(8, tempo: 2.4, lead: 3)
        let analysis = RepCounter().analyze(samples)
        XCTAssertEqual(try XCTUnwrap(analysis.secondsPerRep), 2.4, accuracy: 0.15)
        XCTAssertGreaterThan(analysis.periodicity, 0.8)
        let first = try XCTUnwrap(analysis.reps.first), last = try XCTUnwrap(analysis.reps.last)
        XCTAssertEqual(first.startedAt, 103, accuracy: 1.3)
        XCTAssertEqual(last.endedAt, 103 + 8 * 2.4, accuracy: 1.3)
        for (rep, next) in zip(analysis.reps, analysis.reps.dropFirst()) {
            XCTAssertLessThan(rep.startedAt, rep.peakAt)
            XCTAssertLessThan(rep.peakAt, rep.endedAt)
            XCTAssertLessThanOrEqual(rep.endedAt, next.startedAt)
        }
    }

    func testIgnoresAStillWrist() {
        var simulator = WristSimulator()
        simulator.rest(60)
        XCTAssertEqual(RepCounter(minimumReps: 1).count(simulator.samples), 0)
    }

    func testIgnoresWalking() {
        for stride in [0.95, 1.1, 1.3] {
            var simulator = WristSimulator(restingAngle: 0.2)
            simulator.walk(30, stride: stride)
            XCTAssertEqual(RepCounter(minimumReps: 1).count(simulator.samples), 0, "stride \(stride) s")
        }
    }

    func testMinimumReps() {
        let five = WristSimulator.press(5)
        let counted = RepCounter(minimumReps: 1).count(five)
        XCTAssertEqual(counted, 5, accuracy: 1)
        XCTAssertEqual(RepCounter(minimumReps: counted).count(five), counted)
        XCTAssertEqual(RepCounter(minimumReps: 8).count(five), 0)
        XCTAssertEqual(RepCounter(minimumReps: 0).minimumReps, 1)
        XCTAssertEqual(RepCounter(minimumReps: 20).minimumReps, 8)
        XCTAssertEqual(RepCounter().minimumReps, 3)
    }

    func testCountsASingleRep() {
        XCTAssertEqual(RepCounter(minimumReps: 1).count(WristSimulator.press(1, tempo: 3)), 1)
    }

    func testWheelchairModeIgnoresPushingButNotLifting() {
        var simulator = WristSimulator(restingAngle: 0.6)
        simulator.pushWheels(20)
        XCTAssertGreaterThan(RepCounter().count(simulator.samples), 10)
        let counter = RepCounter(isWheelchairMode: true)
        XCTAssertEqual(counter.count(simulator.samples), 0)
        XCTAssertEqual(counter.count(WristSimulator.press(10, tempo: 1.3)), 10, accuracy: 1)
        XCTAssertEqual(counter.count(WristSimulator.curl(10, tempo: 1.3)), 10, accuracy: 1)
    }

    /// The hand holds the floor or a bar, so its speed stays below what counts as a rep in any other lift.
    func testCountsRepsOfAPlantedHand() {
        for lift in PlantedLift.all {
            lift.forEach { degrees, tempo, reps in
                let analysis = RepCounter().analyze(lift.reps(reps, tempo: tempo, degrees: degrees))
                let name = "\(lift.exerciseId), \(reps) reps of \(degrees) degrees at \(tempo) s"
                XCTAssertEqual(analysis.reps.count, reps, accuracy: 1, name)
                XCTAssertGreaterThan(analysis.periodicity, 0.6, name)
            }
        }
    }

    func testReportsHowThePlantedArmIsHeld() throws {
        let pushUp = try XCTUnwrap(RepCounter().analyze(PlantedLift.pushUp.reps(8, tempo: 2.4, degrees: 15)).fixedHand)
        XCTAssertGreaterThan(pushUp.meanGravity.x, 0.9)
        XCTAssertLessThan(pushUp.meanGravity.z, -0.1)
        XCTAssertLessThan(pushUp.linearSpeed, 0.08, "slower than any lift that moves the hand")
        XCTAssertEqual(pushUp.tiltSpan * 180 / .pi, 15, accuracy: 4)
        let pullUp = try XCTUnwrap(RepCounter().analyze(PlantedLift.pullUp.reps(6, tempo: 3.2, degrees: 14)).fixedHand)
        XCTAssertLessThan(pullUp.meanGravity.x, -0.9)
    }

    /// Bent elbows can tip the forearm back at the bottom, which gives two humps per rep. Seen in several of the
    /// MM-Fit push-ups.
    func testAForearmThatSwingsBackIsCountedOnce() {
        for swingBack in [0.4, 0.7] {
            let samples = PlantedLift.pushUp.reps(10, tempo: 2, degrees: 22, swingBack: swingBack)
            XCTAssertEqual(RepCounter().count(samples), 10, accuracy: 1, "\(swingBack)")
        }
    }

    /// What a model that knows its business says about a set between two times.
    private func evidence(from start: Double, to end: Double, isNamed: Bool = true) -> LiftingEvidence {
        let windows = stride(from: start - 5, to: end + 5, by: 0.5)
            .map { (time: $0, activity: min(1, max(0, 0.5 + min($0 - start, end - $0)))) }
        return LiftingEvidence(windows, isNamed: isNamed)
    }

    /// A strict pull-up may tilt the forearm by no more than a swaying body does. The model has to vouch for it.
    func testCountsTinySwingsOnlyWhenTheModelIsSure() {
        for lift in [PlantedLift.pullUp, .chinUp, .pushUp] {
            for degrees in [5.0, 6, 7] {
                for tempo in [3.4, 5.5] {
                    let samples = lift.reps(8, tempo: tempo, degrees: degrees)
                    let sure = evidence(from: 102, to: samples[samples.count - 1].timestamp - 2)
                    let count = RepCounter().analyze(samples, evidence: sure).reps.count
                    XCTAssertEqual(count, 8, accuracy: 1, "\(lift.posture), \(degrees) degrees at \(tempo) s")
                }
            }
        }
        let faint = PlantedLift.pullUp.reps(8, tempo: 3.4, degrees: 5)
        XCTAssertEqual(RepCounter().count(faint), 0, "without a model it could be anything")
    }

    /// Getting to the bar and letting go of it moves the wrist far more than the reps in between.
    func testMovementsAroundASetAreNotReps() {
        for lift in [PlantedLift.pullUp, .pushUp, .dip] {
            for reps in lift.reps {
                let samples = lift.session(reps, tempo: lift.tempos[1], degrees: lift.degrees[1])
                let start = 100 + 5 + (lift.posture > 2 ? 1.1 : 1.9) + 1.2
                let end = start + WristSimulator.uneven(reps, seconds: lift.tempos[1]).reduce(0) { $0 + $1.down + $1.up }
                // Two seconds more on either side than the set itself.
                let around = samples.filter { start - 2 ... end + 2 ~= $0.timestamp }
                let analysis = RepCounter().analyze(around, evidence: evidence(from: start, to: end))
                XCTAssertEqual(analysis.reps.count, reps, "\(lift.exerciseId), \(reps) reps")
            }
        }
    }

    /// The arms are straight before the first rep, between the reps and after the last. Filtered, that looks like one
    /// rep more than there are, and two pull-ups were logged as a set of three.
    func testStraightArmsAreNotReps() {
        for reps in [1, 2] {
            for set in ShortSet.planted(reps: [reps]) {
                let around = set.samples.filter { set.time.lowerBound - 1.5 ... set.time.upperBound + 0.5 ~= $0.timestamp }
                let sure = evidence(from: set.time.lowerBound, to: set.time.upperBound)
                let count = RepCounter().analyze(around, evidence: sure).reps.count
                XCTAssertLessThanOrEqual(count, 2, set.name)
            }
        }
    }

    /// In some pull-ups the elbow comes back on another path than it went out, so each rep rocks the forearm twice.
    /// Three pull-ups were logged as six.
    func testBothHalvesOfARepAreOneRep() {
        for turn in [15.0, 25] {
            for (reps, seconds) in [(3, 1.9), (5, 2.6), (10, 3.2)] {
                // Hangs exactly upright, so that turning the wrist in between does not move gravity.
                var simulator = WristSimulator(restingAngle: .pi)
                simulator.wobble = 0.3
                simulator.rest(2)
                for rep in WristSimulator.uneven(reps, seconds: seconds) {
                    for roll in [-turn, turn] {
                        simulator.roll = roll
                        simulator.rock([.tempo((rep.down + rep.up) / 2)], from: .pi, degrees: 18)
                    }
                }
                simulator.rest(2)
                let sure = evidence(from: 102, to: simulator.now - 2)
                let count = RepCounter().analyze(simulator.samples, evidence: sure).reps.count
                XCTAssertEqual(count, reps, "\(reps) reps of \(seconds) s, turned by \(turn) degrees")
            }
        }
    }

    /// The model takes skipping with a rope for lunges and is sure of it.
    func testSkippingIsNeverCounted() {
        var simulator = WristSimulator(restingAngle: 0.9)
        simulator.rest(2)
        simulator.skipRope(12)
        simulator.rest(2)
        let sure = evidence(from: 102, to: 114)
        XCTAssertEqual(RepCounter().analyze(simulator.samples, evidence: sure).reps.count, 0)
    }

    /// The arms come down in the middle of an overhead press and go up again. That is not two more reps.
    func testLettingTheWeightDownInTheMiddleIsNotARep() {
        var simulator = WristSimulator()
        simulator.rest(2)
        simulator.press(Array(repeating: .tempo(2.4), count: 6))
        simulator.move(to: 0.2, forward: 0.1, up: -0.6, seconds: 1.1)
        simulator.rest(1.5)
        simulator.move(to: .pi, forward: -0.1, up: 0.6, seconds: 1.1)
        simulator.press(Array(repeating: .tempo(2.4), count: 6))
        simulator.rest(2)
        XCTAssertEqual(RepCounter().count(simulator.samples), 12, accuracy: 1)
    }

    /// Tired reps get smaller and slower. They still count.
    func testCountsAFadingSet() {
        for (smallest, slowest) in [(0.6, 1.6), (0.7, 2.0), (0.5, 1.3)] {
            var simulator = WristSimulator()
            simulator.rest(3)
            for i in 0 ..< 12 {
                let tired = pow(Double(i) / 11, 2)
                simulator.press([.tempo(2 * (1 + (slowest - 1) * tired))], range: 0.45 * (1 - (1 - smallest) * tired))
            }
            simulator.rest(4)
            let analysis = RepCounter().analyze(simulator.samples)
            XCTAssertEqual(
                analysis.reps.count, 12, accuracy: 1, "\(smallest) of the range at \(slowest) times the pace"
            )
            XCTAssertGreaterThan(analysis.periodicity, 0.7, "changing pace is still a rhythm")
        }
    }

    /// Halfway through, a lifter speeds up. Neither pace may be taken for the other.
    func testCountsASetThatChangesPace() {
        var simulator = WristSimulator(restingAngle: 0.1)
        simulator.rest(3)
        simulator.curl(Array(repeating: .tempo(3.2), count: 7) + Array(repeating: .tempo(1.8), count: 8))
        simulator.rest(4)
        XCTAssertEqual(RepCounter().count(simulator.samples), 15, accuracy: 1)
    }

    func testTellsAPullUpFromASwingingBody() {
        for (degrees, period) in [(5.0, 2.3), (6, 2.6), (7, 2.9)] {
            var simulator = WristSimulator(restingAngle: WristSimulator.hang)
            simulator.wobble = 0.2
            simulator.rest(1)
            simulator.swing(30, degrees: degrees, period: period)
            let analysis = RepCounter().analyze(simulator.samples, evidence: evidence(from: 101, to: 131))
            XCTAssertNotNil(analysis.fixedHand, "it does look like reps")
            XCTAssertGreaterThan(analysis.coherence, 0.98)
            XCTAssertTrue(RepCounter.isSwinging(analysis, activity: 0.99), "\(degrees) degrees every \(period) s")
        }
        let samples = PlantedLift.pullUp.reps(8, tempo: 2.6, degrees: 7)
        let pullUps = RepCounter().analyze(
            samples, evidence: evidence(from: 102, to: samples[samples.count - 1].timestamp - 2)
        )
        XCTAssertLessThan(pullUps.coherence, 0.97, "nobody is a metronome")
        XCTAssertFalse(RepCounter.isSwinging(pullUps, activity: 0.95))
        XCTAssertTrue(RepCounter.isSwinging(pullUps, activity: 0.6), "too small to tell without a sure model")
        let deep = RepCounter().analyze(PlantedLift.pullUp.reps(8, tempo: 2.6, degrees: 20))
        XCTAssertFalse(RepCounter.isSwinging(deep, activity: 0.5), "no body swings that far by itself")
    }

    /// A pull-up leaves the angle at which the arm hung still to one side. A swinging body passes it both ways.
    func testTheStillHangTellsAPullUpFromASwing() throws {
        for lift in [PlantedLift.pullUp, .chinUp] {
            let set = ShortSet("pull-up", lift, reps: 3, pace: .init(name: "normal", seconds: 2.4, last: 1), degrees: 6, still: 1.5)
            let unsure = LiftingEvidence(
                stride(from: 100, to: set.samples[set.samples.count - 1].timestamp, by: 0.5)
                    .map { (time: $0, activity: set.time ~= $0 ? 0.4 : 0.04) }, isNamed: false
            )
            let pulls = RepCounter().analyze(set.samples, evidence: unsure)
            XCTAssertEqual(pulls.fixedHand?.isOneSided, true)
            XCTAssertEqual(pulls.reps.count, 3, accuracy: 1)
            XCTAssertFalse(RepCounter.isSwinging(pulls, activity: 0.4), "at a pace a body could swing at")
        }
        for period in [2.1, 2.5, 2.9] {
            var simulator = WristSimulator(restingAngle: 0.15)
            simulator.wobble = 0.2
            simulator.rest(3)
            simulator.move(to: WristSimulator.hang, forward: 0.2, up: 1.4, seconds: 1)
            simulator.rest(1.2)
            simulator.swing(12, degrees: 7, period: period)
            let swing = RepCounter().analyze(simulator.samples, evidence: evidence(from: 105, to: simulator.now))
            XCTAssertEqual(try XCTUnwrap(swing.fixedHand).isOneSided, false, "every \(period) s")
            XCTAssertTrue(RepCounter.isSwinging(swing, activity: 0.6), "every \(period) s")
        }
    }

    // MARK: Both ends of a set

    private func lifting(from start: Double, to end: Double, elsewhere: Double = 0.05) -> LiftingEvidence {
        let windows = stride(from: 100, to: 200, by: 0.5)
            .map { (time: $0, activity: start ... end ~= $0 ? 0.95 : elsewhere) }
        return LiftingEvidence(windows, isNamed: true)
    }

    /// The model often loses interest in the last reps of a hard set. They still look like the others.
    func testRepsThatWereLeftOutJoinTheSet() {
        for (name, samples, tempo) in [
            ("press", WristSimulator.press(9, tempo: 2.4, lead: 6, tail: 10), 2.4),
            ("curl", WristSimulator.curl(9, tempo: 3, lead: 6, tail: 10), 3.0),
        ] {
            // Only the middle five were counted.
            let middle = 106 + 2 * tempo ... 106 + 7 * tempo
            let part = samples.filter { middle ~= $0.timestamp }
            let counted = RepCounter().analyze(part, evidence: lifting(from: middle.lowerBound, to: middle.upperBound))
            XCTAssertEqual(counted.reps.count, 5, accuracy: 1, name)
            let whole = RepCounter().completed(
                counted, in: samples, evidence: lifting(from: middle.lowerBound, to: middle.upperBound), isOver: true
            )
            XCTAssertEqual(whole.reps.count, 9, name)
            XCTAssertEqual(whole.reps.map(\.peakAt), whole.reps.map(\.peakAt).sorted(), name)
        }
    }

    /// Getting off the bar or the floor, walking away and standing still are nothing like the reps before.
    func testNothingJoinsACompleteSet() {
        for lift in PlantedLift.all {
            for (degrees, tempo, reps) in lift.sessions {
                let samples = lift.session(reps, tempo: tempo, degrees: degrees)
                let start = 100 + 5 + (lift.posture > 2 ? 1.1 : 1.9) + 1.2
                let end = start + WristSimulator.uneven(reps, seconds: tempo).reduce(0) { $0 + $1.down + $1.up }
                let sure = lifting(from: start, to: end)
                let part = samples.filter { start - 1 ... end + 0.5 ~= $0.timestamp }
                let counted = RepCounter().analyze(part, evidence: sure)
                let whole = RepCounter().completed(counted, in: samples, evidence: sure, isOver: true)
                XCTAssertEqual(whole.reps.count, counted.reps.count, "\(lift.exerciseId), \(reps) of \(degrees) degrees")
            }
        }
    }

    /// Pulling the bar down to sit under it was counted as the first pulldown.
    func testTakingTheBarIsNotTheFirstRep() {
        var simulator = WristSimulator(restingAngle: 2.6)
        simulator.wobble = 0.4
        simulator.rest(4)
        let grab = simulator.now + 1
        simulator.haul([.init(down: 1.1, up: 1.2)], up: -0.3, forward: -0.25, turn: 0.05)
        simulator.rest(0.8)
        let start = simulator.now
        simulator.haul(Array(repeating: .tempo(3), count: 8), up: -0.5, forward: 0.1, turn: 0.45)
        let end = simulator.now
        simulator.rest(6)
        func completed(_ evidence: LiftingEvidence, isOver: Bool = true) -> [RepCounter.Rep] {
            let reps = RepCounter().analyze(simulator.samples.filter { $0.timestamp >= start }, evidence: evidence).reps
            XCTAssertEqual(reps.count, 8)
            // What the counter made of it when the model saw lifting from the start.
            let wrong = RepCounter.Analysis(
                reps: [.init(startedAt: grab - 1, peakAt: grab, endedAt: grab + 1.2)] + reps,
                secondsPerRep: 3, periodicity: 0.9, consistency: 0.95
            )
            return RepCounter().completed(wrong, in: simulator.samples, evidence: evidence, isOver: isOver).reps
        }
        let doubtful = lifting(from: start, to: end, elsewhere: 0.6)
        XCTAssertEqual(completed(doubtful).count, 8)
        XCTAssertGreaterThan(completed(doubtful)[0].peakAt, start)
        XCTAssertEqual(completed(doubtful, isOver: false).count, 9, "nothing is taken back while the set goes on")
        // A model that is just as sure of the first movement as of the others knows better.
        XCTAssertEqual(completed(lifting(from: 100, to: end)).count, 9)
    }

    /// What the counter made of a set when it also took the movements at `others` for reps.
    private func completed(
        _ reps: [RepCounter.Rep], and others: [Double], in samples: [IMUSample], seconds: Double, _ evidence: LiftingEvidence,
        fixedHand: RepCounter.FixedHandPosture? = nil
    ) -> [Double] {
        let wrong = others.map { RepCounter.Rep(startedAt: $0 - seconds / 2, peakAt: $0, endedAt: $0 + seconds / 2) }
        let counted = RepCounter.Analysis(
            reps: (reps + wrong).sorted { $0.peakAt < $1.peakAt }, secondsPerRep: seconds, periodicity: 0.9,
            consistency: 0.95, fixedHand: fixedHand
        )
        let left = RepCounter().completed(counted, in: samples, evidence: evidence, isOver: true).reps.map(\.peakAt)
        // A cut recording may be sampled one step earlier or later.
        return left.map { peak in reps.map(\.peakAt).first { abs($0 - peak) < 0.03 } ?? peak }
    }

    /// The model was as sure of the drop from the bar as of the pull-ups. But the hand did not hold still for it.
    func testLettingGoOfTheBarIsNotTheLastPullUp() {
        for (degrees, tempo) in [(9.0, 2.4), (14, 3.2), (20, 4.4)] {
            var simulator = WristSimulator(restingAngle: WristSimulator.hang)
            simulator.wobble = 0.4
            simulator.rest(3)
            simulator.rock(WristSimulator.uneven(8, seconds: tempo), from: WristSimulator.hang, degrees: degrees)
            simulator.rest(0.6)
            let drop = simulator.now + 0.4
            simulator.move(to: 0.3, forward: -0.3, up: -1.4, seconds: 0.8)
            simulator.rest(5)
            let sure = lifting(from: 100, to: drop + 2)
            let pulls = RepCounter().analyze(simulator.samples.filter { $0.timestamp < drop - 0.4 }, evidence: sure)
            XCTAssertEqual(pulls.reps.count, 8)
            XCTAssertEqual(pulls.fixedHand?.isHanging, true)
            let left = completed(
                pulls.reps, and: [drop], in: simulator.samples, seconds: tempo, sure, fixedHand: pulls.fixedHand
            )
            XCTAssertEqual(left, pulls.reps.map(\.peakAt), "\(degrees) degrees every \(tempo) s")
        }
    }

    /// Reaching up and pulling the bar down to the start is a smaller movement than a pulldown, and another one.
    func testASmallPullBeforeTheSetIsNotARepHoweverSureTheModelIs() {
        var simulator = WristSimulator(restingAngle: 2.6)
        simulator.wobble = 0.4
        simulator.rest(4)
        let grab = simulator.now + 1
        simulator.haul([.init(down: 1.1, up: 1.2)], up: -0.12, forward: -0.15, turn: 0.05)
        simulator.rest(0.8)
        let start = simulator.now
        simulator.haul(Array(repeating: .tempo(3), count: 8), up: -0.5, forward: 0.1, turn: 0.45)
        simulator.rest(6)
        let sure = lifting(from: 100, to: simulator.now - 6)
        let reps = RepCounter().analyze(simulator.samples.filter { $0.timestamp >= start }, evidence: sure).reps
        XCTAssertEqual(reps.count, 8)
        XCTAssertEqual(completed(reps, and: [grab], in: simulator.samples, seconds: 3, sure), reps.map(\.peakAt))
    }

    /// The model lost interest in the last push-up because the lifter got up right after it. It is still like the others.
    func testTheLastRepCountsAlthoughTheLifterGetsUpRightAfterIt() {
        var simulator = WristSimulator(restingAngle: WristSimulator.plank)
        simulator.wobble = 0.4
        simulator.rest(3)
        simulator.rock(Array(repeating: .tempo(2), count: 8), from: WristSimulator.plank, degrees: 15)
        let end = simulator.now
        simulator.move(to: 1.2, forward: -0.2, up: 0.4, seconds: 0.9)
        simulator.move(to: 0.15, forward: -0.4, up: 0.4, seconds: 0.9)
        simulator.rest(5)
        let reps = RepCounter().analyze(
            simulator.samples.filter { $0.timestamp < end }, evidence: lifting(from: 103, to: end)
        )
        XCTAssertEqual(reps.reps.count, 8)
        let left = completed(
            reps.reps, and: [], in: simulator.samples, seconds: 2, lifting(from: 103, to: end - 1.6), fixedHand: reps.fixedHand
        )
        XCTAssertEqual(left.count, 8)
    }

    /// Putting the dumbbells down some time after the last rep looks much like one more. Tired lifters rest between reps
    /// too, but then the model still knows the rep when it comes.
    func testAHalfHeartedMovementAfterAPauseIsNotARep() {
        for (pause, activity, count) in [(1.6, 0.6, 8), (1.6, 0.9, 9), (0, 0.6, 9)] {
            var simulator = WristSimulator()
            simulator.wobble = 0.4
            simulator.rest(3)
            simulator.press(Array(repeating: .tempo(3), count: 8))
            simulator.rest(pause)
            let after = simulator.now + 0.82
            simulator.press([.tempo(3)], range: 0.3)
            simulator.rest(6)
            let reps = (0 ..< 8).map { i -> RepCounter.Rep in
                let peak = 103.82 + 3 * Double(i)
                return RepCounter.Rep(startedAt: peak - 0.8, peakAt: peak, endedAt: peak + 2.2)
            }
            let evidence = LiftingEvidence(
                stride(from: 100, to: 200, by: 0.5).map { (time: $0, activity: $0 < after - 1 ? 0.97 : activity) },
                isNamed: true
            )
            let left = completed(reps, and: [after], in: simulator.samples, seconds: 3, evidence)
            XCTAssertEqual(left.count, count, "\(pause) s later, with an activity of \(activity)")
        }
    }

    /// Two push-ups and getting up again looked like three reps. The model saw nobody lift at the end.
    func testGettingUpIsNotTheThirdRep() {
        var simulator = WristSimulator(restingAngle: WristSimulator.plank)
        simulator.wobble = 0.4
        simulator.rest(3)
        let start = simulator.now
        simulator.rock(Array(repeating: .tempo(3.4), count: 2), from: WristSimulator.plank, degrees: 10)
        let end = simulator.now
        simulator.rest(0.6)
        let up = simulator.now + 0.9
        simulator.move(to: 1.2, forward: -0.2, up: 0.4, seconds: 0.9)
        simulator.move(to: 0.15, forward: -0.4, up: 0.4, seconds: 0.9)
        simulator.rest(5)
        let floor = RepCounter.FixedHandPosture(meanGravity: [0.98, 0, -0.14], linearSpeed: 0.1, tiltSpan: 0.17)
        let reps = [start + 1.9, start + 5.3].map { RepCounter.Rep(startedAt: $0 - 1.7, peakAt: $0, endedAt: $0 + 1.7) }
        let left = completed(
            reps, and: [up], in: simulator.samples, seconds: 3.4, lifting(from: start, to: end, elsewhere: 0.03), fixedHand: floor
        )
        XCTAssertEqual(left.count, 2)
        // As long as the model has not made up its mind, three movements are too few to tell which of them is the odd one.
        let doubtful = lifting(from: start, to: end, elsewhere: 0.3)
        XCTAssertEqual(completed(reps, and: [up], in: simulator.samples, seconds: 3.4, doubtful, fixedHand: floor).count, 3)
    }

    /// The lifter turned the wrist to see the time half way through. Neither the model nor the other reps speak for that.
    func testSomethingElseInTheMiddleOfASetIsNotARep() {
        var simulator = WristSimulator()
        simulator.wobble = 0.4
        simulator.rest(3)
        simulator.press(Array(repeating: .tempo(3), count: 5))
        simulator.rest(0.7)
        let glance = simulator.now + 0.8
        simulator.haul([.init(down: 0.8, up: 0.9)], up: 0, forward: -0.25, turn: 0.6)
        simulator.rest(0.7)
        let second = simulator.now
        simulator.press(Array(repeating: .tempo(3), count: 5))
        simulator.rest(6)
        // Fastest on the way down.
        let reps = (0 ..< 10).map { i -> RepCounter.Rep in
            let peak = (i < 5 ? 103 : second) + 0.82 + 3 * Double(i % 5)
            return RepCounter.Rep(startedAt: peak - 0.8, peakAt: peak, endedAt: peak + 2.2)
        }
        func left(_ activity: Double) -> [Double] {
            let evidence = LiftingEvidence(
                stride(from: 100, to: 200, by: 0.5).map { (time: $0, activity: abs($0 - glance) < 1 ? activity : 0.95) },
                isNamed: true
            )
            return completed(reps, and: [glance], in: simulator.samples, seconds: 3, evidence)
        }
        XCTAssertEqual(left(0.05), reps.map(\.peakAt))
        XCTAssertEqual(left(0.9).count, 11, "the model takes it for a rep, and people do careless ones")
    }

    func testTiltPassLeavesOtherLiftsAlone() {
        XCTAssertNil(RepCounter().analyze(WristSimulator.press(8)).fixedHand)
        XCTAssertNil(RepCounter().analyze(WristSimulator.curl(8)).fixedHand)
        for (name, samples) in WristSimulator.hardNegatives {
            XCTAssertNil(RepCounter(minimumReps: 1).analyze(samples).fixedHand, name)
        }
    }

    func testShortOrEmptyInput() {
        XCTAssertEqual(RepCounter().count([]), 0)
        XCTAssertEqual(RepCounter().count(Array(WristSimulator.press(3).prefix(20))), 0)
    }
}

// MARK: - Velocity

final class VelocityEstimatorTests: XCTestCase {
    private func estimate(
        up durations: [Double], down: Double = 1.8, range: Double = 0.45,
        direction: VelocityEstimator.ConcentricDirection = .automatic
    ) -> VelocityEstimator.Estimate? {
        var simulator = WristSimulator()
        simulator.rest(3)
        simulator.press(durations.map { .init(down: down, up: $0) }, range: range)
        simulator.rest(4)
        return VelocityEstimator().estimate(
            simulator.samples, reps: RepCounter().analyze(simulator.samples).reps, direction: direction
        )
    }

    /// Fails if up and down are swapped, because lowering is much slower here.
    func testMeasuresTheLiftingHalf() throws {
        let up = try XCTUnwrap(estimate(up: Array(repeating: 0.8, count: 8)))
        XCTAssertEqual(up.meanConcentricVelocity, 0.45 / 0.8, accuracy: 0.08)
        let down = try XCTUnwrap(estimate(up: Array(repeating: 0.8, count: 8), direction: .down))
        XCTAssertEqual(down.meanConcentricVelocity, 0.45 / 1.8, accuracy: 0.05)
    }

    func testSteadySetHasLittleLoss() throws {
        let steady = try XCTUnwrap(estimate(up: Array(repeating: 0.9, count: 8)))
        XCTAssertLessThan(try XCTUnwrap(steady.velocityLossPercent), 8)
        XCTAssertLessThanOrEqual(try XCTUnwrap(steady.suggestedRPE), 5)
    }

    func testFatigueRaisesLossAndRPE() throws {
        let steady = try XCTUnwrap(estimate(up: Array(repeating: 0.8, count: 8)))
        let tiring = try XCTUnwrap(estimate(up: [0.8, 0.8, 0.85, 0.9, 1.0, 1.1, 1.2, 1.2]))
        let failing = try XCTUnwrap(estimate(up: [0.8, 0.8, 0.9, 1.0, 1.2, 1.4, 1.7, 1.7]))
        XCTAssertEqual(try XCTUnwrap(tiring.velocityLossPercent), 33, accuracy: 8)
        XCTAssertEqual(try XCTUnwrap(failing.velocityLossPercent), 53, accuracy: 8)
        let efforts = try [steady, tiring, failing].map { try XCTUnwrap($0.suggestedRPE) }
        XCTAssertLessThan(efforts[0], efforts[1])
        XCTAssertLessThan(efforts[1], efforts[2])
        XCTAssertGreaterThanOrEqual(efforts[2], 9)
    }

    func testRPECurve() {
        XCTAssertEqual([0, 10, 20, 30, 40, 50, 90].map { VelocityEstimator.suggestedRPE(forVelocityLoss: $0) },
                       [4, 6, 7, 8, 9, 10, 10])
        XCTAssertEqual(VelocityEstimator.suggestedRPE(forVelocityLoss: -5), 4)
        XCTAssertEqual(VelocityEstimator.suggestedRPE(forVelocityLoss: .nan), 4)
    }

    func testTooFewRepsGiveNoEffort() throws {
        let two = try XCTUnwrap(estimate(up: [0.8, 0.8]))
        XCTAssertNil(two.velocityLossPercent)
        XCTAssertNil(two.suggestedRPE)
        XCTAssertNil(VelocityEstimator().estimate(WristSimulator.press(5), reps: []))
    }

    func testDirectionFromExercise() {
        XCTAssertEqual(VelocityEstimator.ConcentricDirection(exerciseId: "close-grip-lat-pulldown"), .down)
        XCTAssertEqual(VelocityEstimator.ConcentricDirection(exerciseId: "cable-rope-tricep-pushdown"), .down)
        XCTAssertEqual(VelocityEstimator.ConcentricDirection(exerciseId: bench), .automatic)
        XCTAssertEqual(VelocityEstimator.ConcentricDirection(exerciseId: nil), .automatic)
    }
}

// MARK: - Prototypes

final class PersonalPrototypeStoreTests: XCTestCase {
    func testOneSetIsEnoughToMatch() throws {
        let store = PersonalPrototypeStore()
        store.teach(exerciseId: bench, embedding: embedding(0), at: now)
        store.teach(exerciseId: curl, embedding: embedding(1), at: now)

        let matches = store.matches(for: embedding(0, mixedWith: 1, similarity: 0.9))
        XCTAssertEqual(matches.map(\.exerciseId), [bench, curl])
        XCTAssertEqual(matches[0].similarity, 0.9, accuracy: 1e-4)
        XCTAssertEqual(store.matches(for: embedding(1), limit: 1).map(\.exerciseId), [curl])
    }

    func testConfirmationsAverageAndStayNormalised() throws {
        let store = PersonalPrototypeStore()
        store.confirm(exerciseId: bench, embedding: embedding(0), at: now)
        let second = try XCTUnwrap(
            store.confirm(exerciseId: bench, embedding: embedding(0, mixedWith: 1, similarity: 0.6), at: now + 60)
        )
        XCTAssertEqual(second.sampleCount, 2)
        XCTAssertEqual(second.updatedAt, now + 60)
        XCTAssertEqual(norm(second.embedding), 1, accuracy: 1e-4)
        // Two sets count equally, so the average is as close to one as to the other.
        XCTAssertEqual(second.embedding[0], (0.8 as Float).squareRoot(), accuracy: 1e-3)
        XCTAssertEqual(store.prototypes, [second])
        XCTAssertEqual(store.sampleCount(for: bench), 2)
    }

    func testRecentSetsOutweighOldOnes() throws {
        let store = PersonalPrototypeStore()
        for _ in 0 ..< 50 { store.confirm(exerciseId: bench, embedding: embedding(0)) }
        let newForm = embedding(0, mixedWith: 1, similarity: 0.5)
        for _ in 0 ..< 10 { store.confirm(exerciseId: bench, embedding: newForm) }
        XCTAssertGreaterThan(store.matches(for: newForm)[0].similarity, 0.98)
    }

    func testCorrectionPullsTheRightExerciseAndPushesTheWrongOne() throws {
        let store = PersonalPrototypeStore()
        for _ in 0 ..< 4 {
            store.confirm(exerciseId: bench, embedding: embedding(0))
            store.confirm(exerciseId: row, embedding: embedding(1))
        }
        let set = embedding(0, mixedWith: 1, similarity: 0.8)
        XCTAssertEqual(store.matches(for: set)[0].exerciseId, bench)

        let changed = store.correct(from: bench, to: row, embedding: set, at: now)
        XCTAssertEqual(changed.map(\.exerciseId), [row, bench])
        let matches = store.matches(for: set)
        XCTAssertEqual(matches[0].exerciseId, row)
        XCTAssertLessThan(matches[1].similarity, 0.8)
        // The wrong exercise keeps recognising its own sets.
        XCTAssertEqual(store.matches(for: embedding(0))[0].exerciseId, bench)
        XCTAssertEqual(store.sampleCount(for: bench), 4)
        XCTAssertEqual(store.sampleCount(for: row), 5)
    }

    func testCorrectionCountsForMoreThanConfirmation() {
        let set = embedding(0, mixedWith: 1, similarity: 0.5)
        func similarity(_ learn: (PersonalPrototypeStore) -> Void) -> Double {
            let store = PersonalPrototypeStore()
            for _ in 0 ..< 10 { store.confirm(exerciseId: bench, embedding: embedding(0)) }
            learn(store)
            return store.matches(for: set)[0].similarity
        }
        XCTAssertGreaterThan(
            similarity { $0.correct(from: curl, to: bench, embedding: set) },
            similarity { $0.confirm(exerciseId: bench, embedding: set) } + 0.05
        )
    }

    /// Embeddings from a retrained model have nothing in common with the old ones.
    func testUnrelatedPrototypeStartsOver() throws {
        let store = PersonalPrototypeStore()
        for _ in 0 ..< 6 { store.confirm(exerciseId: bench, embedding: embedding(0)) }
        let id = store.prototypes[0].id
        let restarted = try XCTUnwrap(store.confirm(exerciseId: bench, embedding: embedding(9)))
        XCTAssertEqual(restarted.id, id)
        XCTAssertEqual(restarted.sampleCount, 1)
        XCTAssertEqual(store.matches(for: embedding(9))[0].similarity, 1, accuracy: 1e-4)
    }

    func testResetCache() {
        let store = PersonalPrototypeStore()
        store.teach(exerciseId: bench, embedding: embedding(0))
        store.resetCache()
        XCTAssertEqual(store.prototypes, [])
        XCTAssertEqual(store.matches(for: embedding(0)), [])
        XCTAssertEqual(store.sampleCount(for: bench), 0)
    }

    func testDamagedEmbeddingsAreRejected() {
        let store = PersonalPrototypeStore(prototypes: [
            MovementPrototypeSnapshot(exerciseId: bench, embedding: [], updatedAt: now),
            MovementPrototypeSnapshot(exerciseId: row, embedding: Array(repeating: .nan, count: 64), updatedAt: now),
            MovementPrototypeSnapshot(exerciseId: curl, embedding: Array(repeating: 2, count: 64), updatedAt: now),
        ])
        XCTAssertEqual(store.prototypes.map(\.exerciseId), [curl])
        XCTAssertEqual(norm(store.prototypes[0].embedding), 1, accuracy: 1e-4)
        XCTAssertNil(store.confirm(exerciseId: bench, embedding: Array(repeating: 0, count: 64)))
        XCTAssertNil(store.confirm(exerciseId: "", embedding: embedding(0)))
        XCTAssertEqual(store.matches(for: [1, 2, 3]), [])
    }

    func testConcurrentUseLosesNothing() {
        let store = PersonalPrototypeStore()
        DispatchQueue.concurrentPerform(iterations: 400) { i in
            store.confirm(exerciseId: i.isMultiple(of: 2) ? bench : curl, embedding: embedding(i % 2))
            _ = store.matches(for: embedding(0))
        }
        XCTAssertEqual(store.sampleCount(for: bench), 200)
        XCTAssertEqual(store.sampleCount(for: curl), 200)
    }
}

// MARK: - Inference

final class InferenceBackendTests: XCTestCase {
    private let backend = SpectralHeuristicBackend()

    private func window(_ samples: [IMUSample], from start: Double) -> [IMUSample] {
        let first = Int(start * IMUSample.sampleRate)
        return Array(samples[first ..< first + InferenceWindow.sampleCount])
    }

    func testEmbeddingIsNormalisedAndRepeatable() throws {
        let samples = WristSimulator.press(6)
        let output = try backend.infer(window(samples, from: 6))
        XCTAssertEqual(output.embedding.count, 64)
        XCTAssertEqual(norm(output.embedding), 1, accuracy: 1e-4)
        XCTAssertEqual(output, try backend.infer(window(samples, from: 6)))
        XCTAssertEqual(output.classProbabilities, [:])
    }

    func testActivitySeparatesLiftingFromRestAndWalking() throws {
        for tempo in [1.5, 2.4, 3.5] {
            XCTAssertGreaterThan(try backend.infer(window(WristSimulator.press(6, tempo: tempo), from: 5)).activeProbability, 0.5)
            XCTAssertGreaterThan(try backend.infer(window(WristSimulator.curl(6, tempo: tempo), from: 5)).activeProbability, 0.5)
        }
        var still = WristSimulator()
        still.rest(5)
        XCTAssertLessThan(try backend.infer(window(still.samples, from: 1)).activeProbability, 0.1)
        var walking = WristSimulator(restingAngle: 0.2)
        walking.walk(10)
        XCTAssertLessThan(try backend.infer(window(walking.samples, from: 3)).activeProbability, 0.5)
    }

    func testRockingOverAPlantedHandIsActive() throws {
        for lift in PlantedLift.all {
            let rocking = window(lift.reps(6, tempo: 2.4, degrees: 14), from: 5)
            XCTAssertGreaterThan(try backend.infer(rocking).activeProbability, 0.5, lift.exerciseId)
        }
        for (name, samples) in WristSimulator.hardNegatives where ["typing", "plank", "hanging", "resting"].contains(name) {
            XCTAssertLessThan(try backend.infer(window(samples, from: 20)).activeProbability, 0.18, name)
        }
    }

    func testSameExerciseIsCloserThanAnother() throws {
        let press = try backend.infer(window(WristSimulator.press(6, tempo: 2.4), from: 5)).embedding
        let otherPress = try backend.infer(window(WristSimulator.press(6, tempo: 2.8), from: 6.3)).embedding
        let curl = try backend.infer(window(WristSimulator.curl(6, tempo: 2.4), from: 5)).embedding
        XCTAssertGreaterThan(Embedding.cosineSimilarity(press, otherPress), 0.85)
        XCTAssertLessThan(Embedding.cosineSimilarity(press, curl), 0.5)
    }

    func testRejectsWrongLengthAndSurvivesBadValues() throws {
        XCTAssertThrowsError(try backend.infer([])) {
            XCTAssertEqual($0 as? InferenceError, .wrongSampleCount(0))
        }
        var samples = window(WristSimulator.press(3), from: 3)
        samples[4] = IMUSample(timestamp: 1, acceleration: [.nan, 0, 0], rotationRate: .zero, gravity: [0, 0, -1])
        XCTAssertEqual(try backend.infer(samples).activeProbability, 0)
    }

    func testFallsBackWhenTheBundleHasNoModel() {
        XCTAssertTrue(ExerciseInference.makeBackend(bundle: Bundle(for: type(of: self))) is SpectralHeuristicBackend)
    }

    #if canImport(CoreML)
    /// The exported MIT-safe Phase E model under `models/`.
    static func shippedModel() throws -> CoreMLInferenceBackend {
        let resources = URL(filePath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appending(path: "models")
        let model = resources.appending(path: "ExerciseEncoder.mlpackage")
        let labels = resources.appending(path: "class_labels.json")
        guard FileManager.default.fileExists(atPath: model.path), FileManager.default.fileExists(atPath: labels.path) else {
            throw XCTSkip("models/ExerciseEncoder.mlpackage not present")
        }
        return try CoreMLInferenceBackend(modelURL: model, labelsURL: labels)
    }

    func testExportedModelMatchesTheContract() throws {
        let backend = try Self.shippedModel()
        XCTAssertEqual(backend.labels.first, "null")
        XCTAssertEqual(backend.labels.count, 32)
        XCTAssertEqual(Set(backend.labels).count, backend.labels.count, "duplicate class labels")

        let output = try backend.infer(window(WristSimulator.press(6), from: 5))
        XCTAssertEqual(norm(output.embedding), 1, accuracy: 1e-3)
        XCTAssertEqual(output.classProbabilities.count, backend.labels.count)
        XCTAssertEqual(output.classProbabilities.values.reduce(0, +), 1, accuracy: 1e-6)
        XCTAssertThrowsError(try backend.infer([]))
    }
    #endif
}

final class ExerciseRankingTests: XCTestCase {
    private func rank(
        _ base: [String: Double] = [:], matches: [PersonalPrototypeStore.Match] = [],
        routine: [String] = [], recent: [String] = [], fixedHand: RepCounter.FixedHandPosture? = nil
    ) -> ExerciseRanking {
        ExerciseRanking(
            classProbabilities: base, matches: matches, priorExerciseIds: routine, recentExerciseIds: recent,
            fixedHand: fixedHand
        )
    }

    private func posture(_ x: Double, _ y: Double, _ z: Double, speed: Double = 0.04) -> RepCounter.FixedHandPosture {
        RepCounter.FixedHandPosture(meanGravity: [x, y, z], linearSpeed: speed, tiltSpan: 0.3)
    }

    private func match(_ id: String, _ similarity: Double) -> PersonalPrototypeStore.Match {
        PersonalPrototypeStore.Match(exerciseId: id, similarity: similarity, sampleCount: 3)
    }

    func testRoutineSettlesACloseCall() {
        let base = [bench: 0.45, row: 0.40, "null": 0.15]
        XCTAssertEqual(rank(base).candidates[0].exerciseId, bench)
        XCTAssertEqual(rank(base, routine: [row, bench]).candidates[0].exerciseId, row)
        XCTAssertFalse(rank(base).candidates.contains { $0.exerciseId == "null" })
    }

    func testRoutineDoesNotOverrideAClearResult() {
        XCTAssertEqual(rank([curl: 0.9, row: 0.02], routine: [row, bench]).candidates[0].exerciseId, curl)
    }

    func testOwnMovementOutweighsTheBaseModel() {
        let base = [bench: 0.5, row: 0.3]
        XCTAssertEqual(rank(base, matches: [match(row, 0.95), match(bench, 0.4)]).candidates[0].exerciseId, row)
        XCTAssertEqual(rank(base, matches: [match(row, 0.5)]).candidates[0].exerciseId, bench, "too different to trust")
    }

    func testSupersetPredictsTheOtherExercise() {
        let base = [bench: 0.45, row: 0.40]
        XCTAssertEqual(rank(base, recent: [bench, row, bench]).candidates[0].exerciseId, row)
        XCTAssertEqual(rank(base, recent: [bench, row, bench, row]).candidates[0].exerciseId, bench)
        XCTAssertEqual(rank(base, recent: [bench, bench]).candidates[0].exerciseId, bench)
    }

    func testPostureSettlesAnUnsureClassifier() {
        let overhead = posture(-0.97, 0, -0.14)
        let floor = posture(0.93, 0.2, -0.27)
        let bars = posture(0.94, -0.25, 0.1)
        let unsure = ["lat-pulldown": 0.32, "pull-up": 0.28, "push-up": 0.2, "tricep-dip": 0.2]
        XCTAssertEqual(rank(unsure).candidates[0].exerciseId, "lat-pulldown")
        XCTAssertEqual(rank(unsure, fixedHand: overhead).candidates[0].exerciseId, "pull-up")

        let either = ["push-up": 0.35, "tricep-dip": 0.35]
        XCTAssertEqual(rank(either, fixedHand: floor).candidates[0].exerciseId, "push-up")
        XCTAssertEqual(rank(either, fixedHand: bars).candidates[0].exerciseId, "tricep-dip")
        // A hand that travels is not holding a bar.
        XCTAssertEqual(rank(unsure, fixedHand: posture(-0.97, 0, 0, speed: 0.2)).candidates[0].exerciseId, "lat-pulldown")
    }

    /// With the hands wide apart gravity hardly leaves the watch face, and in shallow reps it hardly moves at all. Where
    /// it goes still tells a push-up from a dip.
    func testShallowAndWidePushUpsAreNotDips() {
        let either = ["push-up": 0.42, "tricep-dip": 0.54]
        XCTAssertEqual(rank(either).candidates[0].exerciseId, "tricep-dip")
        for size in [0.6, 1, 1.6] {
            let wide = posture(0.97, 0.2 * size, -0.065 * size), shallowDip = posture(0.97, 0.2 * size, 0.05 * size)
            XCTAssertEqual(rank(either, fixedHand: wide).candidates[0].exerciseId, "push-up", "\(size)")
            let turned = ["push-up": 0.54, "tricep-dip": 0.42]
            XCTAssertEqual(rank(turned, fixedHand: shallowDip).candidates[0].exerciseId, "tricep-dip", "\(size)")
        }
        // An arm that is almost vertical points nowhere, so it leaves the choice to the classifier.
        XCTAssertEqual(rank(either, fixedHand: posture(1, 0, -0.005)).candidates[0].exerciseId, "tricep-dip")
    }

    func testPostureSuggestsAnExerciseWithoutAModel() {
        let guess = rank(fixedHand: posture(-0.97, 0, -0.14))
        XCTAssertEqual(guess.candidates.map(\.exerciseId), ["pull-up"])
        XCTAssertLessThanOrEqual(guess.confidence, 0.5)
        // The routine knows which kind of pull-up it is.
        XCTAssertEqual(
            rank(routine: ["chin-up"], fixedHand: posture(-0.97, 0, -0.14)).candidates[0].exerciseId, "chin-up"
        )
    }

    func testPostureNeverOverridesWhatIsKnown() {
        let overhead = posture(-0.97, 0, -0.14)
        let floor = posture(0.93, 0.2, -0.27)
        XCTAssertEqual(
            rank(["tricep-dip": 0.66, "push-up": 0.34], fixedHand: floor).candidates,
            rank(["tricep-dip": 0.66, "push-up": 0.34]).candidates, "the hand stays put in both"
        )
        let learned = [match("my-hang", 0.9), match("pull-up", 0.7)]
        XCTAssertEqual(
            rank(["pull-up": 0.4], matches: learned, fixedHand: overhead).candidates, rank(["pull-up": 0.4], matches: learned).candidates
        )
    }

    /// The model took 19 of 22 real sets of pull-ups for overhead presses. No press leaves the hand where it is.
    func testAHeldBarRulesOutPressesAndPulldowns() {
        let press = ["barbell-overhead-press": 0.8, "pull-up": 0.1, "barbell-bench-press": 0.05, "null": 0.05]
        XCTAssertEqual(rank(press).candidates[0].exerciseId, "barbell-overhead-press")
        let held = rank(press, fixedHand: posture(-0.97, 0.02, -0.12, speed: 0.03))
        XCTAssertEqual(held.candidates[0].exerciseId, "pull-up")
        XCTAssertEqual(held.candidates[1].exerciseId, "barbell-overhead-press", "still there for the user to pick")
        XCTAssertGreaterThan(held.confidence, 0.8, "what speaks against the press speaks for the pull-up")
        // Slow presses with a trembling arm look planted too, but their hand does travel.
        let moving = rank(press, fixedHand: posture(-0.97, 0.02, -0.12, speed: 0.13))
        XCTAssertEqual(moving.candidates[0].exerciseId, "barbell-overhead-press")
        // The model knows no chin-up. Somebody who taught the app theirs, or whose routine has it, gets it.
        let taught = rank(press, matches: [match("chin-up", 0.93)], fixedHand: posture(-0.97, 0.02, -0.12, speed: 0.03))
        XCTAssertEqual(taught.candidates[0].exerciseId, "chin-up")
        // Without a hand above the elbow nothing changes.
        XCTAssertEqual(rank(press, fixedHand: posture(0.95, 0, -0.1)).candidates[0].exerciseId, "barbell-overhead-press")
    }

    private func window(_ probabilities: [String: Double], activity: Double = 1) -> InferenceOutput {
        InferenceOutput(activeProbability: activity, classProbabilities: probabilities, embedding: [])
    }

    func testSharpWindowsInsideTheSetCountForMost() {
        let clear = window([bench: 0.9, row: 0.05, "null": 0.05])
        let torn = window([bench: 0.4, row: 0.4, curl: 0.2])
        XCTAssertGreaterThan(ExerciseRanking.weight(of: clear), 3 * ExerciseRanking.weight(of: torn))
        XCTAssertEqual(ExerciseRanking.weight(of: clear, core: 0.2), 0.2 * ExerciseRanking.weight(of: clear), accuracy: 1e-9)
        XCTAssertGreaterThan(
            ExerciseRanking.weight(of: clear), 4 * ExerciseRanking.weight(of: window([bench: 0.1, "null": 0.9]))
        )
        // Without a classifier only the activity counts.
        XCTAssertEqual(ExerciseRanking.weight(of: window([:], activity: 0.7)), 0.7)
    }

    /// Unracking and racking last for as many windows as the reps here, and look like another lift to the model.
    func testNoisyWindowsDoNotOutvoteTheReps() {
        var pool = ExerciseRanking.Pool()
        for _ in 0 ..< 6 { pool.add(window([row: 0.45, bench: 0.3, curl: 0.25], activity: 0.8), core: 0.2) }
        for _ in 0 ..< 4 { pool.add(window([bench: 0.75, row: 0.15, "null": 0.1])) }
        let ranking = rank(pool.classProbabilities)
        XCTAssertEqual(ranking.candidates[0].exerciseId, bench)
        XCTAssertGreaterThan(ranking.candidates[0].share, 0.65)
        XCTAssertEqual(pool.classProbabilities.values.reduce(0, +), 1, accuracy: 1e-6)
    }

    func testPoolWithoutEvidence() {
        var pool = ExerciseRanking.Pool()
        XCTAssertEqual(pool.classProbabilities, [:])
        XCTAssertNil(pool.embedding)
        pool.add(window([bench: 1], activity: 0))
        XCTAssertEqual(pool.classProbabilities, [:])
        pool.add(InferenceOutput(activeProbability: 1, classProbabilities: [:], embedding: embedding(3)))
        XCTAssertEqual(try XCTUnwrap(pool.embedding)[3], 1, accuracy: 1e-6)
    }

    func testConfidenceNeedsEvidence() {
        let routineOnly = rank(routine: [bench])
        XCTAssertEqual(routineOnly.candidates.map(\.exerciseId), [bench])
        XCTAssertLessThanOrEqual(routineOnly.confidence, 0.5)
        XCTAssertGreaterThan(rank([bench: 0.95], routine: [bench]).confidence, 0.9)
        XCTAssertEqual(rank().confidence, 0)
        XCTAssertTrue(rank().candidates.isEmpty)
    }
}

// MARK: - Pipeline

final class MotionDetectionPipelineTests: XCTestCase {
    /// Names every moving window with fixed probabilities.
    private struct FixedBackend: ExerciseInferenceBackend {
        let probabilities: [String: Double]
        var fails = false
        /// Replaces the activity of windows that hold motion.
        var activity: Double?

        func infer(_ window: [IMUSample]) throws -> InferenceOutput {
            if fails { throw InferenceError.missingResource("model") }
            let base = try SpectralHeuristicBackend().infer(window)
            let isLifting = base.activeProbability >= 0.5
            // Certain at first, so that the set opens.
            let start = 100.0 + 6
            let isOpening = (window.last?.timestamp ?? 0) < start
            return InferenceOutput(
                activeProbability: isLifting && !isOpening ? activity ?? base.activeProbability : base.activeProbability,
                classProbabilities: probabilities, embedding: base.embedding
            )
        }
    }

    private func pipeline(
        backend: any ExerciseInferenceBackend = SpectralHeuristicBackend(),
        store: PersonalPrototypeStore = PersonalPrototypeStore(),
        minimumReps: Int = 3, aiLearning: Bool = true, isWheelchairMode: Bool = false
    ) -> MotionDetectionPipeline {
        MotionDetectionPipeline(
            backend: backend, prototypes: store,
            config: AutoDetectionConfig(aiLearningEnabled: aiLearning, minimumRepThreshold: minimumReps),
            isWheelchairMode: isWheelchairMode, date: { now + $0 }
        )
    }

    /// Feeds one-second batches, as the sensors do.
    private func run(_ samples: [IMUSample], on pipeline: MotionDetectionPipeline) async -> [MotionDetectorState] {
        var states: [MotionDetectorState] = []
        for start in stride(from: 0, to: samples.count, by: 50) {
            states += await pipeline.process(Array(samples[start ..< min(start + 50, samples.count)]))
        }
        return states
    }

    private func events(_ states: [MotionDetectorState]) -> [DetectedSetEvent] {
        states.compactMap { if case .setCompleted(let event) = $0 { event } else { nil } }
    }

    func testBenchPressSetFromStartToFinish() async throws {
        let pipeline = pipeline()
        await pipeline.setPriorExerciseIds([bench, row, curl])
        let samples = WristSimulator.press(8, tempo: 2.4, lead: 4, tail: 8)

        let quiet = await run(Array(samples.prefix(190)), on: pipeline)
        XCTAssertEqual(quiet, [], "stays idle until the set starts")

        let states = await run(Array(samples.dropFirst(190)), on: pipeline)
        let live = states.compactMap { state -> Int? in
            guard case .detecting(let exerciseId, let reps, let confidence) = state else { return nil }
            XCTAssertEqual(exerciseId, bench)
            XCTAssertTrue((0 ... 1).contains(confidence))
            return reps
        }
        XCTAssertEqual(live, live.sorted(), "live reps never count down")
        XCTAssertEqual(try XCTUnwrap(live.last), 8, accuracy: 1)

        let found = events(states)
        XCTAssertEqual(found.count, 1)
        let event = try XCTUnwrap(found.first)
        XCTAssertEqual(event.exerciseId, bench)
        XCTAssertEqual(event.candidateExerciseIds, [bench, row, curl])
        XCTAssertEqual(event.reps, 8, accuracy: 1)
        XCTAssertGreaterThan(event.confidence, 0)
        XCTAssertEqual(norm(event.embedding), 1, accuracy: 1e-3)
        XCTAssertEqual(event.startedAt.timeIntervalSince(now), 104, accuracy: 1.5)
        XCTAssertEqual(event.endedAt.timeIntervalSince(now), 104 + 8 * 2.4, accuracy: 1.5)
        XCTAssertEqual(try XCTUnwrap(event.meanConcentricVelocity), 0.45 / (2.4 * 0.45), accuracy: 0.1)
        XCTAssertLessThan(try XCTUnwrap(event.velocityLossPercent), 12)
        XCTAssertTrue((1 ... 10).contains(try XCTUnwrap(event.suggestedRPE)))
        XCTAssertEqual(states.last, .idle)
    }

    func testSetClosesSoonAfterTheLastRep() async {
        let pipeline = pipeline()
        let end = 3 + 8 * 2.4
        let samples = WristSimulator.press(8, tempo: 2.4, lead: 3, tail: 8)
        let before = await run(Array(samples.prefix(Int((end + 2) * 50))), on: pipeline)
        XCTAssertEqual(events(before), [])
        let after = await run(Array(samples[Int((end + 2) * 50) ..< Int((end + 4) * 50)]), on: pipeline)
        XCTAssertEqual(events(after).count, 1)
    }

    func testTwoSetsAreReportedSeparately() async {
        let pipeline = pipeline()
        var simulator = WristSimulator()
        simulator.rest(3)
        simulator.press(Array(repeating: .tempo(2.2), count: 6))
        simulator.rest(30)
        simulator.press(Array(repeating: .tempo(2.2), count: 10))
        simulator.rest(6)
        let found = events(await run(simulator.samples, on: pipeline))
        XCTAssertEqual(found.count, 2)
        XCTAssertEqual(found.first?.reps ?? 0, 6, accuracy: 1)
        XCTAssertEqual(found.last?.reps ?? 0, 10, accuracy: 1)
    }

    func testMinimumRepThreshold() async {
        let samples = WristSimulator.press(4)
        let strict = await run(samples, on: pipeline(minimumReps: 8))
        XCTAssertEqual(events(strict), [])
        XCTAssertEqual(strict.last, .idle)
        let relaxed = await run(samples, on: pipeline(minimumReps: 2))
        XCTAssertEqual(events(relaxed).count, 1)

        // A new setting applies to the set in progress.
        let changed = pipeline(minimumReps: 8)
        var states = await run(Array(samples.prefix(300)), on: changed)
        await changed.update(config: AutoDetectionConfig(minimumRepThreshold: 2), isWheelchairMode: false)
        states += await run(Array(samples.dropFirst(300)), on: changed)
        XCTAssertEqual(events(states).count, 1)
    }

    func testWalkingAndRestNeverMakeASet() async {
        var simulator = WristSimulator(restingAngle: 0.2)
        simulator.walk(60)
        simulator.rest(20)
        simulator.walk(40, stride: 1.25)
        let states = await run(simulator.samples, on: pipeline(minimumReps: 1))
        XCTAssertEqual(events(states), [])
    }

    func testWheelchairPushingNeverMakesASet() async {
        var simulator = WristSimulator(restingAngle: 0.6)
        simulator.pushWheels(40)
        simulator.rest(5)
        let states = await run(simulator.samples, on: pipeline(isWheelchairMode: true))
        XCTAssertEqual(events(states), [])
    }

    /// Dips and push-ups barely move the wrist, so the model stays unsure while the reps are plain to see.
    func testAClearRhythmMakesUpForAnUnsureModel() async {
        let samples = WristSimulator.press(12)
        let unsure = await run(samples, on: pipeline(backend: FixedBackend(probabilities: [bench: 1], activity: 0.45)))
        XCTAssertEqual(events(unsure).first?.reps ?? 0, 12, accuracy: 1)
        let rejecting = await run(samples, on: pipeline(backend: FixedBackend(probabilities: [bench: 1], activity: 0.36)))
        XCTAssertEqual(events(rejecting), [])
    }

    /// Reports the same activity for everything that moves, as a model does that has never seen anyone train.
    private struct WaveringBackend: ExerciseInferenceBackend {
        let activity: Double

        func infer(_ window: [IMUSample]) throws -> InferenceOutput {
            InferenceOutput(
                activeProbability: activity, classProbabilities: ["null": 0.7, "push-up": 0.15, "pull-up": 0.15],
                embedding: try SpectralHeuristicBackend().infer(window).embedding
            )
        }
    }

    /// Getting down to the floor and up again, or on and off a bar, moves the wrist far more than the reps do. On
    /// real watches that used to hide five push-up sets out of six.
    func testPlantedSetsFromStandingToStanding() async {
        for lift in PlantedLift.all {
            for (degrees, tempo, reps) in lift.sessions {
                let found = events(await run(lift.session(reps, tempo: tempo, degrees: degrees), on: pipeline()))
                let name = "\(lift.exerciseId), \(reps) reps of \(degrees) degrees at \(tempo) s"
                XCTAssertEqual(found.count, 1, name)
                XCTAssertEqual(found.first?.reps ?? 0, reps, accuracy: 1, name)
                XCTAssertEqual(found.first?.exerciseId, lift.exerciseId, name)
            }
        }
    }

    /// The less the model believes, the clearer the rhythm has to be, but a clean set is never lost.
    func testASteadyPlantedSetDoesNotNeedAConfidentModel() async {
        for activity in [0.3, 0.12] {
            for lift in PlantedLift.all {
                let found = events(await run(
                    lift.session(8, tempo: 2.6, degrees: 16), on: pipeline(backend: WaveringBackend(activity: activity))
                ))
                XCTAssertEqual(found.count, 1, "\(lift.exerciseId) at \(activity)")
                XCTAssertEqual(found.first?.reps ?? 0, 8, accuracy: 1, "\(lift.exerciseId) at \(activity)")
            }
        }
        let rejected = await run(
            PlantedLift.pushUp.session(8, tempo: 2.6, degrees: 16), on: pipeline(backend: WaveringBackend(activity: 0.02))
        )
        XCTAssertEqual(events(rejected), [], "the model is sure that nobody is training")
    }

    func testEverydayMotionNeverMakesASet() async {
        for (name, samples) in WristSimulator.hardNegatives {
            let plain = await run(samples, on: pipeline())
            XCTAssertEqual(events(plain), [], name)
            let wavering = await run(samples, on: pipeline(backend: WaveringBackend(activity: 0.3)))
            XCTAssertEqual(events(wavering), [], "\(name), with an unsure model")
        }
    }

    func testShowsTheActivityOfTheNewestWindow() async {
        let pipeline = pipeline(backend: WaveringBackend(activity: 0.3))
        let samples = WristSimulator.press(8, lead: 4)
        _ = await run(Array(samples.prefix(3 * 50)), on: pipeline)
        let resting = await pipeline.lastActiveProbability
        XCTAssertEqual(resting, 0, "the model does not run while the wrist is still")
        _ = await run(Array(samples[(3 * 50) ..< (10 * 50)]), on: pipeline)
        let lifting = await pipeline.lastActiveProbability
        XCTAssertEqual(lifting, 0.3, accuracy: 1e-9)
        await pipeline.reset()
        let afterReset = await pipeline.lastActiveProbability
        XCTAssertEqual(afterReset, 0)
    }

    /// Knows when the lifting happens, give or take what a window can tell.
    private struct TimedBackend: ExerciseInferenceBackend {
        let lifting: [ClosedRange<Double>]

        func infer(_ window: [IMUSample]) throws -> InferenceOutput {
            let isLifting = lifting.contains { $0.contains(window[window.count / 2].timestamp) }
            return InferenceOutput(
                activeProbability: isLifting ? 0.95 : 0.05,
                classProbabilities: isLifting ? [bench: 0.9, "null": 0.1] : ["null": 1],
                embedding: try SpectralHeuristicBackend().infer(window).embedding
            )
        }
    }

    /// Unracking, loading weight or standing up can look like lifting to the model for a moment.
    func testMovementAroundASetDoesNotAddReps() async {
        var simulator = WristSimulator(restingAngle: 0.15)
        simulator.rest(3)
        simulator.move(to: 1.4, forward: 0.4, up: 0.5, seconds: 0.8)
        simulator.move(to: .pi, forward: -0.2, up: 0.6, seconds: 0.9)
        simulator.rest(3)
        let start = 100 + Double(simulator.samples.count) / 50
        simulator.press(Array(repeating: .tempo(2.4), count: 8))
        let end = 100 + Double(simulator.samples.count) / 50
        simulator.rest(1)
        simulator.move(to: 1.2, forward: 0.3, up: -0.7, seconds: 0.7)
        simulator.move(to: 0.15, forward: -0.3, up: -0.4, seconds: 0.7)
        simulator.rest(6)
        let backend = TimedBackend(lifting: [103.4 ... 104.6, start ... end, end + 2 ... end + 3.1])
        let found = events(await run(simulator.samples, on: pipeline(backend: backend)))
        XCTAssertEqual(found.map(\.reps), [8])
        XCTAssertEqual(found.first?.startedAt.timeIntervalSince(now) ?? 0, start, accuracy: 1)
        XCTAssertEqual(found.first?.endedAt.timeIntervalSince(now) ?? 0, end, accuracy: 1)
    }

    /// Says how active each moment is, and names one exercise with the rest of its attention on "no exercise".
    private struct ScriptedBackend: ExerciseInferenceBackend {
        let exerciseId: String
        let activity: @Sendable (Double) -> Double

        func infer(_ window: [IMUSample]) throws -> InferenceOutput {
            let activity = activity(window[window.count / 2].timestamp)
            return InferenceOutput(
                activeProbability: activity, classProbabilities: [exerciseId: activity, "null": 1 - activity],
                embedding: try SpectralHeuristicBackend().infer(window).embedding
            )
        }
    }

    /// Strict pull-ups, chin-ups and push-ups that tilt the forearm by 6 or 7 degrees, from standing to standing.
    func testFindsTinyStrictRepsThatTheModelIsSureOf() async {
        for lift in [PlantedLift.pullUp, .chinUp, .pushUp] {
            for (degrees, tempo) in [(6.0, 3.4), (7, 5)] {
                let samples = lift.session(6, tempo: tempo, degrees: degrees)
                let start = 100 + 5 + (lift.posture > 2 ? 1.1 : 1.9) + 1.2
                let end = start + WristSimulator.uneven(6, seconds: tempo).reduce(0) { $0 + $1.down + $1.up }
                let backend = ScriptedBackend(exerciseId: lift.exerciseId) { start ... end ~= $0 ? 0.95 : 0.03 }
                let found = events(await run(samples, on: pipeline(backend: backend)))
                let name = "\(lift.posture), \(degrees) degrees at \(tempo) s"
                XCTAssertEqual(found.count, 1, name)
                XCTAssertEqual(found.first?.reps ?? 0, 6, accuracy: 1, name)
                XCTAssertEqual(found.first?.exerciseId, lift.exerciseId, name)
            }
        }
    }

    /// The model takes a body that swings from a bar for pull-ups. Its period gives it away.
    func testHangingIsNeverASet() async {
        func hang(_ body: (inout WristSimulator) -> Void) -> [IMUSample] {
            var simulator = WristSimulator(restingAngle: 0.15)
            // A body that just hangs there is steadier than one that works.
            simulator.wobble = 0.1
            simulator.rest(4)
            simulator.move(to: WristSimulator.hang, forward: 0.2, up: 1.4, seconds: 1)
            body(&simulator)
            simulator.move(to: 0.3, forward: -0.2, up: -1.4, seconds: 0.8)
            simulator.rest(8)
            return simulator.samples
        }
        let cases = [
            ("still", hang { $0.hold(30, posture: WristSimulator.hang) }),
            ("swinging by 5 degrees", hang { $0.swing(30, degrees: 5, period: 2.4) }),
            ("swinging by 7 degrees", hang { $0.swing(30, degrees: 7, period: 2.7) }),
            ("swinging out", hang { $0.swing(30, degrees: 7, period: 2.5, fading: 15) }),
            ("drifting by 2 degrees", hang { $0.drift(30, posture: WristSimulator.hang, degrees: 2) }),
            ("drifting by 3.5 degrees", hang { $0.drift(30, posture: WristSimulator.hang, degrees: 3.5) }),
        ]
        for (name, samples) in cases {
            let backend = ScriptedBackend(exerciseId: "pull-up") { 105 ... 135 ~= $0 ? 0.9 : 0.05 }
            let fooled = events(await run(samples, on: pipeline(backend: backend)))
            XCTAssertEqual(fooled, [], name)
            let plain = events(await run(samples, on: pipeline()))
            XCTAssertEqual(plain, [], "\(name), without a model")
        }
    }

    /// A model that has never seen this lifter: it leans towards the right exercise, but wavers from window to window.
    private func hesitant(about set: ShortSet, activity: Double) -> ScriptedBackend {
        ScriptedBackend(exerciseId: set.exerciseId) { [time = set.time] in
            time ~= $0 ? activity + 0.08 * sin(5 * $0) : 0.04
        }
    }

    /// Three pull-ups are over in five seconds. That is less than it used to take a hesitant model to open a set.
    func testShortSetsAreFoundCountedAndNamed() async {
        for activity in [0.62, 0.8] {
            var exact = 0
            let sets = ShortSet.planted(reps: [3, 5]) + ShortSet.heavy(reps: 3)
            for set in sets {
                let found = events(await run(set.samples, on: pipeline(backend: hesitant(about: set, activity: activity))))
                XCTAssertEqual(found.map(\.exerciseId), [set.exerciseId], "\(set.name) at \(activity)")
                XCTAssertEqual(found.first?.reps ?? 0, set.reps, accuracy: 1, "\(set.name) at \(activity)")
                exact += found.first?.reps == set.reps ? 1 : 0
            }
            XCTAssertGreaterThanOrEqual(Double(exact) / Double(sets.count), 0.9, "counted exactly at \(activity)")
        }
    }

    /// One or two reps are a test of the bar and not a set, however sure the model is.
    func testOneOrTwoRepsAreNotASet() async {
        for set in ShortSet.planted(reps: [1, 2]) + ShortSet.heavy(reps: 2) {
            let found = events(await run(set.samples, on: pipeline(backend: hesitant(about: set, activity: 0.9))))
            XCTAssertEqual(found, [], set.name)
        }
        let pair = ShortSet.planted(reps: [2])[5]
        let wanted = events(await run(pair.samples, on: pipeline(backend: hesitant(about: pair, activity: 0.9), minimumReps: 2)))
        XCTAssertEqual(wanted.map(\.reps), [2], "unless the user asked for it")
    }

    /// A swinging body does not even show up as a set in progress, although the model takes it for pull-ups.
    func testASwingingBodyDoesNotOpenASet() async {
        for (degrees, period, activity) in [(5.0, 2.1, 0.6), (6, 2.5, 0.65), (7, 2.9, 0.6)] {
            var simulator = WristSimulator(restingAngle: 0.15)
            simulator.wobble = 0.2
            simulator.rest(4)
            simulator.move(to: WristSimulator.hang, forward: 0.2, up: 1.4, seconds: 1)
            simulator.rest(1)
            let start = simulator.now
            simulator.swing(25, degrees: degrees, period: period)
            let end = simulator.now
            simulator.move(to: 0.3, forward: -0.2, up: -1.4, seconds: 0.8)
            simulator.rest(8)
            // Sure of itself in every third window only.
            let backend = ScriptedBackend(exerciseId: "pull-up") {
                start ... end ~= $0 ? (Int($0 * 2) % 3 == 0 ? activity : 0.25) : 0.04
            }
            let states = await run(simulator.samples, on: pipeline(backend: backend))
            XCTAssertEqual(states, [], "\(degrees) degrees every \(period) s")
        }
    }

    /// The watch may sit on either wrist with the crown on either side. The same three pull-ups have to come out.
    func testShortSetsInEveryPlacement() async {
        let set = ShortSet("overhand", .pullUp, reps: 3, pace: .all[1], degrees: 14, roll: 25)
        let expected = events(await run(set.samples, on: pipeline(backend: hesitant(about: set, activity: 0.75))))
        XCTAssertEqual(expected.map(\.reps), [3])
        for placement in WristPlacement.allCases {
            // What the sensors report there. Turning the watch over and mirroring the arm both undo themselves.
            let normalizer = WristOrientationNormalizer(placement: placement)
            let worn = set.samples.map(normalizer.normalize)
            if placement != .canonical { XCTAssertNotEqual(worn, set.samples) }
            let hand = worn[300].gravX * (placement.wrist == .left ? 1 : -1) * (placement.crown == .right ? 1 : -1)
            XCTAssertLessThan(hand, -0.9, "the hand is above the elbow")
            let found = events(await run(
                worn.map(normalizer.normalize), on: pipeline(backend: hesitant(about: set, activity: 0.75))
            ))
            XCTAssertEqual(found.map(\.reps), [3], "\(placement)")
            XCTAssertEqual(found.map(\.exerciseId), ["pull-up"], "\(placement)")
        }
    }

    /// While the other arm works, this one waits, and the model sees nothing.
    func testAlternatingArmsMakeOneSet() async {
        var simulator = WristSimulator(restingAngle: 0.1)
        simulator.rest(5)
        var reps: [ClosedRange<Double>] = []
        for _ in 0 ..< 5 {
            let start = 100 + Double(simulator.samples.count) / 50
            simulator.curl([.tempo(2.4)])
            reps.append(start ... start + 2.4)
            simulator.rest(2.2)
        }
        simulator.rest(8)
        let backend = ScriptedBackend(exerciseId: curl) { [reps] time in
            reps.contains { $0.contains(time) } ? 0.98 : 0.04
        }
        let found = events(await run(simulator.samples, on: pipeline(backend: backend)))
        XCTAssertEqual(found.map(\.reps), [5])
        XCTAssertEqual(found.first?.exerciseId, curl)
    }

    /// Warm-up circles and skipping win the model over for some of the movements, never for all of them.
    func testAModelThatIsSureOnlyNowAndThenDoesNotMakeASet() async {
        let samples = WristSimulator.curl(9, tempo: 2.2, lead: 5, tail: 8)
        let wavering = ScriptedBackend(exerciseId: curl) { time in
            time < 108 ? 0.95 : time < 125 ? (Int(time / 2.2) % 3 == 0 ? 0.8 : 0.35) : 0.05
        }
        let doubted = await run(samples, on: pipeline(backend: wavering))
        XCTAssertEqual(events(doubted), [])
        let sure = await run(samples, on: pipeline(backend: ScriptedBackend(exerciseId: curl) { _ in 0.95 }))
        XCTAssertEqual(events(sure).first?.reps ?? 0, 9, accuracy: 1)
    }

    /// Grabbing a bar or getting into a plank looks like lifting for a second or two. The display should not jump.
    func testABriefBurstDoesNotOpenASet() async {
        let samples = WristSimulator.press(8, tempo: 2.4, lead: 6, tail: 8)
        let burst = ScriptedBackend(exerciseId: bench) { 108 ... 109 ~= $0 ? 1 : 0.1 }
        let states = await run(samples, on: pipeline(backend: burst))
        XCTAssertEqual(states, [])
        // A set that opens late still has its first reps.
        let late = ScriptedBackend(exerciseId: bench) { $0 < 106 ? 0.05 : $0 < 126 ? 0.92 : 0.05 }
        let found = events(await run(samples, on: pipeline(backend: late)))
        XCTAssertEqual(found.first?.reps ?? 0, 8, accuracy: 1)
        XCTAssertEqual(found.first?.startedAt.timeIntervalSince(now) ?? 0, 106, accuracy: 1.5)
    }

    /// The windows that hold a part of unracking and racking name another lift, but not clearly.
    func testTheRepsDecideWhichExerciseItWas() async {
        struct EdgeBackend: ExerciseInferenceBackend {
            func infer(_ window: [IMUSample]) throws -> InferenceOutput {
                let time = window[window.count / 2].timestamp
                let isEdge = !(109 ... 118).contains(time)
                return InferenceOutput(
                    activeProbability: 104 ... 123.2 ~= time ? 0.95 : 0.05,
                    classProbabilities: isEdge ? [row: 0.5, bench: 0.3, "null": 0.2] : [bench: 0.85, row: 0.1, "null": 0.05],
                    embedding: embedding(isEdge ? 5 : 2)
                )
            }
        }
        let samples = WristSimulator.press(8, tempo: 2.4, lead: 4, tail: 8)
        let found = events(await run(samples, on: pipeline(backend: EdgeBackend())))
        XCTAssertEqual(found.map(\.exerciseId), [bench])
        XCTAssertGreaterThan(found.first?.embedding[2] ?? 0, 0.95, "what is learned comes from the reps")
        XCTAssertGreaterThan(found.first?.confidence ?? 0, 0.6)
    }

    /// The model can lose track for a moment in the middle of a long set.
    func testADoubtfulMomentDoesNotSplitOrShortenASet() async {
        let samples = WristSimulator.press(14, tempo: 2.4, lead: 3)
        let end = 103 + 14 * 2.4
        for doubt in [115.0, end - 7] {
            let backend = TimedBackend(lifting: [103 ... doubt, doubt + 2 ... end])
            let found = events(await run(samples, on: pipeline(backend: backend)))
            XCTAssertEqual(found.count, 1, "at \(doubt) s")
            XCTAssertEqual(found.first?.reps ?? 0, 14, accuracy: 1, "at \(doubt) s")
        }
    }

    /// Three alike movements in a few seconds are chance, unless the model can name the exercise.
    func testAFewQuickMovementsAreNotASet() async {
        var simulator = WristSimulator(restingAngle: 0.15)
        simulator.rest(4)
        for seconds in [0.9, 1.25, 1] {
            simulator.raise(to: 1.3, holding: [0.1], breaks: [seconds - 0.7])
        }
        simulator.rest(8)
        let found = events(await run(simulator.samples, on: pipeline()))
        XCTAssertEqual(found, [])
    }

    /// Recognises only the pull of every rep, for `awake` seconds, and names what `exercise` says for that rep.
    private struct MomentaryBackend: ExerciseInferenceBackend {
        let reps: [ClosedRange<Double>]
        let awake: Double
        var activity = 0.6
        let exercise: @Sendable (Int) -> String

        func infer(_ window: [IMUSample]) throws -> InferenceOutput {
            let time = window[window.count / 2].timestamp
            let rep = reps.firstIndex { $0.lowerBound ... $0.lowerBound + awake ~= time }
            let activity = rep == nil ? 0.05 : activity
            return InferenceOutput(
                activeProbability: activity,
                classProbabilities: [exercise(rep ?? 0): activity * 1.4, "null": 1 - activity * 1.4],
                embedding: try SpectralHeuristicBackend().infer(window).embedding
            )
        }
    }

    /// The model recognised 1.2 s of each rep of a cable row and took the rest for nothing. That lost 14 of 17 real
    /// sets.
    func testALiftThatTheModelKnowsByOneMomentOfTheRep() async {
        var simulator = WristSimulator(restingAngle: 1.45)
        simulator.wobble = 0.3
        simulator.rest(6)
        var reps: [ClosedRange<Double>] = []
        for rep in WristSimulator.uneven(10, seconds: 3.3) {
            let start = simulator.now
            simulator.haul([rep], up: 0.05, forward: -0.45, turn: -0.35)
            reps.append(start ... simulator.now)
        }
        simulator.rest(10)
        func found(activity: Double = 0.6, _ exercise: @escaping @Sendable (Int) -> String) async -> [DetectedSetEvent] {
            events(await run(simulator.samples, on: pipeline(
                backend: MomentaryBackend(reps: reps, awake: 1.2, activity: activity, exercise: exercise)
            )))
        }
        let rows = await found { _ in "seated-cable-row" }
        XCTAssertEqual(rows.count, 1)
        XCTAssertEqual(rows.first?.reps ?? 0, 10, accuracy: 1)
        XCTAssertEqual(rows.first?.exerciseId, "seated-cable-row")
        let stretch = await found { ["dumbbell-bicep-curl", "dumbbell-fly", "kettlebell-swing"][$0 % 3] }
        XCTAssertEqual(stretch, [], "every rep reminds the model of something else")
        let rower = await found(activity: 0.3) { _ in "dumbbell-bicep-curl" }
        XCTAssertEqual(rower, [], "a rowing machine is as regular, but never convinces the model")
    }

    /// The arm goes on as before while the model has lost interest. That used to cut the set short.
    func testTheSetGoesOnAsLongAsTheArmDoes() async {
        let samples = WristSimulator.curl(12, tempo: 3, lead: 5, tail: 10)
        let backend = ScriptedBackend(exerciseId: curl) { 105 ... 122 ~= $0 ? 0.95 : 0.04 }
        let states = await run(samples, on: pipeline(backend: backend))
        let found = events(states)
        XCTAssertEqual(found.count, 1)
        XCTAssertEqual(found.first?.reps ?? 0, 12, accuracy: 1)
        let live = states.compactMap { if case .detecting(_, let reps, _) = $0 { reps } else { nil } }
        XCTAssertEqual(live, live.sorted(), "live reps never count down")
        XCTAssertEqual(live.last ?? 0, 12, accuracy: 1)
    }

    /// Towards the end of a hard set the lifter hangs longer between two pull-ups, and the model starts to doubt. The
    /// watch had counted twelve and then logged six.
    func testPullUpsWithLongerAndLongerBreaksAllCount() async {
        var simulator = WristSimulator(restingAngle: 0.15)
        simulator.wobble = 0.5
        simulator.rest(5)
        simulator.move(to: WristSimulator.hang, forward: 0.3, up: 1.4, seconds: 1.1)
        simulator.rest(1.2)
        var pulls: [ClosedRange<Double>] = []
        for i in 0 ..< 11 {
            let start = simulator.now
            simulator.rock([.tempo(3.4)], from: WristSimulator.hang, degrees: 20)
            pulls.append(start ... simulator.now)
            simulator.rest(i < 6 ? 0.9 : [2.9, 1.6, 3.3, 2.2, 0.5][i - 6])
        }
        simulator.move(to: 0.3, forward: -0.3, up: -1.4, seconds: 0.7)
        simulator.rest(12)
        let backend = ScriptedBackend(exerciseId: "pull-up") { [pulls] time in
            if pulls[0].lowerBound ... pulls[5].upperBound ~= time { return 0.9 }
            return pulls.contains { $0.contains(time) } ? 0.75 : 0.12
        }
        let found = events(await run(simulator.samples, on: pipeline(backend: backend)))
        XCTAssertEqual(found.count, 1)
        XCTAssertEqual(found.first?.reps ?? 0, 11, accuracy: 1)
    }

    /// The watch showed three reps, the bar went back on the rack, and the last count came out as something else. The
    /// set was dropped without a word.
    func testRackingDoesNotEraseAShortSet() async {
        for tail in [1.6, 2.6] {
            var simulator = WristSimulator()
            simulator.wobble = 0.6
            simulator.rest(5)
            let start = simulator.now
            simulator.press(Array(repeating: .tempo(2.2), count: 3))
            let end = simulator.now
            simulator.rest(0.1)
            simulator.move(to: 1.6, forward: 0.3, up: 0.35, seconds: 0.8)
            simulator.move(to: 0.15, forward: -0.3, up: -0.3, seconds: 0.8)
            simulator.rest(1)
            simulator.walk(5)
            simulator.rest(6)
            // The model takes the racking for lifting, too.
            let backend = ScriptedBackend(exerciseId: bench) { start ... end + tail ~= $0 ? 0.88 : 0.05 }
            let found = events(await run(simulator.samples, on: pipeline(backend: backend)))
            XCTAssertEqual(found.map(\.exerciseId), [bench], "\(tail) s")
            XCTAssertEqual(found.first?.reps ?? 0, 3, accuracy: 1, "\(tail) s")
        }
    }

    /// Slow, regular movement that reminds the model of three exercises and convinces it of none is a stretch.
    func testAVagueRhythmIsNotASet() async {
        struct VagueBackend: ExerciseInferenceBackend {
            let names: [String]

            func infer(_ window: [IMUSample]) throws -> InferenceOutput {
                let isMoving = 105 ... 125 ~= window[window.count / 2].timestamp
                let share = 0.6 / Double(names.count)
                return InferenceOutput(
                    activeProbability: isMoving ? 0.58 : 0.04,
                    classProbabilities: isMoving
                        ? Dictionary(uniqueKeysWithValues: names.map { ($0, share) } + [("null", 0.4)]) : ["null": 1],
                    embedding: embedding(3)
                )
            }
        }
        let samples = WristSimulator.curl(5, tempo: 4, lead: 5, tail: 10)
        let vague = await run(samples, on: pipeline(backend: VagueBackend(names: [curl, row, bench])))
        XCTAssertEqual(events(vague), [])
        let hesitant = events(await run(samples, on: pipeline(backend: VagueBackend(names: [curl]))))
        XCTAssertEqual(hesitant.first?.reps ?? 0, 5, accuracy: 1, "doubtful, but always about the same exercise")
    }

    #if canImport(CoreML)
    /// The whole chain as it runs on the watch.
    func testShippedModelFindsPlantedSets() async throws {
        let backend = try InferenceBackendTests.shippedModel()
        for lift in PlantedLift.all {
            let (degrees, tempo) = (lift.degrees[1], lift.tempos[1])
            let found = events(await run(
                lift.session(8, tempo: tempo, degrees: degrees), on: pipeline(backend: backend)
            ))
            XCTAssertEqual(found.count, 1, lift.exerciseId)
            XCTAssertEqual(found.first?.reps ?? 0, 8, accuracy: 1, lift.exerciseId)
        }
        for (name, samples) in WristSimulator.hardNegatives {
            let states = await run(samples, on: pipeline(backend: backend))
            XCTAssertEqual(events(states), [], name)
        }
    }

    /// Three reps from standing to standing, through the model that ships.
    func testShippedModelFindsShortSets() async throws {
        let backend = try InferenceBackendTests.shippedModel()
        for set in ShortSet.planted(reps: [3]) {
            let found = events(await run(set.samples, on: pipeline(backend: backend)))
            XCTAssertEqual(found.count, 1, set.name)
            XCTAssertEqual(found.first?.reps ?? 0, 3, accuracy: 1, set.name)
            if set.exerciseId == "pull-up" { XCTAssertEqual(found.first?.exerciseId, "pull-up", set.name) }
        }
    }
    #endif

    /// Picking the weight up is much faster than the reps, and flows straight into them.
    func testAHardPickupDoesNotCostReps() async {
        var simulator = WristSimulator()
        simulator.rest(3)
        simulator.press([.init(down: 0.45, up: 0.45)], range: 0.7)
        simulator.press(Array(repeating: .tempo(3), count: 12), range: 0.4)
        simulator.rest(8)
        let found = events(await run(simulator.samples, on: pipeline()))
        XCTAssertEqual(found.count, 1)
        XCTAssertEqual(found.first?.reps ?? 0, 12, accuracy: 1)
    }

    func testRoutineBoostChangesTheResult() async {
        let backend = FixedBackend(probabilities: [bench: 0.42, "dumbbell-bench-press": 0.40, "null": 0.18])
        let plain = events(await run(WristSimulator.press(6), on: pipeline(backend: backend)))
        XCTAssertEqual(plain.first?.exerciseId, bench)

        let guided = pipeline(backend: backend)
        await guided.setPriorExerciseIds(["dumbbell-bench-press"])
        let boosted = events(await run(WristSimulator.press(6), on: guided))
        XCTAssertEqual(boosted.first?.exerciseId, "dumbbell-bench-press")
        XCTAssertEqual(boosted.first?.candidateExerciseIds, ["dumbbell-bench-press", bench])
    }

    func testAlternatingSetsAreRecognisedAsASuperset() async {
        let pipeline = pipeline(backend: FixedBackend(probabilities: [bench: 0.42, row: 0.40]))
        for id in [bench, row, bench] { await pipeline.recordManualSet(exerciseId: id) }
        let found = events(await run(WristSimulator.press(6), on: pipeline))
        XCTAssertEqual(found.first?.exerciseId, row)
    }

    func testUnknownExerciseLearnsFromOneCorrection() async throws {
        let store = PersonalPrototypeStore()
        let first = pipeline(store: store)
        let unknownStates = await run(WristSimulator.press(8), on: first)
        let unknown = try XCTUnwrap(events(unknownStates).first)
        XCTAssertFalse(unknown.isIdentified)
        XCTAssertEqual(unknown.candidateExerciseIds, [])
        XCTAssertEqual(unknown.confidence, 0)

        let saved = await first.recordUserCorrection(event: unknown, confirmedExerciseId: "my-press")
        XCTAssertEqual(saved.map(\.exerciseId), ["my-press"])

        // A new pipeline has no recent sets, so only the prototype can explain the match.
        let secondStates = await run(WristSimulator.press(8, tempo: 2.7), on: pipeline(store: store))
        let second = try XCTUnwrap(events(secondStates).first)
        XCTAssertEqual(second.exerciseId, "my-press")
        XCTAssertGreaterThan(second.confidence, 0.6)
        let otherStates = await run(WristSimulator.curl(8), on: pipeline(store: store))
        let other = try XCTUnwrap(events(otherStates).first)
        XCTAssertLessThan(other.confidence, 0.6, "a different movement is not claimed with confidence")
    }

    func testTeachExerciseNeedsOneSet() async throws {
        let store = PersonalPrototypeStore()
        let pipeline = pipeline(store: store)
        var still = WristSimulator()
        still.rest(10)
        let nothing = await pipeline.teachExercise(id: "my-curl", samples: still.samples)
        XCTAssertNil(nothing)

        let curl = await pipeline.teachExercise(id: "my-curl", samples: WristSimulator.curl(8))
        XCTAssertEqual(curl?.sampleCount, 1)
        await pipeline.teachExercise(id: "my-press", samples: WristSimulator.press(8))
        let found = events(await run(WristSimulator.curl(10, tempo: 2), on: pipeline))
        XCTAssertEqual(found.first?.exerciseId, "my-curl")
        XCTAssertEqual(found.first?.reps ?? 0, 10, accuracy: 1)
    }

    func testAILearningOffNeitherUsesNorUpdatesPrototypes() async throws {
        let store = PersonalPrototypeStore()
        await pipeline(store: store).teachExercise(id: "my-press", samples: WristSimulator.press(8))
        let before = store.prototypes
        let pipeline = pipeline(store: store, aiLearning: false)
        let eventStates = await run(WristSimulator.press(8), on: pipeline)
        let event = try XCTUnwrap(events(eventStates).first)
        XCTAssertFalse(event.isIdentified)
        let saved = await pipeline.recordUserCorrection(event: event, confirmedExerciseId: bench)
        XCTAssertEqual(saved, [])
        XCTAssertEqual(store.prototypes, before)
    }

    func testStillCountsWhenTheModelFails() async {
        let pipeline = pipeline(backend: FixedBackend(probabilities: [:], fails: true))
        await pipeline.setPriorExerciseIds([bench])
        let found = events(await run(WristSimulator.press(8), on: pipeline))
        XCTAssertEqual(found.first?.reps ?? 0, 8, accuracy: 1)
        XCTAssertEqual(found.first?.exerciseId, bench)
        XCTAssertEqual(found.first?.embedding, [Float](repeating: 0, count: 64))
    }

    func testFinishingMidSetKeepsTheReps() async throws {
        let pipeline = pipeline()
        let samples = WristSimulator.press(8, tempo: 2.4, lead: 3, tail: 0)
        let states = await run(samples, on: pipeline)
        XCTAssertEqual(events(states), [])
        let event = await pipeline.finishCurrentSet()
        XCTAssertEqual(try XCTUnwrap(event).reps, 8, accuracy: 1)
        let again = await pipeline.finishCurrentSet()
        XCTAssertNil(again)
    }

    func testResetDropsTheOpenSet() async {
        let pipeline = pipeline()
        _ = await run(WristSimulator.press(8, tail: 0), on: pipeline)
        await pipeline.reset()
        let state = await pipeline.state
        XCTAssertEqual(state, .idle)
        let event = await pipeline.finishCurrentSet()
        XCTAssertNil(event)
    }

    func testABreakInTheStreamClosesTheSet() async {
        var simulator = WristSimulator()
        simulator.rest(3)
        simulator.press(Array(repeating: .tempo(2.4), count: 6))
        simulator.skip(60)
        simulator.press(Array(repeating: .tempo(2.4), count: 6))
        simulator.rest(6)
        let found = events(await run(simulator.samples, on: pipeline()))
        XCTAssertEqual(found.count, 2)
        for event in found { XCTAssertEqual(event.reps, 6, accuracy: 1) }
    }

    func testBadAndRepeatedSamplesAreIgnored() async {
        var samples = WristSimulator.press(8)
        samples.insert(samples[400], at: 420)
        samples.insert(
            IMUSample(timestamp: .nan, acceleration: .zero, rotationRate: .zero, gravity: .zero), at: 500
        )
        let found = events(await run(samples, on: pipeline()))
        XCTAssertEqual(found.count, 1)
        XCTAssertEqual(found.first?.reps ?? 0, 8, accuracy: 1)
    }
}

// MARK: - Recorder

final class WatchIMURecorderTests: XCTestCase {
    private func sample(_ timestamp: Double) -> IMUSample {
        IMUSample(
            timestamp: timestamp, ax: 0.5, ay: -0.25, az: 0.125, gx: 1, gy: -2, gz: 3,
            gravX: 0, gravY: 0, gravZ: -1
        )
    }

    func testCSVFormat() {
        var recorder = WatchIMURecorder()
        XCTAssertTrue(recorder.isEmpty)
        recorder.beginSet(exerciseId: bench, setId: "set-1")
        recorder.record([sample(10), sample(11), sample(12)])
        recorder.endSet(reps: [.init(startedAt: 10.5, peakAt: 11, endedAt: 11.5)])

        XCTAssertEqual(
            recorder.csv(),
            """
            timestamp,ax,ay,az,gx,gy,gz,grav_x,grav_y,grav_z,exercise_id,set_id,rep_index
            10.0,0.5,-0.25,0.125,1.0,-2.0,3.0,0.0,0.0,-1.0,barbell-bench-press,set-1,0
            11.0,0.5,-0.25,0.125,1.0,-2.0,3.0,0.0,0.0,-1.0,barbell-bench-press,set-1,1
            12.0,0.5,-0.25,0.125,1.0,-2.0,3.0,0.0,0.0,-1.0,barbell-bench-press,set-1,0

            """
        )
    }

    func testMotionBetweenSetsIsLabelledNull() {
        var recorder = WatchIMURecorder()
        recorder.record([sample(1)])
        recorder.beginSet(exerciseId: bench)
        recorder.record([sample(2)])
        recorder.endSet()
        recorder.record([sample(3)])
        recorder.record([sample(4)])
        XCTAssertEqual(recorder.segments.map(\.exerciseId), ["null", bench, "null"])
        XCTAssertEqual(recorder.segments.map(\.samples.count), [1, 1, 2])
        XCTAssertEqual(Set(recorder.segments.map(\.setId)).count, 3)
        XCTAssertEqual(recorder.sampleCount, 4)
    }

    func testRepsAreCountedWhenNotGiven() throws {
        var recorder = WatchIMURecorder()
        recorder.beginSet(exerciseId: bench)
        recorder.record(WristSimulator.press(6))
        let set = try XCTUnwrap(recorder.endSet())
        XCTAssertEqual(set.reps.count, 6, accuracy: 1)
        XCTAssertNil(recorder.endSet())

        let indices = recorder.csv().split(separator: "\n").dropFirst().map { Int($0.split(separator: ",").last!)! }
        XCTAssertEqual(Set(indices), Set(0 ... set.reps.count))
        XCTAssertEqual(indices.first, 0)
        XCTAssertEqual(indices.last, 0)
    }

    func testDiscardLastSet() {
        var recorder = WatchIMURecorder()
        recorder.beginSet(exerciseId: bench)
        recorder.record([sample(1)])
        recorder.endSet()
        recorder.beginSet(exerciseId: curl)
        recorder.record([sample(2)])
        recorder.discardLastSet()
        XCTAssertEqual(recorder.segments.map(\.exerciseId), [bench])
        recorder.reset()
        XCTAssertTrue(recorder.isEmpty)
    }

    func testFileMatchesTextAndReplacesAnOlderFile() throws {
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).csv")
        defer { try? FileManager.default.removeItem(at: url) }
        try Data("old".utf8).write(to: url)
        var recorder = WatchIMURecorder()
        recorder.record([sample(1)])
        recorder.beginSet(exerciseId: "my, \"press\"", setId: "a")
        recorder.record([sample(2)])
        recorder.endSet()
        try recorder.writeCSV(to: url)
        XCTAssertEqual(try String(contentsOf: url, encoding: .utf8), recorder.csv())
        XCTAssertTrue(recorder.csv().contains(",\"my, \"\"press\"\"\",a,0\n"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path + ".partial"))
    }
}

// MARK: - Heart rate zones

final class HeartRateZoneTrackerTests: XCTestCase {
    func testTimeGoesToTheZoneOfThePreviousReading() {
        var tracker = HeartRateZoneTracker(config: HeartRateZoneConfig(maxHeartRate: 200))
        XCTAssertNil(tracker.currentZone)
        tracker.record(heartRate: 100, at: now)
        tracker.record(heartRate: 150, at: now + 5)
        tracker.record(heartRate: 190, at: now + 12)
        tracker.pause(at: now + 15)
        XCTAssertEqual(tracker.secondsByZone, [1: 5, 3: 7, 5: 3])
        XCTAssertEqual(tracker.currentZone, 5)
    }

    func testPausesAndLostContactAreNotCounted() {
        var tracker = HeartRateZoneTracker(config: HeartRateZoneConfig(maxHeartRate: 200))
        tracker.record(heartRate: 150, at: now)
        tracker.pause(at: now + 4)
        tracker.record(heartRate: 150, at: now + 10)
        tracker.record(heartRate: 150, at: now + 100)
        tracker.record(heartRate: .nan, at: now + 101)
        tracker.record(heartRate: 150, at: now + 90)
        tracker.record(heartRate: 150, at: now + 103)
        XCTAssertEqual(tracker.secondsByZone, [3: 7])
    }
}
