import Foundation
@testable import OpenWatchIMU

/// Wrist motion of one set, rep by rep, with everything fatigue does to it: slower lifts, sticking points, tremor,
/// longer breaks and reps that fail half way.
///
/// The path of the hand and the angle of the forearm come first, so acceleration, rotation and gravity agree. Signs
/// follow Core Motion, as in `WristSimulator`.
struct LiftSimulator {
    enum Lift {
        /// The hand goes straight down and up again.
        case press
        /// The forearm turns around the elbow, starting with the hand at the thigh.
        case curl
        /// The forearm rocks over a hand on the floor.
        case pushUp
        /// The same below a bar.
        case pullUp

        /// Progress at which the lifter rests before the first rep.
        var isLoweredFirst: Bool { self == .press || self == .pushUp }

        /// Forward, up and the angle of the forearm. `height` is 0 at the bottom of the lift and 1 at the top.
        func pose(_ height: Double) -> (forward: Double, up: Double, angle: Double) {
            switch self {
            case .press:
                return (0, 0.45 * height, .pi - 0.12 * (1 - height))
            case .curl:
                let angle = 0.1 + 2.3 * height
                return (0.27 * sin(angle), -0.27 * cos(angle), angle)
            case .pushUp:
                let angle = 0.12 + 0.3 * (1 - height)
                return (-0.08 * sin(angle), 0.08 * cos(angle), angle)
            case .pullUp:
                let angle = .pi - 0.15 - 0.3 * height
                return (-0.08 * sin(angle), 0.08 * cos(angle), angle)
            }
        }
    }

    struct Rep {
        var up = 1.0
        var down = 1.2
        var pause = 0.2
        /// Seconds the weight stands almost still half way up.
        var stall = 0.0
        /// Shaking at 8.5 Hz while lifting, in g.
        var tremor = 0.0
    }

    let lift: Lift
    private(set) var height: Double
    private var path: [(height: Double, tremor: Double)] = []

    init(_ lift: Lift) {
        self.lift = lift
        height = lift.isLoweredFirst ? 1 : 0
    }

    var seconds: Double { Double(path.count) / IMUSample.sampleRate }

    mutating func hold(_ seconds: Double, tremor: Double = 0) {
        path += Array(repeating: (height, tremor), count: Int((seconds * IMUSample.sampleRate).rounded()))
    }

    mutating func move(to target: Double, seconds: Double, tremor: Double = 0) {
        let count = max(1, Int((seconds * IMUSample.sampleRate).rounded())), start = height
        path += (1 ... count).map { i in
            (start + (target - start) * (1 - cos(.pi * Double(i) / Double(count))) / 2, tremor)
        }
        height = target
    }

    mutating func perform(_ rep: Rep) {
        func raise() {
            if rep.stall > 0 {
                move(to: 0.5, seconds: rep.up / 2, tremor: rep.tremor)
                move(to: 0.53, seconds: rep.stall, tremor: rep.tremor)
                move(to: 1, seconds: rep.up / 2, tremor: rep.tremor)
            } else {
                move(to: 1, seconds: rep.up, tremor: rep.tremor)
            }
        }
        if lift.isLoweredFirst {
            move(to: 0, seconds: rep.down)
            raise()
        } else {
            raise()
            move(to: 0, seconds: rep.down)
        }
        hold(rep.pause)
    }

    func samples(startingAt start: Double = 100, seed: UInt64 = 7) -> [IMUSample] {
        var random = Noise(state: seed)
        let step = 1 / IMUSample.sampleRate
        func pose(_ i: Int) -> (forward: Double, up: Double, angle: Double) {
            lift.pose(path[min(path.count - 1, max(0, i))].height)
        }
        return path.indices.map { i in
            let (a, b, c) = (pose(i - 1), pose(i), pose(i + 1))
            let forward = (a.forward - 2 * b.forward + c.forward) / (step * step) / 9.80665
            let up = (a.up - 2 * b.up + c.up) / (step * step) / 9.80665
            let turn = (c.angle - a.angle) / (2 * step)
            let (sine, cosine) = (sin(b.angle), cos(b.angle))
            let time = Double(i) * step
            let shake = path[i].tremor * sin(2 * .pi * 8.5 * time)
            return IMUSample(
                timestamp: start + time,
                ax: random.around(-(forward * sine - up * cosine) + shake, 0.006),
                ay: random.around(0.6 * shake, 0.006),
                az: random.around(-(forward * cosine + up * sine), 0.006),
                gx: random.around(3 * shake, 0.015), gy: random.around(-turn, 0.015), gz: random.around(0, 0.015),
                gravX: Float(cosine), gravY: 0, gravZ: Float(-sine)
            )
        }
    }

    /// A whole set with three seconds of rest before it and `tail` seconds after it.
    static func set(_ lift: Lift, _ reps: [Rep], tail: Double = 5) -> [IMUSample] {
        var simulator = LiftSimulator(lift)
        simulator.hold(3)
        reps.forEach { simulator.perform($0) }
        simulator.hold(tail)
        return simulator.samples()
    }
}

struct Noise {
    var state: UInt64

    mutating func unit() -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return Double((z ^ (z >> 31)) >> 11) / Double(UInt64(1) << 53)
    }

    mutating func around(_ value: Double, _ level: Double) -> Float {
        Float(value + level * (unit() + unit() + unit() - 1.5) * 2)
    }
}
