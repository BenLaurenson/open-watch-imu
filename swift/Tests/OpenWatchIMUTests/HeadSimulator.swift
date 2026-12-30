import Foundation
@testable import OpenWatchIMU

/// Motion of the headphones, from where the head is and how it is held.
///
/// They sit beside and above the joint of the neck, so nodding and tipping move them up and down although the body
/// stays where it is. Acceleration, rotation and gravity follow from the same path. Signs follow Core Motion.
struct HeadSimulator {
    struct Pose {
        /// Metres. The joint of the neck above the floor, and how far forward it is.
        var height = 1.6
        var forward = 0.0
        /// Degrees. Positive is face down, turned to the left and tipped to the right shoulder.
        var pitch = 0.0
        var yaw = 0.0
        var roll = 0.0

        fileprivate func mixed(with other: Pose, _ share: Double) -> Pose {
            func mix(_ value: KeyPath<Pose, Double>) -> Double {
                self[keyPath: value] + (other[keyPath: value] - self[keyPath: value]) * share
            }
            return Pose(
                height: mix(\.height), forward: mix(\.forward), pitch: mix(\.pitch), yaw: mix(\.yaw), roll: mix(\.roll)
            )
        }
    }

    struct Rep {
        var up = 1.0
        var down = 1.4
        /// Seconds at the end of the rep.
        var pause = 0.3
    }

    /// Fine enough to take second derivatives.
    private static let fineRate = 400.0
    private static let ear = SIMD3(0.075, 0.02, 0.12)

    private(set) var pose: Pose
    private var path: [Pose] = []

    init(_ pose: Pose = Pose()) { self.pose = pose }

    var seconds: Double { Double(path.count) / Self.fineRate }

    mutating func hold(_ seconds: Double) {
        path += Array(repeating: pose, count: Int((seconds * Self.fineRate).rounded()))
    }

    /// With the least possible jerk, as people move. Acceleration sets in gradually, so few samples are enough to follow it.
    mutating func move(to target: Pose, seconds: Double) {
        let count = max(1, Int((seconds * Self.fineRate).rounded())), start = pose
        path += (1 ... count).map { i in
            let time = Double(i) / Double(count)
            return start.mixed(with: target, pow(time, 3) * (10 - 15 * time + 6 * time * time))
        }
        pose = target
    }

    mutating func move(seconds: Double, _ change: (inout Pose) -> Void) {
        var target = pose
        change(&target)
        move(to: target, seconds: seconds)
    }

    /// Anything else, as a function of time. It sets in and fades out within a second, and the head is back where it was.
    mutating func follow(_ seconds: Double, _ change: (inout Pose, _ time: Double) -> Void) {
        let start = pose
        path += (0 ..< Int(seconds * Self.fineRate)).map { i in
            let time = Double(i) / Self.fineRate
            var next = start
            change(&next, time)
            let share = min(1, time, seconds - time)
            return start.mixed(with: next, (1 - cos(.pi * share)) / 2)
        }
    }

    /// - Parameters:
    ///   - travel: Metres from the bottom of a rep to its top.
    ///   - pitch: Degrees the head tips forward on the way up.
    mutating func lift(_ reps: [Rep], travel: Double, pitch: Double = 0, lowersFirst: Bool) {
        for rep in reps {
            func go(up: Bool) {
                move(seconds: up ? rep.up : rep.down) {
                    $0.height += up ? travel : -travel
                    $0.pitch += up ? pitch : -pitch
                }
            }
            go(up: !lowersFirst)
            go(up: lowersFirst)
            hold(rep.pause)
        }
    }

    /// Turns the head from side to side during everything so far.
    mutating func lookAround(_ degrees: Double, every seconds: Double) {
        for i in path.indices { path[i].yaw += degrees * sin(2 * .pi * Double(i) / Self.fineRate / seconds) }
    }

    mutating func walk(_ seconds: Double, step: Double = 0.55) {
        follow(seconds) { pose, time in
            pose.height += 0.0225 * cos(2 * .pi * time / step)
            pose.yaw += 6 * sin(.pi * time / step)
        }
    }

    /// - Parameter rate: Readings per second. Headphones send between 25 and 100.
    func samples(
        rate: Double = 25, noise: Double = 0.005, startingAt start: Double = 100, seed: UInt64 = 11
    ) -> [HeadphoneMotionSample] {
        var random = Noise(state: seed)
        let step = 1 / Self.fineRate
        func at(_ i: Int) -> Pose { path[min(path.count - 1, max(0, i))] }
        func position(_ pose: Pose) -> SIMD3<Double> {
            SIMD3(0, pose.forward, pose.height) + Self.axes(pose).applied(to: Self.ear)
        }
        return (0 ..< Int(seconds * rate)).map { n in
            let time = Double(n) / rate, i = Int((time * Self.fineRate).rounded())
            let axes = Self.axes(at(i)), next = Self.axes(at(i + 1))
            let acceleration = (position(at(i - 1)) - 2 * position(at(i)) + position(at(i + 1))) / (step * step) / 9.80665
            let user = axes.reversed(-acceleration), gravity = axes.reversed(SIMD3(0, 0, -1))
            // Small rotations: the axes of the next moment seen from this one.
            let (x, y) = (axes.reversed(next.x), axes.reversed(next.y))
            let turn = SIMD3(y.z, -x.z, x.y) / step
            func noisy(_ v: SIMD3<Double>, _ level: Double) -> SIMD3<Float> {
                SIMD3(random.around(v.x, level), random.around(v.y, level), random.around(v.z, level))
            }
            return HeadphoneMotionSample(
                timestamp: start + time, userAcceleration: noisy(user, noise), rotationRate: noisy(turn, 0.02),
                gravity: noisy(gravity, 0.004)
            )
        }
    }

    /// Where right, front and up of the head point.
    private struct Axes {
        let x, y, z: SIMD3<Double>

        func applied(to v: SIMD3<Double>) -> SIMD3<Double> { x * v.x + y * v.y + z * v.z }
        func reversed(_ v: SIMD3<Double>) -> SIMD3<Double> { SIMD3((x * v).sum(), (y * v).sum(), (z * v).sum()) }
    }

    private static func axes(_ pose: Pose) -> Axes {
        let pitch = pose.pitch * .pi / 180, yaw = pose.yaw * .pi / 180, roll = pose.roll * .pi / 180
        func world(_ v: SIMD3<Double>) -> SIMD3<Double> {
            let a = SIMD3(v.x * cos(roll) + v.z * sin(roll), v.y, -v.x * sin(roll) + v.z * cos(roll))
            let b = SIMD3(a.x, a.y * cos(pitch) + a.z * sin(pitch), -a.y * sin(pitch) + a.z * cos(pitch))
            return SIMD3(b.x * cos(yaw) - b.y * sin(yaw), b.x * sin(yaw) + b.y * cos(yaw), b.z)
        }
        return Axes(x: world(SIMD3(1, 0, 0)), y: world(SIMD3(0, 1, 0)), z: world(SIMD3(0, 0, 1)))
    }
}
