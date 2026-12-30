import Foundation

/// One 50 Hz reading in the canonical wrist frame: left wrist, Digital Crown on the right.
/// In that frame +X points toward the hand, +Y toward the little finger and +Z out of the watch face.
public struct IMUSample: Codable, Hashable, Sendable {
    /// Every engine in this module assumes samples arrive at this rate.
    public static let sampleRate = 50.0

    /// Seconds on a monotonic clock.
    public let timestamp: Double
    /// User acceleration in g, with gravity removed and Core Motion's sign: it points opposite to the way
    /// the wrist really accelerates. See `verticalAcceleration`.
    public let ax: Float
    public let ay: Float
    public let az: Float
    /// Rotation rate in rad/s.
    public let gx: Float
    public let gy: Float
    public let gz: Float
    /// Gravity in g. Points down.
    public let gravX: Float
    public let gravY: Float
    public let gravZ: Float

    public init(
        timestamp: Double,
        ax: Float, ay: Float, az: Float,
        gx: Float, gy: Float, gz: Float,
        gravX: Float, gravY: Float, gravZ: Float
    ) {
        self.timestamp = timestamp
        self.ax = ax
        self.ay = ay
        self.az = az
        self.gx = gx
        self.gy = gy
        self.gz = gz
        self.gravX = gravX
        self.gravY = gravY
        self.gravZ = gravZ
    }

    public init(timestamp: Double, acceleration: SIMD3<Float>, rotationRate: SIMD3<Float>, gravity: SIMD3<Float>) {
        self.init(
            timestamp: timestamp,
            ax: acceleration.x, ay: acceleration.y, az: acceleration.z,
            gx: rotationRate.x, gy: rotationRate.y, gz: rotationRate.z,
            gravX: gravity.x, gravY: gravity.y, gravZ: gravity.z
        )
    }

    public var acceleration: SIMD3<Float> { SIMD3(ax, ay, az) }
    public var rotationRate: SIMD3<Float> { SIMD3(gx, gy, gz) }
    public var gravity: SIMD3<Float> { SIMD3(gravX, gravY, gravZ) }

    /// The nine model channels in the order the Core ML input expects.
    public var channels: [Float] { [ax, ay, az, gx, gy, gz, gravX, gravY, gravZ] }

    var isFinite: Bool { timestamp.isFinite && channels.allSatisfy(\.isFinite) }
}

/// How the watch is worn, as reported by `WKInterfaceDevice`.
public struct WristPlacement: Codable, Hashable, Sendable {
    public enum Side: String, Codable, CaseIterable, Sendable, Hashable {
        case left, right
    }

    public var wrist: Side
    public var crown: Side

    public init(wrist: Side, crown: Side) {
        self.wrist = wrist
        self.crown = crown
    }

    public static let canonical = WristPlacement(wrist: .left, crown: .right)

    public static let allCases: [WristPlacement] = Side.allCases.flatMap { wrist in
        Side.allCases.map { WristPlacement(wrist: wrist, crown: $0) }
    }
}

/// Converts raw Core Motion vectors into the canonical wrist frame, so the same lift gives the same
/// signal whichever wrist and crown direction the user picked.
public struct WristOrientationNormalizer: Hashable, Sendable {
    public let placement: WristPlacement

    private let vectorSigns: SIMD3<Float>
    private let rotationSigns: SIMD3<Float>

    public init(placement: WristPlacement) {
        self.placement = placement
        // Crown on the left means the watch is turned 180 degrees about the axis through its face.
        let turned: SIMD3<Float> = placement.crown == .left ? [-1, -1, 1] : [1, 1, 1]
        // The right arm is a mirror image of the left. Mirroring flips X for ordinary vectors. A rotation
        // rate is a pseudovector, so the same mirror leaves X alone and flips Y and Z.
        let isMirrored = placement.wrist == .right
        vectorSigns = turned * (isMirrored ? [-1, 1, 1] : [1, 1, 1])
        rotationSigns = turned * (isMirrored ? [1, -1, -1] : [1, 1, 1])
    }

    public func normalize(
        timestamp: Double,
        userAcceleration: SIMD3<Float>,
        rotationRate: SIMD3<Float>,
        gravity: SIMD3<Float>
    ) -> IMUSample {
        IMUSample(
            timestamp: timestamp,
            acceleration: userAcceleration * vectorSigns,
            rotationRate: rotationRate * rotationSigns,
            gravity: gravity * vectorSigns
        )
    }

    /// `raw` holds device-frame values.
    public func normalize(_ raw: IMUSample) -> IMUSample {
        normalize(
            timestamp: raw.timestamp,
            userAcceleration: raw.acceleration,
            rotationRate: raw.rotationRate,
            gravity: raw.gravity
        )
    }
}

/// Averages groups of samples to bring a faster sensor down to 50 Hz. Averaging also removes most of the
/// vibration that would otherwise show up as false low-frequency motion at the lower rate.
public struct IMUDecimator: Sendable {
    public let factor: Int
    private var pending: [IMUSample] = []

    /// - Parameter sensorRate: Samples per second coming in, such as 200 for `CMBatchedSensorManager`.
    public init(sensorRate: Double) {
        factor = sensorRate.isFinite ? max(1, Int((sensorRate / IMUSample.sampleRate).rounded())) : 1
    }

    /// Samples that do not fill a group are kept for the next call.
    public mutating func decimate(_ samples: [IMUSample]) -> [IMUSample] {
        guard factor > 1 else { return samples }
        pending += samples
        let usable = pending.count - pending.count % factor
        let output = stride(from: 0, to: usable, by: factor).map { Self.average(pending[$0 ..< $0 + factor]) }
        pending.removeFirst(usable)
        return output
    }

    private static func average(_ group: ArraySlice<IMUSample>) -> IMUSample {
        let scale = 1 / Float(group.count)
        // Timestamps are large, so they are averaged as offsets to keep their precision.
        let start = group.first?.timestamp ?? 0
        return IMUSample(
            timestamp: start + group.reduce(0) { $0 + $1.timestamp - start } / Double(group.count),
            acceleration: group.reduce(.zero) { $0 + $1.acceleration } * scale,
            rotationRate: group.reduce(.zero) { $0 + $1.rotationRate } * scale,
            gravity: group.reduce(.zero) { $0 + $1.gravity } * scale
        )
    }
}
