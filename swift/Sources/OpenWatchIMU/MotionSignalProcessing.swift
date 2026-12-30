import Accelerate
import Foundation

/// Filters and statistics shared by the motion engines. Everything runs at `rate`, which is half the
/// sensor rate: lifting motion ends near 2.5 Hz, and halving the data halves the battery cost.
enum MotionSignal {
    static let decimation = 2
    static let rate = IMUSample.sampleRate / Double(decimation)
    static let metresPerSecondSquaredPerG = 9.80665

    // MARK: Filtering

    struct Biquad {
        let b0, b1, b2, a1, a2: Double

        /// Second-order Butterworth.
        static func lowPass(_ cutoff: Double, rate: Double = MotionSignal.rate) -> Biquad {
            make(cutoff, rate) { cosine in ((1 - cosine) / 2, 1 - cosine, (1 - cosine) / 2) }
        }

        static func highPass(_ cutoff: Double, rate: Double = MotionSignal.rate) -> Biquad {
            make(cutoff, rate) { cosine in ((1 + cosine) / 2, -(1 + cosine), (1 + cosine) / 2) }
        }

        private static func make(
            _ cutoff: Double, _ rate: Double, _ numerator: (Double) -> (Double, Double, Double)
        ) -> Biquad {
            let omega = 2 * Double.pi * min(cutoff, rate * 0.45) / rate
            let alpha = sin(omega) / 2.0.squareRoot()
            let a0 = 1 + alpha
            let (b0, b1, b2) = numerator(cos(omega))
            return Biquad(b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: -2 * cos(omega) / a0, a2: (1 - alpha) / a0)
        }

        func apply(to x: inout [Double]) {
            var z1 = 0.0, z2 = 0.0
            for i in x.indices {
                let input = x[i]
                let output = b0 * input + z1
                z1 = b1 * input - a1 * output + z2
                z2 = b2 * input - a2 * output
                x[i] = output
            }
        }
    }

    /// Runs the filters forward and backward so peaks stay where they happened. The signal is padded with
    /// zeros, which for acceleration and rotation rate means the wrist is still before and after.
    ///
    /// With `integrating`, returns the running integral of the filtered signal. The integral starts inside
    /// the padding, so what the filter spreads ahead of the first sample is not lost as an offset.
    static func filterZeroPhase(
        _ x: [Double], _ filters: [Biquad], integrating: Bool = false, paddingSeconds: Double = 4
    ) -> [Double] {
        let padding = [Double](repeating: 0, count: Int(paddingSeconds * rate))
        var y = padding + x + padding
        for filter in filters { filter.apply(to: &y) }
        y.reverse()
        for filter in filters { filter.apply(to: &y) }
        y.reverse()
        if integrating { y = cumulativeIntegral(y, step: 1 / rate) }
        return Array(y[padding.count ..< padding.count + x.count])
    }

    /// `filterZeroPhase` for signals that rest at a level other than zero, such as gravity. The signal is held at
    /// its first and last value instead of dropping to zero, so the ends do not ring.
    static func filterZeroPhaseHoldingEnds(
        _ x: [Double], _ filters: [Biquad], paddingSeconds: Double = 4
    ) -> [Double] {
        guard let first = x.first, let last = x.last else { return [] }
        let count = Int(paddingSeconds * rate)
        // Both passes start on a constant that has been subtracted, so neither begins with a jump.
        var y = [Double](repeating: 0, count: count) + x.map { $0 - first }
            + [Double](repeating: last - first, count: count)
        for filter in filters { filter.apply(to: &y) }
        y.reverse()
        for filter in filters { filter.apply(to: &y) }
        y.reverse()
        return Array(y[count ..< count + x.count])
    }

    /// Centred moving average. The window shrinks at both ends.
    static func smoothed(_ x: [Double], seconds: Double) -> [Double] {
        let half = Int(seconds * rate / 2)
        var sums = [0.0]
        sums.reserveCapacity(x.count + 1)
        for value in x { sums.append(sums.last! + value) }
        return x.indices.map { i in
            let lower = max(0, i - half), upper = min(x.count, i + half + 1)
            return (sums[upper] - sums[lower]) / Double(upper - lower)
        }
    }

    /// Averages neighbouring samples, which also removes most of the content the lower rate cannot hold.
    static func decimated(_ samples: [IMUSample], _ value: (IMUSample) -> Double) -> [Double] {
        stride(from: 0, to: samples.count - decimation + 1, by: decimation).map { start in
            var sum = 0.0
            for i in start ..< start + decimation { sum += value(samples[i]) }
            return sum / Double(decimation)
        }
    }

    static func cumulativeIntegral(_ x: [Double], step: Double) -> [Double] {
        var total = 0.0
        var previous = x.first ?? 0
        return x.map { value in
            total += (previous + value) / 2 * step
            previous = value
            return total
        }
    }

    // MARK: Statistics

    static func rms(_ x: some Collection<Double>) -> Double {
        guard !x.isEmpty else { return 0 }
        return (x.reduce(0) { $0 + $1 * $1 } / Double(x.count)).squareRoot()
    }

    static func mean(_ x: some Collection<Double>) -> Double {
        x.isEmpty ? 0 : x.reduce(0, +) / Double(x.count)
    }

    /// - Parameter q: 0...1
    static func quantile(_ x: some Collection<Double>, _ q: Double) -> Double {
        guard !x.isEmpty else { return 0 }
        var values = Array(x)
        let wanted = Int((Double(values.count - 1) * q).rounded())
        // Quickselect. Sorting a whole minute of motion for one value took most of the time spent here.
        return values.withUnsafeMutableBufferPointer { values in
            var low = 0, high = values.count - 1
            while low < high {
                let pivot = values[(low + high) / 2]
                var i = low, j = high
                while i <= j {
                    while values[i] < pivot { i += 1 }
                    while values[j] > pivot { j -= 1 }
                    if i <= j {
                        values.swapAt(i, j)
                        i += 1
                        j -= 1
                    }
                }
                if wanted <= j { high = j } else if wanted >= i { low = i } else { break }
            }
            return values[wanted]
        }
    }

    /// Correlation of the signal with itself at each lag, scaled by the energy of the overlapping parts so
    /// short sets are not penalised at long lags.
    static func autocorrelation(_ x: ArraySlice<Double>, maximumLag: Int) -> [Double] {
        let x = Array(x)
        guard x.count > 2 else { return [] }
        var energy = [0.0]
        energy.reserveCapacity(x.count + 1)
        for value in x { energy.append(energy.last! + value * value) }
        return x.withUnsafeBufferPointer { buffer in
            (0 ... min(maximumLag, x.count - 2)).map { lag in
                guard let start = buffer.baseAddress else { return 0 }
                var sum = 0.0
                vDSP_dotprD(start, 1, start + lag, 1, &sum, vDSP_Length(x.count - lag))
                let scale = (energy[x.count - lag] * (energy[x.count] - energy[lag])).squareRoot()
                return scale > 1e-12 ? sum / scale : 0
            }
        }
    }

    /// The first lag at which the signal clearly repeats, and how well it repeats there (0...1).
    ///
    /// Later multiples of the true period can score slightly higher by chance, so the shortest lag that comes
    /// close to the best one wins.
    /// - Parameter closeness: Share of the best score that counts as close. Raise it for signals that can show two
    ///   similar bumps per repetition.
    static func rhythm(
        of x: ArraySlice<Double>, lagRange: ClosedRange<Double>, closeness: Double = 0.65
    ) -> (period: Double, strength: Double)? {
        let correlation = autocorrelation(x, maximumLag: Int((lagRange.upperBound * rate).rounded(.up)) + 1)
        let first = max(1, Int((lagRange.lowerBound * rate).rounded(.down)))
        guard correlation.count - 1 > first else { return nil }
        let maxima = (first ..< correlation.count - 1).filter {
            correlation[$0] > correlation[$0 - 1] && correlation[$0] >= correlation[$0 + 1]
        }
        guard let best = maxima.map({ correlation[$0] }).max(), best > 0,
              let lag = maxima.first(where: { correlation[$0] >= best * closeness })
        else { return nil }
        return (Double(lag) / rate, min(1, correlation[lag]))
    }

    /// Several channels of the same length, stored moment by moment.
    struct Frames {
        let count: Int
        /// Channels in each frame.
        let width: Int
        /// Every channel of the first moment, then every channel of the second, and so on.
        fileprivate let values: [Float]

        init(_ channels: [[Double]]) {
            width = channels.count
            count = channels.first?.count ?? 0
            var values = [Float](repeating: 0, count: width * count)
            for (offset, channel) in channels.enumerated() {
                for i in channel.indices { values[i * width + offset] = Float(channel[i]) }
            }
            self.values = values
        }

        private init(values: [Float], width: Int) {
            self.values = values
            self.width = width
            count = values.count / max(width, 1)
        }

        /// Sums of neighbouring frames, at half the rate.
        fileprivate var halved: Frames {
            let half = count / 2
            var result = [Float](repeating: 0, count: half * width)
            values.withUnsafeBufferPointer { source in
                result.withUnsafeMutableBufferPointer { target in
                    guard let from = source.baseAddress, let to = target.baseAddress else { return }
                    for i in 0 ..< half {
                        let pair = from + 2 * i * width
                        vDSP_vadd(pair, 1, pair + width, 1, to + i * width, 1, vDSP_Length(width))
                    }
                }
            }
            return Frames(values: result, width: width)
        }

        /// The channels at some moments, one after the other. Outside the recording everything is zero.
        func values(at moments: [Int]) -> [Float] {
            var result = [Float](repeating: 0, count: moments.count * width)
            values.withUnsafeBufferPointer { source in
                result.withUnsafeMutableBufferPointer { target in
                    guard let from = source.baseAddress, let to = target.baseAddress else { return }
                    for (offset, i) in moments.enumerated() where 0 ..< count ~= i {
                        (to + offset * width).update(from: from + i * width, count: width)
                    }
                }
            }
            return result
        }
    }

    static func dot(_ a: [Float], _ b: [Float]) -> Double {
        var sum: Float = 0
        vDSP_dotpr(a, 1, b, 1, &sum, vDSP_Length(min(a.count, b.count)))
        return Double(sum)
    }

    /// `rhythm` for motion on several channels, which have to repeat together. Accurate to 0.08 s, because every
    /// second frame is enough to tell one rep from two and takes a quarter of the time.
    static func rhythm(
        of frames: Frames, lagRange: ClosedRange<Double>, closeness: Double
    ) -> (period: Double, strength: Double)? {
        let frames = frames.halved
        let (count, width) = (frames.count, frames.width)
        let rate = rate / 2
        let longest = min(Int((lagRange.upperBound * rate).rounded(.up)) + 1, count - 2)
        let first = max(1, Int((lagRange.lowerBound * rate).rounded(.down)))
        guard longest > first else { return nil }
        let correlation = frames.values.withUnsafeBufferPointer { buffer -> [Double] in
            guard let x = buffer.baseAddress else { return [] }
            func product(_ a: Int, _ b: Int, _ length: Int) -> Double {
                var sum: Float = 0
                vDSP_dotpr(x + a * width, 1, x + b * width, 1, &sum, vDSP_Length(length * width))
                return Double(sum)
            }
            var energy = [0.0]
            energy.reserveCapacity(count + 1)
            for i in 0 ..< count { energy.append(energy[i] + product(i, i, 1)) }
            return (first - 1 ... longest).map { lag in
                let scale = (energy[count - lag] * (energy[count] - energy[lag])).squareRoot()
                return scale > 1e-12 ? product(0, lag, count - lag) / scale : 0
            }
        }
        let maxima = correlation.indices.dropFirst().dropLast().filter {
            correlation[$0] > correlation[$0 - 1] && correlation[$0] >= correlation[$0 + 1]
        }
        guard let best = maxima.map({ correlation[$0] }).max(), best > 0,
              let i = maxima.first(where: { correlation[$0] >= best * closeness })
        else { return nil }
        return (Double(i + first - 1) / rate, min(1, correlation[i]))
    }

    /// How well the signal repeats after about `period` seconds, 0...1.
    static func repetition(of x: [Double], period: Double) -> Double {
        let lag = period * rate
        let correlation = autocorrelation(x[...], maximumLag: Int((lag * 1.15).rounded(.up)))
        let first = max(1, Int(lag * 0.85))
        guard first < correlation.count else { return 0 }
        return min(1, max(0, correlation[first...].max() ?? 0))
    }

    // MARK: Principal axis

    /// First principal component of zero-mean channels, by power iteration.
    static func principalAxis(_ channels: [[Double]], over range: Range<Int>) -> [Double] {
        let count = channels.count
        var covariance = [[Double]](repeating: [Double](repeating: 0, count: count), count: count)
        for row in 0 ..< count {
            for column in row ..< count {
                var sum = 0.0
                for i in range { sum += channels[row][i] * channels[column][i] }
                covariance[row][column] = sum
                covariance[column][row] = sum
            }
        }
        // Starting from the strongest channel keeps the sign and the result reproducible.
        let strongest = (0 ..< count).max { covariance[$0][$0] < covariance[$1][$1] } ?? 0
        var axis = covariance[strongest]
        for _ in 0 ..< 60 {
            let norm = axis.reduce(0) { $0 + $1 * $1 }.squareRoot()
            guard norm > 1e-12 else { return (0 ..< count).map { $0 == strongest ? 1 : 0 } }
            let unit = axis.map { $0 / norm }
            axis = covariance.map { row in zip(row, unit).reduce(0) { $0 + $1.0 * $1.1 } }
        }
        let norm = axis.reduce(0) { $0 + $1 * $1 }.squareRoot()
        return axis.map { $0 / max(norm, 1e-12) }
    }

    static func project(_ channels: [[Double]], onto axis: [Double]) -> [Double] {
        guard let length = channels.first?.count else { return [] }
        return (0 ..< length).map { i in
            channels.indices.reduce(0) { $0 + channels[$1][i] * axis[$1] }
        }
    }

    // MARK: Peaks

    struct Peak: Hashable {
        let index: Int
        let height: Double
    }

    /// Local maxima above zero that stand out from their surroundings by at least `prominence`.
    static func peaks(in x: [Double], over range: Range<Int>, prominence: Double) -> [Peak] {
        var result: [Peak] = []
        for i in range where i > 0 && i < x.count - 1 && x[i] >= prominence && x[i] > x[i - 1] && x[i] >= x[i + 1] {
            var left = x[i], right = x[i]
            var j = i - 1
            while j >= 0, x[j] <= x[i] {
                left = min(left, x[j])
                j -= 1
            }
            // Outside the segment the wrist counts as still.
            if j < 0 { left = min(left, 0) }
            j = i + 1
            while j < x.count, x[j] <= x[i] {
                right = min(right, x[j])
                j += 1
            }
            if j == x.count { right = min(right, 0) }
            if x[i] - max(left, right) >= prominence { result.append(Peak(index: i, height: x[i])) }
        }
        return result
    }

    /// Turning points that are at least `least` apart, in order. Each is the highest or lowest one between its neighbours.
    static func turningPoints(
        _ way: [Double], over range: Range<Int>, least: Double
    ) -> [(index: Int, isTop: Bool)] {
        guard let start = range.first else { return [] }
        var points: [(index: Int, isTop: Bool)] = []
        var low = start, high = start
        var isRising: Bool?
        for i in range {
            if way[i] > way[high] { high = i }
            if way[i] < way[low] { low = i }
            if isRising != true, way[i] - way[low] >= least {
                points.append((low, false))
                isRising = true
                high = i
            } else if isRising != false, way[high] - way[i] >= least {
                points.append((high, true))
                isRising = false
                low = i
            }
        }
        if let isRising { points.append((isRising ? high : low, isRising)) }
        return points
    }

    /// Drops the lower of any two peaks closer than `distance` samples.
    static func separated(_ peaks: [Peak], by distance: Double) -> [Peak] {
        var kept: [Peak] = []
        for peak in peaks.sorted(by: { ($0.height, $1.index) > ($1.height, $0.index) })
        where kept.allSatisfy({ abs(Double($0.index - peak.index)) >= distance }) {
            kept.append(peak)
        }
        return kept.sorted { $0.index < $1.index }
    }
}

// MARK: - Vector helpers

extension SIMD3 where Scalar == Double {
    init(_ v: SIMD3<Float>) { self.init(Double(v.x), Double(v.y), Double(v.z)) }

    func dot(_ other: SIMD3<Double>) -> Double { (self * other).sum() }
    var length: Double { dot(self).squareRoot() }
    var normalized: SIMD3<Double> { length > 1e-9 ? self / length : self }
}

extension IMUSample {
    /// True upward acceleration in g.
    ///
    /// Core Motion reports `userAcceleration` with the opposite sign to the real acceleration: in free fall
    /// the total reading is zero, so `userAcceleration` is `-gravity`, which points up while the watch
    /// accelerates down. Projecting it on the downward gravity vector therefore gives upward acceleration.
    var verticalAcceleration: Double {
        SIMD3<Double>(acceleration).dot(SIMD3<Double>(gravity).normalized)
    }
}

enum Embedding {
    static let dimension = MovementPrototypeSnapshot.embeddingDimension

    /// Nil when the vector has no direction, or holds NaN or infinity.
    static func normalized(_ v: [Float]) -> [Float]? {
        let norm = v.reduce(0) { $0 + $1 * $1 }.squareRoot()
        guard norm.isFinite, norm > 1e-6 else { return nil }
        return v.map { $0 / norm }
    }

    static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Double {
        guard a.count == b.count, let a = normalized(a), let b = normalized(b) else { return 0 }
        return Double(zip(a, b).reduce(0) { $0 + $1.0 * $1.1 })
    }

    static func weightedMean(_ vectors: [(vector: [Float], weight: Double)]) -> [Float]? {
        var sum = [Float](repeating: 0, count: dimension)
        for (vector, weight) in vectors where vector.count == dimension {
            for i in 0 ..< dimension { sum[i] += vector[i] * Float(weight) }
        }
        return normalized(sum)
    }
}
