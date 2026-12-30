import Foundation

/// What the model made of a stretch of motion, used to tell reps from the movements around a set.
///
/// The model calls a window active when at least half of it is lifting. Its activity therefore passes 0.5 at the
/// moment the set starts, and again when it ends.
struct LiftingEvidence: Hashable, Sendable {
    /// Middle of each window, oldest first, in sample time.
    private let times: [Double]
    private let activity: [Double]
    /// The model is sure which exercise it sees, so the motion cannot be walking.
    let isNamed: Bool

    init(_ windows: [(time: Double, activity: Double)], isNamed: Bool) {
        times = windows.map(\.time)
        activity = windows.map(\.activity)
        self.isNamed = isNamed
    }

    /// Between two windows the activity is interpolated. Before the first and after the last it stays level.
    func activity(at time: Double) -> Double {
        guard let next = times.firstIndex(where: { $0 >= time }) else { return activity.last ?? 0 }
        guard next > 0 else { return activity[0] }
        let share = (time - times[next - 1]) / max(times[next] - times[next - 1], 1e-9)
        return activity[next - 1] + share * (activity[next] - activity[next - 1])
    }

    func mean(from start: Double, to end: Double) -> Double {
        let inside = zip(times, activity).filter { start ... max(start, end) ~= $0.0 }.map(\.1)
        return inside.isEmpty ? activity(at: (start + end) / 2) : MotionSignal.mean(inside)
    }
}

/// Finds the repetitions in motion that was recorded on several channels.
///
/// Reps resemble each other on every channel. Unracking, racking and standing up may be as large as a rep on one
/// of them, but not alike on all.
struct RepSequence {
    enum Tuning {
        // Choosing peaks.

        /// A peak below this share of its neighbours is never a rep.
        static let leastHeight = 0.35
        /// What a gap of half or twice the usual length costs, where a full rep is worth 1.
        static let tempoCost = 1.0
        /// A pause costs at most this, however long. Two reps after it make up for that, one does not.
        static let pauseCost = 0.8
        /// Share of a rep's height that makes a peak look like one, and what it costs to pass one over.
        static let tall = 0.7
        static let passedCost = 0.5

        // Telling reps from the movements at either end of a set.

        /// How much the first and last rep must be like their neighbours, on every channel.
        static let leastEndLikeness = 0.45
        /// When reps differ from each other anyway, this share of their usual likeness is enough.
        static let leastEndShare = 0.4
        /// Required likeness of a peak that lies where the model saw no lifting yet, or no more.
        static let outsideLikeness = 0.65
        /// Letting go of the bar or getting off the floor moves the wrist harder than any rep.
        static let mostEndHeight = 2.5
        /// Gap, in typical gaps, after which a last peak is no longer part of the set.
        static let longestEndGap = 2.2
        /// Peaks on the inner side to compare the first and last one with.
        static let neighbours = 7
        /// How far the arm must come back on the outer side of the first and last peak, as a share of the inner side.
        /// Filtering turns the straight arm before and after a set into two more bumps, which only seem to come back.
        static let leastReturn = 0.35
        /// From here on, another rep lies beyond the last peak.
        static let fullReturn = 0.75

        // Telling reps from halves of a rep.

        /// The forearm can swing past the vertical twice in a pull-up or push-up, once on either side. Each half then
        /// looks more like the one before the last than like its neighbour, by at least this much.
        static let leastAlternation = 0.12
        /// How alike every second peak has to be at least.
        static let samePhase = 0.9
        /// Fewer peaks alternate by chance.
        static let leastHalves = 5

        // Reps made with the arm somewhere else, for example down at the side.

        /// Radians between the posture and the usual one.
        static let newPosture = 0.6
        /// The same as a multiple of how far the postures of most reps lie apart.
        static let widerPosture = 2.0

        // Describing the motion around a peak.

        /// Share of a period on either side.
        static let reach = 0.45
        static let points = 11
    }

    let peaks: [MotionSignal.Peak]
    /// How alike neighbouring reps are on all channels, -1...1.
    let consistency: Double
    /// Higher is more trustworthy. Combines consistency with even gaps and heights.
    let quality: Double
    /// How well each rep repeats the one before, 0...1. Unlike the autocorrelation of the whole set, this stays high
    /// when the pace changes from one end of the set to the other.
    let regularity: Double

    static let empty = RepSequence()
    private init() {
        peaks = []
        consistency = 0
        quality = -.infinity
        regularity = 0
    }

    /// The motion around a set of peaks.
    struct Context {
        /// Band-passed channels in comparable units.
        let frames: MotionSignal.Frames
        /// Direction of gravity at each moment.
        let gravity: [SIMD3<Double>]
        /// What the model made of each moment, 0...1. Nil when there is no model.
        let activity: ((Int) -> Double)?
        /// Both arms do the same thing, so reps that alternate are two halves of one. In lunges the legs take turns.
        var isSymmetric = false
    }

    /// One peak per rep, in one direction of `signal`, for several guesses of the pace.
    /// - Parameters:
    ///   - periods: Seconds per rep. Nil lets the peaks speak for themselves.
    ///   - floor: Smallest typical height that counts as a rep, in the unit of the signal.
    ///   - level: The signal as it was before filtering, when it tells where the arm rests.
    /// - Returns: One sequence for each period.
    static func sequences(
        in signal: [Double], periods: [Double?], floor: Double, level: [Double]? = nil, context: Context
    ) -> [RepSequence] {
        let scale = MotionSignal.quantile(signal.map(abs), 0.95)
        let all = MotionSignal.separated(
            MotionSignal.peaks(in: signal, over: signal.indices, prominence: max(scale * 0.2, floor / 2)),
            by: RepCounter.Tuning.shortestRep * MotionSignal.rate
        )
        // Different periods often lead to the same peaks.
        var known: [[MotionSignal.Peak]: RepSequence] = [:]
        return periods.map { period in
            let peaks = choose(from: all, period: period, floor: floor)
            guard !peaks.isEmpty else { return .empty }
            if let sequence = known[peaks] { return sequence }
            let sequence = RepSequence(peaks, among: all, period: period, level: level, context: context)
            known[peaks] = sequence
            return sequence
        }
    }

    /// - Parameters:
    ///   - chosen: Peaks that may be reps. Those that are something else are left out.
    ///   - all: Every peak of the signal.
    private init(
        _ chosen: [MotionSignal.Peak], among all: [MotionSignal.Peak], period: Double?, level: [Double]?,
        context: Context
    ) {
        var peaks = chosen
        let usual = Self.typicalGap(peaks) ?? (period ?? 2) * MotionSignal.rate
        var description = Description(context: context, reach: usual * Tuning.reach)
        peaks = Self.withoutOtherPostures(peaks, description)
        // Some lifters repeat a movement less exactly than others.
        let least = min(Tuning.leastEndLikeness, description.consistency(of: peaks) * Tuning.leastEndShare)
        while peaks.count > 2, Self.isStray(peaks, end: 0, leastLikeness: least, description) { peaks.removeFirst() }
        while peaks.count > 2, Self.isStray(peaks, end: peaks.count - 1, leastLikeness: least, description) {
            peaks.removeLast()
        }
        if let level { peaks = Self.withoutRest(peaks, level) }
        var halves = 0
        if context.isSymmetric, let merged = Self.withoutHalves(peaks, description) {
            halves = peaks.count - merged.count
            peaks = merged
            description = Description(context: context, reach: (Self.typicalGap(peaks) ?? usual) * Tuning.reach)
        }
        guard !peaks.isEmpty else { self = .empty; return }
        self.peaks = peaks
        consistency = description.consistency(of: peaks)
        let gaps = zip(peaks.dropFirst(), peaks).map { Double($0.index - $1.index) }
        // From one gap to the next, so that slowing down does not count as uneven.
        let steps = zip(gaps.dropFirst(), gaps).map { abs($0 - $1) / max($0, $1) }
        regularity = gaps.count < 2 ? 0 : max(0, consistency) * (1 - MotionSignal.mean(steps))
        // Two or three peaks look regular by chance, so short lists carry a penalty that fades as reps add up.
        // Peaks as tall as the reps that were passed over suggest that the period is wrong.
        let height = MotionSignal.quantile(peaks.map(\.height), 0.5) * Tuning.tall
        let span = peaks[0].index ... peaks[peaks.count - 1].index
        let passed = all.filter { span ~= $0.index && $0.height >= height }.count
            - peaks.filter { $0.height >= height }.count - halves
        quality = consistency - Self.spread(gaps) - Self.spread(peaks.map(\.height)) - 1 / Double(peaks.count)
            - Tuning.passedCost * Double(max(0, passed)) / Double(peaks.count)
    }

    // MARK: Choosing peaks

    private static func choose(
        from all: [MotionSignal.Peak], period: Double?, floor: Double
    ) -> [MotionSignal.Peak] {
        let candidates = period.map { MotionSignal.separated(all, by: $0 * 0.45 * MotionSignal.rate) } ?? all
        let typical = MotionSignal.quantile(candidates.map(\.height), 0.5)
        guard typical >= floor else { return [] }
        // Compared with the neighbouring reps, because a lifter who shifts their grip mid-set can halve the height
        // of every rep that follows, and tired reps shrink.
        let strengths = zip(candidates, localHeights(candidates)).map { $0.height / max($1, typical * 0.4) }
        return period.map { steadiest(candidates, strengths: strengths, period: $0 * MotionSignal.rate) }
            ?? zip(candidates, strengths).filter { $1 >= Tuning.leastHeight }.map(\.0)
    }

    /// The chain of peaks that are tall and evenly spaced. The gaps may drift, as they do when a set gets hard.
    private static func steadiest(
        _ peaks: [MotionSignal.Peak], strengths: [Double], period: Double
    ) -> [MotionSignal.Peak] {
        var best: [Double] = []
        var previous: [Int?] = []
        for i in peaks.indices {
            let gain = (min(strengths[i], 1) - Tuning.leastHeight) / (1 - Tuning.leastHeight)
            var total = 0.0
            var link: Int?
            for j in stride(from: i - 1, through: max(0, i - 12), by: -1) {
                let drift = log2(Double(peaks[i].index - peaks[j].index) / period)
                let cost = min(drift > 0 ? Tuning.pauseCost : .infinity, drift * drift * Tuning.tempoCost)
                if best[j] - cost > total { (total, link) = (best[j] - cost, j) }
            }
            best.append(total + gain)
            previous.append(link)
        }
        var chain: [MotionSignal.Peak] = []
        var next = best.indices.max { best[$0] < best[$1] }
        while let i = next {
            chain.append(peaks[i])
            next = previous[i]
        }
        return chain.reversed()
    }

    /// Median height of each peak and up to three neighbours on either side.
    private static func localHeights(_ peaks: [MotionSignal.Peak]) -> [Double] {
        peaks.indices.map { i in
            MotionSignal.quantile(peaks[max(0, i - 3) ... min(peaks.count - 1, i + 3)].map(\.height), 0.5)
        }
    }

    static func typicalGap(_ peaks: [MotionSignal.Peak]) -> Double? {
        guard peaks.count > 1 else { return nil }
        return MotionSignal.quantile(zip(peaks.dropFirst(), peaks).map { Double($0.index - $1.index) }, 0.5)
    }

    /// Standard deviation over mean.
    private static func spread(_ values: [Double]) -> Double {
        let mean = MotionSignal.mean(values)
        guard mean > 0 else { return 0 }
        return MotionSignal.rms(values.map { $0 - mean }) / mean
    }

    // MARK: Leaving out what is not a rep

    /// Drops movements in the middle of a set made with the arm somewhere else, as when a lifter lets the
    /// dumbbells down for a moment.
    private static func withoutOtherPostures(
        _ peaks: [MotionSignal.Peak], _ description: Description
    ) -> [MotionSignal.Peak] {
        guard peaks.count > 4 else { return peaks }
        let postures = peaks.map { description.posture(at: $0.index) }
        let typical = SIMD3<Double>(
            MotionSignal.quantile(postures.map(\.x), 0.5), MotionSignal.quantile(postures.map(\.y), 0.5),
            MotionSignal.quantile(postures.map(\.z), 0.5)
        )
        let distances = postures.map { ($0 - typical).length }
        let limit = max(Tuning.newPosture, MotionSignal.quantile(distances, 0.8) * Tuning.widerPosture)
        return peaks.indices.filter { i in
            guard distances[i] > limit else { return true }
            let others = peaks.indices.filter {
                $0 != i && abs($0 - i) <= Tuning.neighbours / 2 && distances[$0] <= limit
            }
            return description.likeness(of: peaks[i].index, to: others.map { peaks[$0].index })
                >= Tuning.leastEndLikeness
        }.map { peaks[$0] }
    }

    /// Whether the peak at one end of the list is something else than a rep.
    private static func isStray(
        _ peaks: [MotionSignal.Peak], end: Int, leastLikeness: Double, _ description: Description
    ) -> Bool {
        let isFirst = end == 0
        let others = isFirst ? peaks[1...].prefix(Tuning.neighbours) : peaks[..<end].suffix(Tuning.neighbours)
        let peak = peaks[end], next = isFirst ? peaks[1] : peaks[end - 1]
        let height = MotionSignal.quantile(others.map(\.height), 0.5)
        if peak.height < height * Tuning.leastHeight || peak.height > height * Tuning.mostEndHeight { return true }
        if peaks.count > 3, let usual = typicalGap(peaks),
           Double(abs(peak.index - next.index)) > usual * Tuning.longestEndGap { return true }
        let likeness = description.likeness(of: peak.index, to: others.map(\.index))
        let isInside = description.context.activity.map { $0(peak.index) >= 0.5 } ?? true
        return likeness < (isInside ? leastLikeness : Tuning.outsideLikeness)
    }

    /// Seen from the wrong side, a set shows the straight arm between the reps, and also before the first and after
    /// the last. That is one peak more than there are reps.
    private static func withoutRest(_ peaks: [MotionSignal.Peak], _ level: [Double]) -> [MotionSignal.Peak] {
        guard peaks.count > 1 else { return peaks }
        let before = comingBack(peaks, end: 0, level), after = comingBack(peaks, end: peaks.count - 1, level)
        guard min(before, after) < Tuning.leastReturn, max(before, after) < Tuning.fullReturn else { return peaks }
        return before < after ? Array(peaks.dropLast()) : Array(peaks.dropFirst())
    }

    /// One peak per rep, when the peaks are halves of reps. Nil when they are not.
    private static func withoutHalves(
        _ peaks: [MotionSignal.Peak], _ description: Description
    ) -> [MotionSignal.Peak]? {
        guard peaks.count >= Tuning.leastHalves, let half = typicalGap(peaks),
              half * 2 <= RepCounter.Tuning.fixedHandRep.upperBound * MotionSignal.rate else { return nil }
        let samePhase = description.consistency(of: peaks, step: 2)
        guard samePhase >= Tuning.samePhase,
              samePhase - description.consistency(of: peaks) >= Tuning.leastAlternation else { return nil }
        let halves = [0, 1].map { first in stride(from: first, to: peaks.count, by: 2).map { peaks[$0] } }
        if halves[0].count != halves[1].count { return halves[0] }
        let heights = halves.map { MotionSignal.quantile($0.map(\.height), 0.5) }
        return heights[0] >= heights[1] ? halves[0] : halves[1]
    }

    /// How far the arm returns on the outer side of the first or last peak, as a share of the inner side.
    private static func comingBack(_ peaks: [MotionSignal.Peak], end: Int, _ level: [Double]) -> Double {
        let isFirst = end == 0
        let peak = peaks[end].index, next = peaks[isFirst ? 1 : end - 1].index
        let reach = Int((typicalGap(peaks) ?? 0) * 0.75)
        let outside = isFirst ? max(0, peak - reach) ... peak : peak ... min(level.count - 1, peak + reach)
        let inside = min(peak, next) ... max(peak, next)
        guard let outer = level[outside].min(), let inner = level[inside].min() else { return 1 }
        return level[peak] - inner > 1e-6 ? (level[peak] - outer) / (level[peak] - inner) : 1
    }

    /// Describes the motion around a peak on all channels.
    private struct Description {
        let context: Context
        /// Samples on either side of the peak.
        let reach: Double

        /// The motion at a few points before, at and after the peak. Outside the recording the wrist counts as still.
        private func shape(at index: Int) -> [Float] {
            context.frames.values(at: (0 ..< Tuning.points).map { point in
                index + Int(((Double(point) / Double(Tuning.points - 1) * 2 - 1) * reach).rounded())
            })
        }

        /// Gravity around the peak.
        func posture(at index: Int) -> SIMD3<Double> {
            let half = max(1, Int(reach / 3))
            let range = max(0, index - half) ... min(context.gravity.count - 1, index + half)
            return context.gravity[range].reduce(.zero, +) / Double(range.count)
        }

        /// How much the peak looks like most of `others`, -1...1.
        func likeness(of index: Int, to others: [Int]) -> Double {
            guard !others.isEmpty else { return 1 }
            let shapes = shiftedShapes(at: index)
            return MotionSignal.quantile(others.map { Self.bestLikeness(of: shapes, to: shape(at: $0)) }, 0.5)
        }

        /// Median likeness of neighbouring reps, or of those `step` apart.
        func consistency(of peaks: [MotionSignal.Peak], step: Int = 1) -> Double {
            MotionSignal.quantile(zip(peaks.dropFirst(step), peaks).map { peak, previous in
                Self.bestLikeness(of: shiftedShapes(at: peak.index), to: shape(at: previous.index))
            }, 0.5)
        }

        /// The peak can come a little early or late within a rep, so the shapes have to be lined up.
        private func shiftedShapes(at index: Int) -> [[Float]] {
            let step = max(1, Int((reach * 0.15).rounded()))
            return (-2 ... 2).map { shape(at: index + $0 * step) }
        }

        private static func bestLikeness(of shapes: [[Float]], to other: [Float]) -> Double {
            let size = MotionSignal.dot(other, other)
            return shapes.map { shape in
                let scale = (MotionSignal.dot(shape, shape) * size).squareRoot()
                return scale > 1e-12 ? MotionSignal.dot(shape, other) / scale : 0
            }.max() ?? 0
        }
    }

    // MARK: Combining views

    /// Every rep moves both ways, so both directions should give the same count. When one has a single extra
    /// peak, it is a rep the other direction cut off if it resembles the rest, and filter ringing or a weight
    /// being racked if it does not. A larger difference means one direction picked up something else, so the
    /// steadier one is trusted.
    static func better(_ a: RepSequence, _ b: RepSequence) -> RepSequence {
        guard abs(a.peaks.count - b.peaks.count) == 1, min(a.peaks.count, b.peaks.count) > 0 else {
            return a.quality >= b.quality ? a : b
        }
        let (longer, shorter) = a.peaks.count > b.peaks.count ? (a, b) : (b, a)
        guard let first = longer.peaks.first, let last = longer.peaks.last else { return longer }
        let typical = MotionSignal.quantile(longer.peaks.map(\.height), 0.5)
        return min(first.height, last.height) >= typical * 0.65 ? longer : shorter
    }
}
