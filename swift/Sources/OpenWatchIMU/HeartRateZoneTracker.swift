import Foundation

/// Adds up the time spent in each heart rate zone from live readings.
public struct HeartRateZoneTracker: Hashable, Sendable {
    /// The watch reports every five seconds or so while a workout runs. After a longer gap it had lost contact
    /// with the skin, and the time cannot be credited to a zone.
    static let longestGap = 20.0

    public var config: HeartRateZoneConfig
    /// Zone 1...5 to seconds, in the form `WorkoutSnapshot.heartRateZoneSeconds` uses.
    public private(set) var secondsByZone: [Int: Double] = [:]
    public private(set) var currentZone: Int?
    private var lastReading: Date?

    public init(config: HeartRateZoneConfig) {
        self.config = config
    }

    /// The time since the previous reading goes to the zone that reading was in.
    public mutating func record(heartRate: Double, at date: Date) {
        guard heartRate.isFinite, heartRate > 0 else { return }
        creditTime(until: date)
        currentZone = config.zone(forHeartRate: heartRate)
        lastReading = max(date, lastReading ?? date)
    }

    /// Stops counting until the next reading.
    public mutating func pause(at date: Date) {
        creditTime(until: date)
        lastReading = nil
    }

    private mutating func creditTime(until date: Date) {
        guard let zone = currentZone, let lastReading else { return }
        let elapsed = date.timeIntervalSince(lastReading)
        if elapsed > 0, elapsed <= Self.longestGap { secondsByZone[zone, default: 0] += elapsed }
    }
}
