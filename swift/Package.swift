// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "OpenWatchIMU",
    platforms: [.iOS(.v18), .watchOS(.v10), .macOS(.v15)],
    products: [
        .library(name: "OpenWatchIMU", targets: ["OpenWatchIMU"]),
        .executable(name: "KinetixReplay", targets: ["KinetixReplay"]),
    ],
    targets: [
        .target(
            name: "OpenWatchIMU"
        ),
        .executableTarget(
            name: "KinetixReplay",
            dependencies: ["OpenWatchIMU"]
        ),
        .testTarget(
            name: "OpenWatchIMUTests",
            dependencies: ["OpenWatchIMU"]
        ),
    ],
    swiftLanguageModes: [.v6]
)
