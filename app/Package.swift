// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "SecondListen",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "SecondListen",
            path: "Sources/SecondListen",
            swiftSettings: [.swiftLanguageMode(.v5)],
            linkerSettings: [.linkedFramework("Carbon"), .linkedFramework("AVFoundation"), .linkedFramework("AppKit")]
        )
    ]
)
