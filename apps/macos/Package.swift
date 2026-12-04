// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "EurekaMenuBar",
    platforms: [.macOS(.v13)],
    products: [
        .executable(name: "EurekaMenuBar", targets: ["EurekaMenuBar"]),
    ],
    targets: [
        .executableTarget(
            name: "EurekaMenuBar",
            path: "Sources/EurekaMenuBar"
        ),
    ]
)
