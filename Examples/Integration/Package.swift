// swift-tools-version: 6.3
import PackageDescription

// Consumer package. It depends on mlx-3d-runtime-swift by relative path and
// imports ShapERuntime, FLiToRuntime and TripoSRRuntime in the same target. Clone this
// repository as `mlx-3d-runtime-swift` (the default git clone directory) so
// the path package identity matches the product references below.

let package = Package(
    name: "MLX3DExample",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
        .visionOS(.v1),
    ],
    products: [
        .executable(name: "MLX3DExample", targets: ["MLX3DExample"]),
    ],
    dependencies: [
        .package(path: "../.."),
        .package(
            url: "https://github.com/signalnotnoise/shap-e-mlx-swift.git",
            from: "0.4.0"
        ),
        .package(
            url: "https://github.com/signalnotnoise/triposr-mlx-swift.git",
            from: "0.2.0"
        ),
        .package(url: "https://github.com/signalnotnoise/flito-mlx-swift.git", from: "0.1.0"),
    ],
    targets: [
        .executableTarget(
            name: "MLX3DExample",
            dependencies: [
                .product(name: "MLX3DRuntime", package: "mlx-3d-runtime-swift"),
                .product(name: "ShapERuntime", package: "shap-e-mlx-swift"),
                .product(name: "TripoSRRuntime", package: "triposr-mlx-swift"),
                .product(name: "FLiToRuntime", package: "flito-mlx-swift"),
            ]
        ),
    ]
)
