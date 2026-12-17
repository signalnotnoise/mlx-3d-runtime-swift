// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "MLX3DRuntime",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
        .visionOS(.v1),
    ],
    products: [
        .library(
            name: "MLX3DRuntime",
            targets: ["MLX3DRuntime"]
        ),
        .executable(
            name: "MLX3DCLI",
            targets: ["MLX3DCLI"]
        ),
    ],
    dependencies: [
        // Keep one MLX version across the runtime and all three model packages.
        // Limit updates to the tested 0.33 series.
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.33.1"..<"0.34.0"),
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
        .target(
            name: "MLX3DRuntime",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "ShapERuntime", package: "shap-e-mlx-swift"),
                .product(name: "TripoSRRuntime", package: "triposr-mlx-swift"),
                .product(name: "FLiToRuntime", package: "flito-mlx-swift"),
            ]
        ),
        .executableTarget(
            name: "MLX3DCLI",
            dependencies: ["MLX3DRuntime"]
        ),
        .testTarget(
            name: "MLX3DRuntimeTests",
            dependencies: [
                "MLX3DRuntime",
                "MLX3DCLI",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "ShapERuntime", package: "shap-e-mlx-swift"),
                .product(name: "TripoSRRuntime", package: "triposr-mlx-swift"),
                .product(name: "FLiToRuntime", package: "flito-mlx-swift"),
            ]
        ),
    ]
)
