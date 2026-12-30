# Build, CI, and testing

## Commands

Do not use `swift build` or `swift test`. Metal's `default.metallib` comes from an Xcode build. See [AGENTS.md](../../AGENTS.md).

CI runs on `macos-26` (`.github/workflows/ci.yml:18`) and selects `Xcode_26.6` when that app is present (`.github/workflows/ci.yml:26-31`). It installs the Metal toolchain if `xcodebuild -showComponent MetalToolchain` fails (`.github/workflows/ci.yml:40-47`).

The job deletes the SwiftPM and DerivedData caches, then runs `xcodebuild -resolvePackageDependencies` into an empty directory (`.github/workflows/ci.yml:49-97`). It refuses to continue if `git url.insteadOf` is set, and it checks that flito-mlx-swift, `shap-e-mlx-swift`, `triposr-mlx-swift`, and `mlx-swift` resolved from their GitHub URLs, with minimum versions of 0.1.0, `0.4.0`, `0.2.0`, and `0.33.1` respectively. `Package.swift` lists those URLs (`Package.swift:24-33`).

Test command in CI (`.github/workflows/ci.yml:105-113`):

```bash
xcodebuild test \
  -scheme MLX3DRuntime-Package \
  -destination 'platform=macOS' \
  -skipPackagePluginValidation \
  -skipMacroValidation \
  -parallel-testing-enabled NO \
  CODE_SIGNING_ALLOWED=NO
```

The example resolves into a second empty checkout directory, requires the same sibling minimum versions, and then builds (`.github/workflows/ci.yml:115-149`), from `Examples/Integration`:

```bash
xcodebuild build \
  -scheme MLX3DExample \
  -destination 'platform=macOS' \
  -skipPackagePluginValidation \
  -skipMacroValidation \
  CODE_SIGNING_ALLOWED=NO
```

`MLX3DRuntimeTests` depends on target `MLX3DCLI` (`Package.swift:50-59`), so the test scheme builds the CLI. A direct CLI build uses `-scheme MLX3DCLI` as in [AGENTS.md](../../AGENTS.md). That scheme name was not a separate CI step in `.github/workflows/ci.yml`.

`scripts/verify_docs.py` checks doc anchors. CI runs it after the example build.

A second job, `ios-simulator`, runs on the same `macos-26` runner (`.github/workflows/ci.yml:170`). It resolves from GitHub into an empty cache, picks an available iPhone simulator, and runs `xcodebuild test -destination 'platform=iOS Simulator,...'` (`.github/workflows/ci.yml:244-256`) for `uiImageOrientationMapsToCGImagePropertyOrientation`, `uiImageRemoveBackgroundNormalizesEveryOrientation`, `sessionUIImageCutoutPathFeedsUprightPixels`, and `sessionUIImageSkippedAndFallbackPathsFeedUprightPixels`. The rest of the package suite stays on the macOS job because MLX startup crashes the iOS simulator test runner. The macOS job does not compile UIKit.

Model I/O does not export the `usdz` extension, in the SwiftPM `xctest` process or in an app host. The package tests still check that `writeUSDZ` produces a 64-byte-aligned zip. Reading that file back through Model I/O and RealityKit runs in `ExportHost` (`Examples/ExportHost/ExportHostTests/USDZHostTests.swift#USDZHostTests`). The macOS host command is `.github/workflows/ci.yml:151-164`. The iOS Simulator host command is `.github/workflows/ci.yml:277-287`. `MLX3DCLI` does not write USDZ.

## What the tests cover

| Suite | File | Covers |
| --- | --- | --- |
| `MeshTests` | `Tests/MLX3DRuntimeTests/MeshTests.swift#MeshTests` | Open triangle, closed tetrahedron, degenerate face |
| `MeshExportTests` | `Tests/MLX3DRuntimeTests/MeshExportTests.swift#MeshExportTests` | OBJ+MTL, PLY, Y-up, and a 64-byte-aligned USDZ zip. Model I/O round-trip stays in ExportHost |
| `USDZHostTests` | `Examples/ExportHost/ExportHostTests/USDZHostTests.swift#USDZHostTests` | App-hosted USDZ round-trip, per-vertex color, Y-up winding, and RealityKit load when available |
| `MarchingCubesTests` | `Tests/MLX3DRuntimeTests/MarchingCubesTests.swift#MarchingCubesTests` | Grid corners, empty fields, closed ellipsoid at resolution 32 (`Tests/MLX3DRuntimeTests/MarchingCubesTests.swift#MarchingCubesTests.ellipsoid`) |
| `VolumeGridBatchTests` | `Tests/MLX3DRuntimeTests/MarchingCubesTests.swift#VolumeGridBatchTests` | Rejects grids outside 2...512 before weight load, and checks lazy batches match the full point list |
| `ImageTensorTests` | `Tests/MLX3DRuntimeTests/ImageTensorTests.swift#ImageTensorTests` | Missing file, top and bottom row order for PNG and CGImage, opaque red, transparent pixel over 0.5, aspect-fit versus stretch |
| `GenerationProgressTests` | `Tests/MLX3DRuntimeTests/GenerationProgressTests.swift#GenerationProgressTests` | Defaults, a missing bundle or weights file does not call progress, events stay in order, a nil handler builds no Shap-E callback, and an empty, wrong-rank, or non-contiguous Shap-E partial does not crash |
| `CLIExitTests` | `Tests/MLX3DRuntimeTests/CLIExitTests.swift#CLIExitTests` | Nonzero exits, including `--grid-size 9999`; locates `MLX3DCLI` via `dladdr` (`Tests/MLX3DRuntimeTests/CLIExitTests.swift#builtExecutable`). macOS only; `Process` is unavailable on iOS. |
| `RuntimeContractTests` | `Tests/MLX3DRuntimeTests/RuntimeContractTests.swift#RuntimeContractTests` | Missing weights, missing bundle, short field |
| `ModelCacheTests` | `Tests/MLX3DRuntimeTests/ModelCacheTests.swift#ModelCacheTests` | Fake loaders: reuse, single-flight load, failed load is retried, `unload` does not republish an in-flight model |
| `SessionLoadTests` | `Tests/MLX3DRuntimeTests/ModelCacheTests.swift:235-273` | Missing bundle and weights throw on `MLX3DSession.load` and are not kept as a successful load |
| `PublishedWeightTests` | `Tests/MLX3DRuntimeTests/RuntimeContractTests.swift#PublishedWeightTests` | Skipped unless weights or a Shap-E bundle are present |
| `SessionImageCacheTests` | `Tests/MLX3DRuntimeTests/ModelCacheTests.swift#SessionImageCacheTests` | Session image paths: missing Shap-E bundle, strict and fallback cutout policy, and a second call reuses the loaded slot |
| `ImageBackgroundRemovalTests` | `Tests/MLX3DRuntimeTests/ImageBackgroundRemovalTests.swift#ImageBackgroundRemovalTests` | Mask bounds, square canvas ratio 0.85, TripoSR skip flag, strict versus fallback cutout policy, Shap-E white-prep skip, a macOS Vision cutout when one is produced, the eight UIImage orientations on iOS, and the session UIImage orientation mapping |

`PublishedWeightTests` only calls `loadWeights` or `ShapERuntime` init. It does not generate a mesh (`Tests/MLX3DRuntimeTests/RuntimeContractTests.swift:47-64`).

The green macOS run on commit `4d5c73ee1ad4581ede2e87fae6678b4ca51abf69` passed these suites and skipped the two weight tests. That run URL is `https://github.com/signalnotnoise/mlx-3d-runtime-swift/actions/runs/45852915411`.

## FLiTo tests

The package suite checks precision keys and PLY export. Set `TEST_RUNNER_FLITO_BUNDLE` to the one-step bundle directory and `TEST_RUNNER_FLITO_IMAGE` to a foreground image for the bfloat16 inference, cache reuse and progress test in `Tests/MLX3DRuntimeTests/GaussianSplatsTests.swift#GaussianSplatsTests`.

## Provider tests

`Tests/MLX3DRuntimeTests/ProviderTests.swift#ProviderTests` imports the public library to exercise discovery, registration, validation, lifecycle, progress and custom splat output. Cache tests cover typed and provider reuse with fake Shap-E and TripoSR loaders and late completion after unload. The optional real FLiTo test preloads through the typed key and compares the typed aspect-fit URL call with provider generation. The integration example prints available operations without loading weights.

## PBR verification

`Tests/MLX3DRuntimeTests/PBRTests.swift#PBRTests` exercises spatially varying values, copy semantics, malformed data, multiple archive chunks, texture channel selection, UV seams, face assignments and legacy exports. The ExportHost fixture imports PBR packages, calls Model I/O loadTextures and checks the embedded base texture size. RealityKit model loading runs when Metal and the required OS are available. Import tests do not compare rendered pixels.

Run the built MLX3DExample with `--pbr-demo /tmp/materials`. Inspect vertex.usdz and texture.usdz with `usdcat`, `usdchecker`, `usdchecker --arkit` and `unzip -t`. The synthetic texture exercises channel routing without model inference.
