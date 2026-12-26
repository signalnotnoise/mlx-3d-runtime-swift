# AGENTS.md

Router for `mlx-3d-runtime-swift`. Read `docs/knowledge-graph.json` before a broad search.

## Identity

Products: library `MLX3DRuntime`, executable `MLX3DCLI`, and the separate example package `Examples/Integration` (`MLX3DExample`).

Platforms in `Package.swift:6-9`: macOS 14, iOS 17, visionOS 1. Only the macOS `xcodebuild` path has been run. iOS and visionOS are declared and have not been run.

`swift-tools-version: 6.3`. `mlx-swift` is `"0.33.1"..<"0.34.0"` (`Package.swift:24`).

Public entry points:

- Optional mesh materials live in `Sources/MLX3DRuntime/MeshPBR.swift#MeshPBR`. Validate with `Sources/MLX3DRuntime/MeshPBR.swift#Mesh.validatePBR`. PBR USDZ uses `Sources/MLX3DRuntime/PBRUSD.swift#PBRUSD`; legacy RGB export is unchanged.

- Provider discovery and lifecycle are session-local. See `Sources/MLX3DRuntime/ProviderRegistry.swift#MLX3DSession.availableProviders`, `Sources/MLX3DRuntime/ProviderRegistry.swift#MLX3DSession.register` and `Sources/MLX3DRuntime/ProviderRegistry.swift#MLX3DSession.generate`. Use `MLX3DProviderKey` with `load(provider:)`, `unload(provider:)` and `evict(provider:)`. Built-ins share the typed caches. Custom providers can implement `MLX3DLoadableProvider` or register a factory. Requests and outputs live in `Sources/MLX3DRuntime/MLX3DProvider.swift#MLX3DRequest` and `Sources/MLX3DRuntime/MLX3DProvider.swift#MLX3DOutput`.

- `MLX3DSession` at `Sources/MLX3DRuntime/MLX3DSession.swift#MLX3DSession`. The caller creates and holds it. Loaded Shap-E, FLiTo and TripoSR models stay in that session until `unload` or `evict`.
- `textToMesh(prompt:modelBundleURL:bpeVocabularyURL:options:progress:) async throws -> Mesh` at `Sources/MLX3DRuntime/MLX3DRuntime.swift#MLX3DRuntime.textToMesh`. Builds a throwaway `MLX3DSession`, so a second static call loads again. The session method checks the grid first (`Sources/MLX3DRuntime/MLX3DSession.swift:163-164`), then reuses the cached `ShapERuntime` and samples one mesh. `textToMeshBatch(prompt:modelBundleURL:bpeVocabularyURL:batchSize:options:progress:) async throws -> [Mesh]` at `Sources/MLX3DRuntime/MLX3DRuntime.swift#MLX3DRuntime.textToMeshBatch` takes the batch count. `useMetalMarchingCubes` defaults to false. `progressInterval` defaults to 0, which reports steps and does not extract partial meshes.
- `imageToMeshShapE(cgImage:modelBundleURL:bpeVocabularyURL:options:progress:) async throws -> [Mesh]` at `Sources/MLX3DRuntime/MLX3DRuntime.swift#MLX3DRuntime.imageToMeshShapE`. Shap-E image generation only. Default `applyWhiteBackgroundRemoval` runs `removeBackground` (`Sources/MLX3DRuntime/MLX3DRuntime.swift:312-318`). This method is not used by TripoSR. The static entry constructs a new runtime on every call. `MLX3DSession.imageToMeshShapE` (`Sources/MLX3DRuntime/MLX3DSession.swift#MLX3DSession.imageToMeshShapE`) uses the same white prep and the cached runtime. A nil `progress` is passed through as a nil Shap-E callback (`Sources/MLX3DRuntime/MLX3DRuntime.swift#MLX3DRuntime.shapEProgress`).
- `imageToMesh(imageURL:weightsURL:options:progress:) throws -> Mesh` at `Sources/MLX3DRuntime/MLX3DRuntime.swift#MLX3DRuntime.imageToMesh`. Grid size is checked before weights load (`Sources/MLX3DRuntime/MLX3DRuntime.swift:233-234`). Decodes a file to `[1, side, side, 3]` float RGB (`Sources/MLX3DRuntime/ImageTensor.swift#ImageTensor.rgb`). Does not run a cutout. `resizeMode` defaults to aspect-fit.
- `imageToMesh(cgImage:weightsURL:options:progress:) async throws -> Mesh` at `Sources/MLX3DRuntime/MLX3DRuntime.swift#MLX3DRuntime.imageToMesh`. Default `applyForegroundCutout` runs `foregroundCutout` at ratio 0.85 (`Sources/MLX3DRuntime/MLX3DRuntime.swift:262-278`), then gray compositing. `cutoutFailurePolicy` defaults to `.strict` (`Sources/MLX3DRuntime/MLX3DRuntime.swift:157-157`). `MLX3DSession.imageToMesh(cgImage:)` (`Sources/MLX3DRuntime/MLX3DSession.swift#MLX3DSession.imageToMesh`) does the same cutout, then uses the cached TripoSR model.
- `imageToMesh(image:weightsURL:options:progress:) throws -> Mesh` at `Sources/MLX3DRuntime/MLX3DRuntime.swift#MLX3DRuntime.imageToMesh`. `image` is `[height, width, 3]` or `[1, height, width, 3]` (`Sources/MLX3DRuntime/MLX3DRuntime.swift#MLX3DRuntime.batchedImage`). This overload does not resize or cut out. It loads a new `TripoSRModel` on every call.
- Session file and tensor `imageToMesh` overloads at `Sources/MLX3DRuntime/MLX3DSession.swift#MLX3DSession.imageToMesh` and `Sources/MLX3DRuntime/MLX3DSession.swift:379-388` reuse the loaded TripoSR model. They do not run a cutout. On UIKit, `imageToMesh(uiImage:)` renders an upright bitmap with the explicit orientation switch before the cutout (`Sources/MLX3DRuntime/MLX3DSession.swift:220-272`).
- `MLX3DGenerationEvent` at `Sources/MLX3DRuntime/GenerationProgress.swift#MLX3DGenerationEvent` is the forwarded phase, step, total, and optional Shap-E partial meshes. TripoSR emits `encoding`, `volume`, `meshing`, and `colors` with nil partials (`Sources/MLX3DRuntime/MLX3DRuntime.swift#MLX3DRuntime.renderTripoSR`, `Sources/MLX3DRuntime/TripoSRMeshing.swift:33-50`).

`Mesh` packs positions as `x,y,z`, faces as triangle indices, and optional vertex colors as `r,g,b` (`Sources/MLX3DRuntime/Mesh.swift:5-11`). Export keeps those coordinates unless `upAxis` is `.yUp` (`Sources/MLX3DRuntime/MeshExport.swift#MeshExportUpAxis`, `Sources/MLX3DRuntime/MeshExport.swift#MeshExport.applying`). Default OBJ is OBJ+MTL (`Sources/MLX3DRuntime/MeshExport.swift:84-111`). USDZ keeps per-vertex RGB (`Sources/MLX3DRuntime/MeshExport.swift#MeshExport.makeMDLAsset`). The CLI does not write USDZ. `canExportFileExtension("usdz")` is false, so the file is a 64-byte-aligned zip of a USD layer (`Sources/MLX3DRuntime/MeshExport.swift#USDZArchive`). CI reads it back in `Examples/ExportHost/ExportHostTests/USDZHostTests.swift#USDZHostTests`.

TripoSR image defaults live on `ImageToMeshOptions` (`Sources/MLX3DRuntime/MLX3DRuntime.swift:145-158`): grid 128, threshold 25, query batch 8192, `radius` nil (then `model.renderer.radius`), image side 512, background 0.5, `maximumGridSize` 512, CPU marching cubes, aspect-fit resize, foreground cutout on, ratio 0.85, `cutoutFailurePolicy` `.strict`. Callers can override `gridSize`. Shap-E image defaults live on `ShapEImageToMeshOptions` (`Sources/MLX3DRuntime/MLX3DRuntime.swift:83-95`): guidance 3, 32 steps, grid 64, seed 0, Metal marching cubes on, `progressInterval` 0, white-background removal on. The hard cap is `VolumeGrid.maximumResolution` (`Sources/MLX3DRuntime/VolumeGrid.swift#VolumeGrid.maximumResolution`). Density positions are built one batch at a time (`Sources/MLX3DRuntime/TripoSRMeshing.swift:72-77`). The numeric renderer radius is not hardcoded in this repo.

## Out of scope

- Model internals of Shap-E and TripoSR. Those symbols are external. They live in `shap-e-mlx-swift` and `triposr-mlx-swift`.
- Training, fine-tuning, and Python parity or weight-conversion scripts.
- iOS and visionOS execution. The platforms are declared only.
- Downloads, on-disk weight locations, and preload or unload policy. `MLX3DSession` only exposes `load`, `unload`, and `evict`. The caller decides when to use them.

## Documentation index

- [docs/engineering_standards.md](docs/engineering_standards.md)
- [docs/knowledge-graph.json](docs/knowledge-graph.json) — read this before a broad grep
- [docs/knowledge-graph.md](docs/knowledge-graph.md)
- [docs/wiki/01-Architecture-and-Dataflow.md](docs/wiki/01-Architecture-and-Dataflow.md)
- [docs/wiki/02-Dependencies-and-Weights.md](docs/wiki/02-Dependencies-and-Weights.md)
- [docs/wiki/03-Build-CI-and-Testing.md](docs/wiki/03-Build-CI-and-Testing.md)
- [docs/wiki/04-Memory-and-Performance.md](docs/wiki/04-Memory-and-Performance.md)

## Build and test

Do not use `swift build` or `swift test`. `mlx-swift` needs Xcode to compile Metal shaders and bundle `default.metallib`, including when a test sets the MLX device to CPU.

From the repo root:

```bash
xcodebuild build \
  -scheme MLX3DCLI \
  -destination 'platform=macOS' \
  -skipPackagePluginValidation \
  CODE_SIGNING_ALLOWED=NO

xcodebuild test \
  -scheme MLX3DRuntime-Package \
  -destination 'platform=macOS' \
  -skipPackagePluginValidation \
  -parallel-testing-enabled NO \
  CODE_SIGNING_ALLOWED=NO
```

CI also passes `-skipMacroValidation` (`.github/workflows/ci.yml:105-113`). The test target depends on `MLX3DCLI` (`Package.swift:50-59`), so `MLX3DRuntime-Package` builds the CLI. Optional weight tests read `TRIPOSR_WEIGHTS_PATH` and `SHAP_E_BUNDLE`, and also the `TEST_RUNNER_` prefixed copies (`Tests/MLX3DRuntimeTests/RuntimeContractTests.swift#environmentValue`). Prefix those variables with `TEST_RUNNER_` when invoking `xcodebuild`.

Example package (directory name of this checkout must be `mlx-3d-runtime-swift`):

```bash
cd Examples/Integration
xcodebuild build \
  -scheme MLX3DExample \
  -destination 'platform=macOS' \
  -skipPackagePluginValidation \
  CODE_SIGNING_ALLOWED=NO
```

CI resolves Shap-E (minimum `0.4.0`), FLiTo (minimum `0.1.0`) and TripoSR (minimum `0.2.0`) from GitHub after deleting the SwiftPM cache (`.github/workflows/ci.yml:49-97`). There is no `Vendor/` mirror.

## Zero-drift

A commit that adds, moves, renames, or changes files, public APIs, or `Package.swift` constraints updates `docs/knowledge-graph.json`, `docs/knowledge-graph.md`, and the affected `docs/wiki/*.md` in the same commit. `scripts/verify_docs.py` checks line-range hashes and Swift symbol citations (a source path, then `#`, then a type or member name). Run it before tagging. If code moved, `python3 scripts/verify_docs.py --fix` retargets line ranges when the hashed text still exists uniquely in the same file. `metadata.verified_commit` is a label only. It does not have to be an ancestor of `HEAD`.
