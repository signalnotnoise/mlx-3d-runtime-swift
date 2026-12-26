# Memory and performance

Numbers below are either code defaults or sibling README measurements. This wrapper has no end-to-end timing of its own.

## What this repo sets

The text and image session methods request `.slabStreaming(depth: 8)` for Shap-E previews and final meshes. Multiple variations share spatial queries across eight X cells at a time. Single variations retain full-volume extraction. The CPU or Metal selection still applies. TripoSR and the standalone static image helper are unchanged (`Sources/MLX3DRuntime/MLX3DSession.swift:465`, `Sources/MLX3DRuntime/MLX3DSession.swift:488`).

`ImageToMeshOptions` defaults are grid 128, threshold 25, and `queryBatchSize` 8192 (`Sources/MLX3DRuntime/MLX3DRuntime.swift:146-148`). `TextToMeshOptions` defaults include `queryBatchSize` 65536, `gridSize` 128, and `progressInterval` 0 (`Sources/MLX3DRuntime/MLX3DRuntime.swift:33-38`). `textToMesh` samples one mesh. `textToMeshBatch` takes the row count. Shap-E partial meshes are extracted only when a progress handler is set and `progressInterval` is greater than zero (`Sources/MLX3DRuntime/MLX3DRuntime.swift#TextToMeshOptions.progressInterval`, `Sources/MLX3DRuntime/MLX3DRuntime.swift:463-467`). `ShapEImageToMeshOptions` uses guidance 3, 32 steps, and grid 64 (`Sources/MLX3DRuntime/MLX3DRuntime.swift:85-87`), with query batch 4096 on macOS and 1024 elsewhere (`Sources/MLX3DRuntime/MLX3DRuntime.swift#ShapEImageToMeshOptions.defaultQueryBatchSize`). Both options carry `maximumGridSize`, which cannot exceed 512 (`Sources/MLX3DRuntime/VolumeGrid.swift:9-23`).

Density queries build only the current batch of positions (`Sources/MLX3DRuntime/TripoSRMeshing.swift:68-78`) and still store the full density field, because marching cubes needs every sample (`Sources/MLX3DRuntime/TripoSRMeshing.swift:64-67`). Color queries loop mesh vertices (`Sources/MLX3DRuntime/TripoSRMeshing.swift:109-116`). Each chunk is `eval`'d before the next one.

A search of `Sources/` finds no `Memory.cacheLimit` and no `Device.setDefault` on the library or CLI path. Tests set `Device(.cpu)` (`Tests/MLX3DRuntimeTests/MarchingCubesTests.swift#MarchingCubesTests.init`, `Tests/MLX3DRuntimeTests/ImageTensorTests.swift#ImageTensorTests.init`, `Tests/MLX3DRuntimeTests/RuntimeContractTests.swift:48`).

`MLX3DSession` keeps loaded Shap-E and TripoSR objects in process memory until the caller `unload`s or `evict`s them (`Sources/MLX3DRuntime/MLX3DSession.swift:63-114`). There is no global cache. `MLX3DRuntime.textToMesh` allocates a session for that call and drops it (`Sources/MLX3DRuntime/MLX3DRuntime.swift:189-214`). The static image methods construct a new `TripoSRModel` per call (`Sources/MLX3DRuntime/MLX3DRuntime.swift#MLX3DRuntime.makeTripoSRModel`). The session does not write a weight cache to disk.

This package has not been timed on device. There is no measured wall clock, resident set, or `Memory.peakMemory` for `textToMesh` or `imageToMesh` in this repo.

## Sibling measurements (not this binary)

Recorded in public `triposr-mlx-swift` at `51994056febf3be5ed726e89de169037a2fbf6a6`, a harness outside that package, on an Apple M3 Max:

- `TripoSRCLI` smoke with `Memory.cacheLimit` 512 MiB: 0.75 seconds real, maximum resident set size 1,733,754,880 bytes, peak memory footprint 2,231,355,360 bytes. Printed triplanes `[1, 3, 64, 64, 40]`.
- Chair run phase table: density query of a 128³ grid in batches of 8192 took 2.375 seconds; marching cubes 0.058 seconds; vertex colors 0.016 seconds. The same section says marching cubes ran outside that package.
- That process: 5.26 seconds real, maximum resident set size 1,773,879,296 bytes, peak memory footprint 3,503,343,872 bytes, MLX `Memory.peakMemory` 2,629,506,977 bytes.

Recorded in public `shap-e-mlx-swift` at `d7b6b7aa88d11e265799fc81e5fea1b734571d2b`, a sibling CLI run on an Apple M3 Max: 39.42 seconds real, peak memory footprint 5,489,169,280 bytes, maximum resident set size 5,856,296,960 bytes, 9,882 vertices, 19,684 faces, closed, 0 boundary edges. Metal marching cubes 0.052 seconds. CPU marching cubes 0.816 seconds. That is not a run of `MLX3DCLI`.

The ellipsoid unit test in this repo uses a 32³ synthetic field and checks closure (`Tests/MLX3DRuntimeTests/MarchingCubesTests.swift#MarchingCubesTests.ellipsoidIsClosedWithNoBoundaryEdges`). It does not record time or memory.

## FLiTo sessions

Each bundle and precision pair holds a separate model. Unload the corresponding key to release it. Fit mode varies per request. The model actor snapshots the MLX output into CPU float arrays before returning. Keeping a result retains these arrays even after unload. Encoding PLY into Data allocates another buffer.

## Provider memory ownership

Built-in adapters hold the session only during dispatch. Each custom registration owns a cache using the same load coalescing and invalidation rules. Unloading removes cached weights and retains the factory. Avoid capturing the session strongly in a factory. The `GaussianSplatBuffers` view shares Swift array storage with the snapshot through copy-on-write. Descriptor estimates are informational. No automatic eviction budget is applied.

Custom cache identity includes standardized bundle and vocabulary paths, ordered auxiliary file paths, precision and provider ID. An alternate spelling with a trailing slash addresses the same entry. Use distinct descriptor IDs for separately configured loaders. Provider callers see `MLX3DProviderError.unloaded` for interrupted loads, including those shared with typed calls.

## Material export memory

The PBR value types are Sendable. Swift arrays and Data use copy-on-write. RGB uses the existing vertex buffer. Each new scalar costs four bytes per vertex and optional face assignments cost four bytes per triangle. Avoid copying a mesh and then mutating its large arrays.

The PBR USDZ writer streams uncompressed USDA in roughly 256 KiB chunks, computes incremental CRCs and patches local ZIP headers on disk. It reads signed indices and rotates coordinates directly without a second geometry buffer. Multiple materials allocate temporary Int32 face lists. Distinct non-unit vertex factors can add full primvar arrays to the file. Large texture sets and material graphs also add overhead. Provide space for the temporary archive beside the destination. ZIP32 packages must stay below 4 GiB. Oversized output throws without replacing the original. No automatic decimation or texture baking occurs.
