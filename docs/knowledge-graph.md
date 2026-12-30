# Knowledge graph

`verified_commit` `4d5c73ee1ad4581ede2e87fae6678b4ca51abf69` on `cursor/mlx-3d-runtime-swift-5003` is a label. `scripts/verify_docs.py` does not require it to be an ancestor of `HEAD`. It hashes the cited lines in the working tree. Sibling modules are external and have no line numbers here.

The runtime and example use Shap-E 0.4.0 for batched slab streaming, TripoSR 0.2.0 and FLiTo 0.1.0 (`Package.swift:25-33`, `Examples/Integration/Package.swift:21-29`).

```mermaid
flowchart TD
  subgraph products [This package]
    CLI[MLX3DCLI]
    API[MLX3DRuntime]
    SESSION[MLX3DSession]
    IMG[ImageTensor]
    GRID[VolumeGrid]
    MESH_EXT[TripoSRMeshing]
    MC[MarchingCubesExtractor]
    MESH[Mesh]
    EXP[MeshExport]
  end
  subgraph external [Sibling packages]
    SHAPE[ShapERuntime]
    TRIPO[TripoSRRuntime]
  end
  CLI --> API
  SESSION --> FLITO[FLiToRuntime] --> SPLATS[GaussianSplats]
  API -->|throwaway session| SESSION
  SESSION -->|cached text prompt| SHAPE
  SHAPE -->|positions and faces| MESH
  API --> IMG
  IMG -->|image 1 x side x side x 3| API
  API -->|triplanes unchecked| MESH_EXT
  MESH_EXT --> GRID
  GRID -->|packed xyz| MESH_EXT
  MESH_EXT -->|positions count x 3| TRIPO
  TRIPO -->|density and color| MESH_EXT
  MESH_EXT --> MC
  MC -->|SDF resolution cubed| SHAPE
  MC --> MESH
  API --> EXP
  CLI --> EXP
```

## Where to find things

| Task | Location |
| --- | --- |
| Package pins and products | `Package.swift:1-62` |
| Text-to-mesh options and call | `Sources/MLX3DRuntime/MLX3DRuntime.swift:15-215` |
| Caller-owned loaded-model session | `Sources/MLX3DRuntime/MLX3DSession.swift:2-503` |
| Generation progress event | `Sources/MLX3DRuntime/GenerationProgress.swift#MLX3DGenerationEvent` |
| Shap-E partial array guard | `Sources/MLX3DRuntime/ShapEMeshArrays.swift#ShapEMeshArrays` |
| Model key | `Sources/MLX3DRuntime/MLX3DModelKey.swift:1-92` |
| In-memory load cache | `Sources/MLX3DRuntime/MLX3DModelCache.swift:1-184` |
| Shap-E image options and call | `Sources/MLX3DRuntime/MLX3DRuntime.swift#ShapEImageToMeshOptions` |
| Image decode with top-first scanlines | `Sources/MLX3DRuntime/ImageTensor.swift#ImageTensor` |
| CGImage cutout then TripoSR | `Sources/MLX3DRuntime/MLX3DRuntime.swift#MLX3DRuntime.imageToMesh` |
| Cutout failure policy | `Sources/MLX3DRuntime/MLX3DRuntime.swift#CutoutFailurePolicy` |
| Foreground cutout | `Sources/MLX3DRuntime/ImageBackgroundRemoval.swift:2-242` |
| Shap-E white prep then image generation | `Sources/MLX3DRuntime/MLX3DRuntime.swift#MLX3DRuntime.imageToMeshShapE` |
| Image-to-mesh and image rank check | `Sources/MLX3DRuntime/MLX3DRuntime.swift:217-540` |
| Density grid and batches | `Sources/MLX3DRuntime/TripoSRMeshing.swift#TripoSRMeshing` |
| Sample coordinates and the 512 cap | `Sources/MLX3DRuntime/VolumeGrid.swift#VolumeGrid` |
| Grid rejection and lazy-batch tests | `Tests/MLX3DRuntimeTests/MarchingCubesTests.swift#VolumeGridBatchTests` |
| Loaded-model cache tests | `Tests/MLX3DRuntimeTests/ModelCacheTests.swift:9-273` |
| Marching cubes | `Sources/MLX3DRuntime/MarchingCubesExtractor.swift#MarchingCubesExtractor` |
| Mesh topology | `Sources/MLX3DRuntime/Mesh.swift:5-91` |
| OBJ, PLY, and USDZ | `Sources/MLX3DRuntime/MeshExport.swift:17-741` |
| CLI | `Sources/MLX3DCLI/MLX3DCLI.swift#MLX3DCLI` |
| Example link check | `Examples/Integration/Sources/MLX3DExample/MLX3DExample.swift:1-55` |
| CI | `.github/workflows/ci.yml:16-287` |
| App-hosted USDZ tests | `Examples/ExportHost/ExportHostTests/USDZHostTests.swift#USDZHostTests` |
| Public sibling version pins | `Package.swift:25-33` |
| Ellipsoid test | `Tests/MLX3DRuntimeTests/MarchingCubesTests.swift:51-92` |

## FLiTo Gaussian splats

- `Sources/MLX3DRuntime/GaussianSplats.swift:1-138` implements session and static image generation, progress forwarding, snapshots and binary PLY export.
- `Tests/MLX3DRuntimeTests/GaussianSplatsTests.swift:1-64` covers precision keys, PLY bytes and one-step inference.

## Providers

- Provider contract, descriptors, keys, requests and outputs (`Sources/MLX3DRuntime/MLX3DProvider.swift:1-166`)
- Shap-E, TripoSR and FLiTo adapters for typed session methods (`Sources/MLX3DRuntime/BuiltinProviders.swift:1-89`)
- Session-local discovery, registration and generation (`Sources/MLX3DRuntime/ProviderRegistry.swift:1-144`)
- Provider-independent Gaussian buffer access and construction (`Sources/MLX3DRuntime/GaussianSplatBuffers.swift:1-66`)
- Public provider registration and lifecycle tests (`Tests/MLX3DRuntimeTests/ProviderTests.swift:1-232`)

## Mesh materials

- Vertex channels, PNG slots, UVs, face assignments and validation (`Sources/MLX3DRuntime/MeshPBR.swift:1-196`)
- Stored ZIP32 writer with incremental CRC and aligned payloads (`Sources/MLX3DRuntime/PBRArchive.swift:1-106`)
- USD Preview Surface graphs, primvars and material subsets (`Sources/MLX3DRuntime/PBRUSD.swift:1-206`)
- Channel variation, malformed data, legacy compatibility and archive tests (`Tests/MLX3DRuntimeTests/PBRTests.swift:1-123`)
