import FLiToRuntime
import Foundation
import Testing
@testable import MLX3DRuntime

struct GaussianSplatsTests {
    @Test func precisionIsPartOfModelIdentity() {
        let url = URL(fileURLWithPath: "/tmp/model")
        let key = MLX3DModelKey.flito(modelBundleURL: url)
        #expect(key == .flito(modelBundleURL: url.appendingPathComponent("../model/"), precision: .float32))
        #expect(Set([key, .flito(modelBundleURL: url, precision: .bfloat16),
                     .flito(modelBundleURL: url, precision: .float16)]).count == 3)
    }

    @Test func snapshotExportsBinaryPLY() throws {
        let arrays = try FLiToGaussianArrays(
            xyz: [1, 2, 3], scaling: [1, 1, 1], quaternion: [1, 0, 0, 0],
            opacity: [0.5], rgbSH: [0, 0, 0], shDegree: 0)
        let splats = GaussianSplats(arrays: arrays, occupiedVoxelCount: 1, timingsMs: [:])
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".ply")
        defer { try? FileManager.default.removeItem(at: file) }
        try splats.writePLY(to: file)
        let data = try splats.encodePLYData()
        #expect(data == (try Data(contentsOf: file)))
        let decoded = try GaussianExport.readPLY(from: file)
        #expect(decoded.vertexCount == 1)
        #expect(Array(decoded.floatValues.prefix(3)) == [1, 2, 3])
    }

    @Test(.enabled(if: ["FLITO_BUNDLE", "FLITO_IMAGE"].allSatisfy { ProcessInfo.processInfo.environment[$0] != nil }))
    func realGenerationReusesModelAndForwardsProgress() async throws {
        let env = ProcessInfo.processInfo.environment
        let bundle = URL(fileURLWithPath: try #require(env["FLITO_BUNDLE"]))
        let image = URL(fileURLWithPath: try #require(env["FLITO_IMAGE"]))
        let session = MLX3DSession()
        let key = MLX3DModelKey.flito(modelBundleURL: bundle, precision: .bfloat16)
        try await session.load(key)
        let typedCount = try await session.imageToGaussians(
            imageURL: image, modelBundleURL: bundle,
            options: .init(generation: .init(precision: .bfloat16, fitMode: .aspectFit))
        ).count
        let log = EventLog()
        let provider = MLX3DProviderKey(id: "flito", bundleURL: bundle, precision: .bfloat16)
        let output = try await session.generate(.imageToGaussianSplats(.file(image)), using: provider) {
            log.append($0)
        }
        guard case .gaussianSplats(let result) = output else { Issue.record("Expected splats"); return }
        #expect(await session.loadsStarted(for: .flito) == 1)
        await session.unload(key)
        #expect(result.count > 0)
        #expect(typedCount == result.count)
        #expect(result.occupiedVoxelCount > 0)
        #expect(result.arrays.xyz.count == 3 * result.count)
        #expect(log.events.map(\.phase) == ["conditioning", "sampling", "voxel_decoding", "gaussian_decoding"])
        #expect(log.events.allSatisfy { $0.partialMeshes == nil && $0.step == 1 && $0.totalSteps == 1 })
    }
}

private final class EventLog: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [MLX3DGenerationEvent] = []
    var events: [MLX3DGenerationEvent] { lock.withLock { storage } }
    func append(_ event: MLX3DGenerationEvent) { lock.withLock { storage.append(event) } }
}
