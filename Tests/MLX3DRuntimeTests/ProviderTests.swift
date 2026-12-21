import Foundation
import Testing
import MLX3DRuntime

private actor Counter {
    private(set) var value = 0
    func next() -> Int { value += 1; return value }
}

struct SampleProvider: MLX3DLoadableProvider {
    static let descriptor = MLX3DProviderDescriptor(
        id: "example.test", displayName: "Sample", capabilities: [.textToMesh, .textToGaussianSplats])
    let number: Int

    static func load(from key: MLX3DProviderKey) async throws -> Self { Self(number: 1) }

    func generate(_ request: MLX3DRequest, progress: MLX3DProgressHandler?) async throws -> MLX3DOutput {
        progress?(.init(phase: "sample", step: 1, totalSteps: 1))
        if case .textToGaussianSplats = request {
            return .gaussianSplats(try GaussianSplats(buffers: .init(
                positions: [1, 2, 3], scales: [1, 1, 1], rotations: [1, 0, 0, 0],
                opacity: [1], sphericalHarmonics: [0, 0, 0], shDegree: 0)))
        }
        if case .textToMesh("wrong", _, _) = request { return .meshes([]) }
        return .meshes([Mesh(positions: [Float(number), 0, 0], faces: [])])
    }
}

struct ProviderTests {
    private let url = URL(fileURLWithPath: "/tmp/provider-test")
    private var key: MLX3DProviderKey { .init(id: SampleProvider.descriptor.id, bundleURL: url) }

    @Test func discoveryAndRegistrationAreSessionLocal() async throws {
        let session = MLX3DSession()
        let initial = await session.availableProviders
        #expect(initial.map(\.id) == ["shap-e", "triposr", "flito"])
        #expect(initial[0].capabilities == [.textToMesh, .imageToMesh])
        #expect(initial[0].supportsBatching && initial[0].supportsPartialResults)
        #expect(initial[1].capabilities == [.imageToMesh])
        #expect(initial[2].capabilities == [.imageToGaussianSplats])
        try await session.register(SampleProvider.self)
        #expect(await session.availableProviders == initial + [SampleProvider.descriptor])
        #expect(await MLX3DSession().availableProviders == initial)
        await #expect(throws: MLX3DProviderError.duplicateProvider(key.id)) {
            try await session.register(SampleProvider.self)
        }
        await #expect(throws: MLX3DProviderError.unknownProvider(key.id)) {
            try await MLX3DSession().load(provider: key)
        }
    }

    @Test func validationsPrecedeLoad() async throws {
        let session = MLX3DSession()
        let counter = Counter()
        try await session.register(SampleProvider.self) { _ in SampleProvider(number: await counter.next()) }
        await #expect(throws: MLX3DProviderError.unsupportedRequest(key.id, .imageToMesh)) {
            try await session.generate(.imageToMesh(.file(url)), using: key)
        }
        await #expect(throws: MLX3DProviderError.incompatibleOptions(key.id)) {
            try await session.generate(.textToMesh("x", batchSize: 2), using: key)
        }
        #expect(await counter.value == 0)
        await #expect(throws: MLX3DProviderError.invalidOutput(key.id)) {
            try await session.generate(.textToMesh("wrong"), using: key)
        }
        await #expect(throws: MLX3DProviderError.unsupportedRequest("flito", .textToMesh)) {
            try await session.generate(.textToMesh("x"), using: .init(id: "flito", bundleURL: url))
        }
        await #expect(throws: MLX3DProviderError.incompatibleOptions("triposr")) {
            try await session.generate(.imageToMesh(.file(url), options: .shapE(.init())),
                                       using: .init(id: "triposr", bundleURL: url))
        }
    }

    @Test func customCacheLifecycle() async throws {
        let session = MLX3DSession()
        let counter = Counter()
        try await session.register(SampleProvider.self) { _ in SampleProvider(number: await counter.next()) }
        async let first: Void = session.load(provider: key)
        async let second: Void = session.load(provider: key)
        _ = try await (first, second)
        guard case let .meshes(meshes) = try await session.generate(.textToMesh("x"), using: key)
        else { Issue.record("Expected meshes"); return }
        #expect(meshes.first?.positions.first == 1)
        #expect(await counter.value == 1)
        await session.evict(provider: key)
        try await session.load(provider: key)
        await session.unload(provider: key)
        try await session.load(provider: key)
        await session.evictAll()
        try await session.load(provider: key)
        await session.unloadAll()
        try await session.load(provider: key)
        #expect(await counter.value == 5)
    }

    @Test func thirdPartySplatsAndProgress() async throws {
        let session = MLX3DSession()
        try await session.register(SampleProvider.self)
        let (stream, continuation) = AsyncStream<MLX3DGenerationEvent>.makeStream()
        let output = try await session.generate(.textToGaussianSplats("x"), using: key) {
            continuation.yield($0)
        }
        continuation.finish()
        var events = stream.makeAsyncIterator()
        #expect(await events.next()?.phase == "sample")
        guard case .gaussianSplats(let splats) = output else { Issue.record("Expected splats"); return }
        #expect(splats.buffers.positions == [1, 2, 3])
        #expect(try !splats.encodePLYData().isEmpty)
        #expect(throws: GaussianSplats.BufferError.invalidDegree) {
            try GaussianSplats(buffers: .init(positions: [], scales: [], rotations: [],
                                              opacity: [], sphericalHarmonics: [], shDegree: .max))
        }
    }
}

private struct ReservedProvider: MLX3DProvider {
    static let descriptor = MLX3DProviderDescriptor(
        id: "shap-e", displayName: "Duplicate", capabilities: [.textToMesh])

    func generate(_ request: MLX3DRequest, progress: MLX3DProgressHandler?) async throws -> MLX3DOutput {
        .meshes([])
    }
}

extension ProviderTests {
    @Test func builtinsCannotBeShadowed() async {
        let session = MLX3DSession()
        await #expect(throws: MLX3DProviderError.duplicateProvider("shap-e")) {
            try await session.register(ReservedProvider.self) { _ in ReservedProvider() }
        }
    }
}

extension ProviderTests {
    @Test func canonicalKeysShareCacheAndLifecycle() async throws {
        let session = MLX3DSession()
        let counter = Counter()
        try await session.register(SampleProvider.self) { _ in SampleProvider(number: await counter.next()) }
        func makeKey(directory: Bool) -> MLX3DProviderKey {
            let bundle = URL(fileURLWithPath: url.path, isDirectory: directory)
            return .init(id: key.id, bundleURL: bundle, bpeVocabularyURL: bundle, auxiliaryURLs: [bundle])
        }
        let first = makeKey(directory: true)
        let alias = makeKey(directory: false)
        #expect(Set([first, alias, key]).count == 2)
        try await session.load(provider: first)
        try await session.load(provider: alias)
        #expect(await counter.value == 1)
        await session.evict(provider: alias)
        try await session.load(provider: first)
        await session.unload(provider: alias)
        try await session.load(provider: first)
        #expect(await counter.value == 3)
    }

    @Test func variantsValidateMetadataOptionsAndImageCount() async throws {
        let session = MLX3DSession()
        let counter = Counter()
        let invalid = MLX3DProviderDescriptor(id: "bad", displayName: "  ", capabilities: [.imageToMesh])
        await #expect(throws: MLX3DProviderError.invalidDescriptor("bad")) {
            try await session.register(SampleProvider.self, descriptor: invalid) { _ in SampleProvider(number: 0) }
        }
        try await session.register(SampleProvider.self)
        let variant = MLX3DProviderDescriptor(
            id: "variant", displayName: "Variant", capabilities: [.imageToMesh], supportsBatching: true)
        try await session.register(SampleProvider.self, descriptor: variant) { _ in
            SampleProvider(number: await counter.next())
        }
        let target = MLX3DProviderKey(id: variant.id, bundleURL: url)
        for option in [MLX3DImageMeshOptions.shapE(.init()), .tripoSR(.init())] {
            await #expect(throws: MLX3DProviderError.incompatibleOptions(variant.id)) {
                try await session.generate(.imageToMesh(.file(url), options: option), using: target)
            }
        }
        #expect(await counter.value == 0)
        await #expect(throws: MLX3DProviderError.invalidOutput(variant.id)) {
            try await session.generate(.imageToMesh(.file(url), batchSize: 2, options: .custom(7)), using: target)
        }
    }

    @Test func flitoRejectsCustomSplatOptionsBeforeDecoding() async {
        let session = MLX3DSession()
        let flito = MLX3DProviderKey(id: "flito", bundleURL: url)
        let image = MLX3DImageInput.file(url.appendingPathComponent(UUID().uuidString))
        await #expect(throws: MLX3DProviderError.incompatibleOptions(flito.id)) {
            try await session.generate(.customImageToGaussianSplats(image, options: 7), using: flito)
        }
    }

    @Test func builtinValidationBeforeFileRead() async throws {
        let session = MLX3DSession()
        let missing = url.appendingPathComponent(UUID().uuidString)
        let image = MLX3DImageInput.file(missing)
        let shape = MLX3DProviderKey(id: "shap-e", bundleURL: url)
        let flito = MLX3DProviderKey(id: "flito", bundleURL: url, precision: .bfloat16)
        #expect(throws: MLX3DRuntimeError.imageUnreadable(missing.path)) { try image.decoded() }
        await #expect(throws: MLX3DProviderError.incompatibleOptions(shape.id)) {
            try await session.generate(.imageToMesh(image, options: .tripoSR(.init())), using: shape)
        }
        await #expect(throws: MLX3DRuntimeError.gridSizeOutOfRange(requested: 1, minimum: 2, maximum: 512)) {
            try await session.generate(.imageToMesh(image, options: .shapE(.init(gridSize: 1))), using: shape)
        }
        for count in [0, -1] {
            await #expect(throws: MLX3DRuntimeError.invalidBatchSize(count)) {
                try await session.generate(.imageToMesh(image, options: .shapE(.init(batchSize: count))), using: shape)
            }
        }
        await #expect(throws: MLX3DProviderError.incompatibleOptions(flito.id)) {
            try await session.generate(.imageToGaussianSplats(image, options: .init(generation: .init(precision: .float32))), using: flito)
        }
        await #expect(throws: MLX3DRuntimeError.imageUnreadable(missing.path)) {
            try await session.generate(.imageToGaussianSplats(image, options: .init(applyForegroundCutout: true)), using: flito)
        }
    }

    @Test func malformedBuffersReportRuntimeErrors() {
        for field in ["positions", "scales", "rotations", "opacity", "sphericalHarmonics"] {
            let buffers = GaussianSplatBuffers(
                positions: field == "positions" ? [0] : [0, 0, 0],
                scales: field == "scales" ? [] : [1, 1, 1],
                rotations: field == "rotations" ? [] : [1, 0, 0, 0],
                opacity: field == "opacity" ? [] : [1],
                sphericalHarmonics: field == "sphericalHarmonics" ? [] : [0, 0, 0], shDegree: 0)
            #expect(throws: GaussianSplats.BufferError.invalidLength(field)) { try GaussianSplats(buffers: buffers) }
        }
        #expect(throws: GaussianSplats.BufferError.invalidDegree) {
            try GaussianSplats(buffers: .init(positions: [], scales: [], rotations: [],
                                              opacity: [], sphericalHarmonics: [], shDegree: -1))
        }
    }
}
