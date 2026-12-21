import Foundation

actor ProviderRegistry {
    typealias Cache = ModelLoadCache<MLX3DProviderKey, any MLX3DProvider>

    struct Entry: Sendable {
        let descriptor: MLX3DProviderDescriptor
        let cache: Cache
    }

    private var entries: [String: Entry] = [:]
    private let builtins = [ShapEProvider.descriptor, TripoSRProvider.descriptor, FLiToProvider.descriptor]

    var descriptors: [MLX3DProviderDescriptor] {
        builtins + entries.values.map(\.descriptor).sorted { $0.id < $1.id }
    }

    func register(_ descriptor: MLX3DProviderDescriptor, loader: @escaping Cache.Loader) throws {
        let id = descriptor.id
        guard !id.isEmpty, id == id.trimmingCharacters(in: .whitespacesAndNewlines),
              !descriptor.capabilities.isEmpty, !descriptor.displayName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              (descriptor.weightsBytes ?? 0) >= 0, (descriptor.residentBytesEstimate ?? 0) >= 0 else {
            throw MLX3DProviderError.invalidDescriptor(id)
        }
        guard !builtins.contains(where: { $0.id == id }), entries[id] == nil else {
            throw MLX3DProviderError.duplicateProvider(id)
        }
        entries[id] = Entry(descriptor: descriptor, cache: Cache(loader: loader))
    }

    func entry(_ id: String) throws -> Entry {
        guard let entry = entries[id] else { throw MLX3DProviderError.unknownProvider(id) }
        return entry
    }

    func clear(unload: Bool) async {
        for entry in entries.values {
            if unload { await entry.cache.unloadAll() }
            else { await entry.cache.evictAll() }
        }
    }
}

private extension MLX3DProviderKey {
    var builtinKey: MLX3DModelKey? {
        switch id {
        case MLX3DBackend.shapE.label: .shapE(modelBundleURL: bundleURL, bpeVocabularyURL: bpeVocabularyURL)
        case MLX3DBackend.tripoSR.label: .tripoSR(weightsURL: bundleURL)
        case MLX3DBackend.flito.label: .flito(modelBundleURL: bundleURL, precision: precision)
        default: nil
        }
    }
}

extension MLX3DSession {
    /// Built-ins first, followed by custom providers ordered by identifier.
    public var availableProviders: [MLX3DProviderDescriptor] {
        get async { await providers.descriptors }
    }

    public func register<P: MLX3DLoadableProvider>(_ type: P.Type) async throws {
        try await register(type) { try await type.load(from: $0) }
    }

    /// Use a factory when a provider needs configuration beyond the weights URL.
    public func register<P: MLX3DProvider>(
        _ type: P.Type, descriptor: MLX3DProviderDescriptor = P.descriptor,
        loader: @escaping @Sendable (MLX3DProviderKey) async throws -> P
    ) async throws {
        try await providers.register(descriptor) { try await loader($0) }
    }

    public func load(provider key: MLX3DProviderKey) async throws {
        if let builtin = key.builtinKey {
            guard key.auxiliaryURLs.isEmpty else { throw MLX3DProviderError.incompatibleOptions(key.id) }
            do { try await load(builtin) }
            catch MLX3DRuntimeError.modelUnloaded { throw MLX3DProviderError.unloaded(key) }
            return
        }
        _ = try await providers.entry(key.id).cache.model(for: key)
    }

    public func unload(provider key: MLX3DProviderKey) async {
        if let builtin = key.builtinKey { return await unload(builtin) }
        if let entry = try? await providers.entry(key.id) { await entry.cache.unload(key) }
    }

    public func evict(provider key: MLX3DProviderKey) async {
        if let builtin = key.builtinKey { return await evict(builtin) }
        if let entry = try? await providers.entry(key.id) { await entry.cache.evict(key) }
    }

    public func generate(
        _ request: MLX3DRequest, using key: MLX3DProviderKey, progress: MLX3DProgressHandler? = nil
    ) async throws -> MLX3DOutput {
        try Task.checkCancellation()
        let builtin = key.builtinKey
        let provider: any MLX3DProvider
        if let builtin {
            guard key.auxiliaryURLs.isEmpty else { throw MLX3DProviderError.incompatibleOptions(key.id) }
            switch builtin.backend {
            case .shapE: provider = ShapEProvider(session: self, key: key)
            case .tripoSR: provider = TripoSRProvider(session: self, key: key)
            case .flito: provider = FLiToProvider(session: self, key: key)
            }
            try request.validate(for: type(of: provider).descriptor)
        } else {
            let entry = try await providers.entry(key.id)
            try request.validate(for: entry.descriptor)
            switch request {
            case .imageToMesh(_, _, .shapE), .imageToMesh(_, _, .tripoSR),
                 .imageToGaussianSplats(_, .some):
                throw MLX3DProviderError.incompatibleOptions(key.id)
            default: break
            }
            provider = try await entry.cache.model(for: key)
        }
        try Task.checkCancellation()
        let result: MLX3DOutput
        do { result = try await provider.generate(request, progress: progress) }
        catch MLX3DRuntimeError.modelUnloaded where builtin != nil {
            throw MLX3DProviderError.unloaded(key)
        }
        switch (request.meshCount, result) {
        case (.some(let count), .meshes(let meshes)) where count == meshes.count: return result
        case (nil, .gaussianSplats): return result
        default: throw MLX3DProviderError.invalidOutput(key.id)
        }
    }
}

private extension MLX3DRequest {
    func validate(for descriptor: MLX3DProviderDescriptor) throws {
        guard descriptor.capabilities.contains(capability) else {
            throw MLX3DProviderError.unsupportedRequest(descriptor.id, capability)
        }
        if let count = meshCount {
            guard count > 0 else { throw MLX3DRuntimeError.invalidBatchSize(count) }
            guard count == 1 || descriptor.supportsBatching else {
                throw MLX3DProviderError.incompatibleOptions(descriptor.id)
            }
        }
    }
}
