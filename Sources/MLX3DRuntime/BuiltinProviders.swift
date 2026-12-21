import Foundation

// Adapters are lightweight. The session owns the underlying cached models.
struct ShapEProvider: MLX3DProvider {
    static let descriptor = MLX3DProviderDescriptor(
        id: MLX3DBackend.shapE.label, displayName: "Shap-E", capabilities: [.textToMesh, .imageToMesh],
        supportsBatching: true, supportsPartialResults: true)
    let session: MLX3DSession
    let key: MLX3DProviderKey

    func generate(_ request: MLX3DRequest, progress: MLX3DProgressHandler?) async throws -> MLX3DOutput {
        switch request {
        case .textToMesh(let prompt, let count, let options):
            return .meshes(try await session.textToMeshBatch(
                prompt: prompt, modelBundleURL: key.bundleURL, bpeVocabularyURL: key.bpeVocabularyURL,
                batchSize: count, options: options, progress: progress))
        case .imageToMesh(let image, _, let settings):
            var options: ShapEImageToMeshOptions
            switch settings {
            case .automatic: options = .init()
            case .shapE(let value): options = value
            case .tripoSR, .custom: throw MLX3DProviderError.incompatibleOptions(key.id)
            }
            try VolumeGrid.validate(resolution: options.gridSize, maximum: options.maximumGridSize)
            options.batchSize = request.meshCount ?? 1
            guard options.batchSize > 0 else { throw MLX3DRuntimeError.invalidBatchSize(options.batchSize) }
            return .meshes(try await session.imageToMeshShapE(
                cgImage: image.decoded(), modelBundleURL: key.bundleURL,
                bpeVocabularyURL: key.bpeVocabularyURL, options: options, progress: progress))
        default: throw MLX3DProviderError.unsupportedRequest(key.id, request.capability)
        }
    }
}

struct TripoSRProvider: MLX3DProvider {
    static let descriptor = MLX3DProviderDescriptor(
        id: MLX3DBackend.tripoSR.label, displayName: "TripoSR", capabilities: [.imageToMesh])
    let session: MLX3DSession
    let key: MLX3DProviderKey

    func generate(_ request: MLX3DRequest, progress: MLX3DProgressHandler?) async throws -> MLX3DOutput {
        guard case .imageToMesh(let image, _, let settings) = request else {
            throw MLX3DProviderError.unsupportedRequest(key.id, request.capability)
        }
        let options: ImageToMeshOptions
        switch settings {
        case .automatic: options = .init()
        case .tripoSR(let value): options = value
        case .shapE, .custom: throw MLX3DProviderError.incompatibleOptions(key.id)
        }
        let mesh: Mesh
        switch image {
        case .file(let url):
            mesh = try await session.imageToMesh(
                imageURL: url, weightsURL: key.bundleURL, options: options, progress: progress)
        case .cgImage(let cgImage):
            mesh = try await session.imageToMesh(
                cgImage: cgImage, weightsURL: key.bundleURL, options: options, progress: progress)
        }
        return .meshes([mesh])
    }
}

struct FLiToProvider: MLX3DProvider {
    static let descriptor = MLX3DProviderDescriptor(
        id: MLX3DBackend.flito.label, displayName: "FLiTo", capabilities: [.imageToGaussianSplats])
    let session: MLX3DSession
    let key: MLX3DProviderKey

    func generate(_ request: MLX3DRequest, progress: MLX3DProgressHandler?) async throws -> MLX3DOutput {
        if case .customImageToGaussianSplats = request {
            throw MLX3DProviderError.incompatibleOptions(key.id)
        }
        guard case .imageToGaussianSplats(let image, let explicitOptions) = request else {
            throw MLX3DProviderError.unsupportedRequest(key.id, request.capability)
        }
        var options = explicitOptions ?? .init()
        if options.inheritsProviderPrecision { options.generation.precision = key.precision }
        guard options.generation.precision == key.precision else {
            throw MLX3DProviderError.incompatibleOptions(key.id)
        }
        if case .file(let url) = image {
            return .gaussianSplats(try await session.imageToGaussians(
                imageURL: url, modelBundleURL: key.bundleURL, options: options, progress: progress))
        }
        return .gaussianSplats(try await session.imageToGaussians(
            cgImage: image.decoded(), modelBundleURL: key.bundleURL, options: options, progress: progress))
    }
}
