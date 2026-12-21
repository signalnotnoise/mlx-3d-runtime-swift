import FLiToRuntime
import CoreGraphics
import Foundation
import ImageIO

public enum MLX3DCapability: String, Hashable, Sendable {
    case textToMesh, imageToMesh, imageToGaussianSplats, textToGaussianSplats
}

/// Metadata available without reading weights. Unknown sizes are nil.
public struct MLX3DProviderDescriptor: Identifiable, Sendable, Hashable {
    public let id: String
    public let displayName: String
    public let capabilities: Set<MLX3DCapability>
    public let supportsBatching: Bool
    public let supportsPartialResults: Bool
    public let weightsBytes: Int64?
    public let residentBytesEstimate: Int64?
    public let licenseURL: URL?

    public init(
        id: String, displayName: String, capabilities: Set<MLX3DCapability>,
        supportsBatching: Bool = false, supportsPartialResults: Bool = false,
        weightsBytes: Int64? = nil, residentBytesEstimate: Int64? = nil, licenseURL: URL? = nil
    ) {
        self.id = id
        self.displayName = displayName
        self.capabilities = capabilities
        self.supportsBatching = supportsBatching
        self.supportsPartialResults = supportsPartialResults
        self.weightsBytes = weightsBytes
        self.residentBytesEstimate = residentBytesEstimate
        self.licenseURL = licenseURL
    }
}

/// Identifies a provider and its local weights. Built-in IDs are MLX3DBackend.label.
public struct MLX3DProviderKey: Sendable, Hashable {
    public let id: String
    public let bundleURL: URL
    public let bpeVocabularyURL: URL?
    public let precision: GaussianPrecision

    /// Ordered local files read by a registered provider in addition to the bundle.
    public let auxiliaryURLs: [URL]

    public init(
        id: String, bundleURL: URL, bpeVocabularyURL: URL? = nil,
        precision: GaussianPrecision = .float32, auxiliaryURLs: [URL] = []
    ) {
        self.id = id
        self.bundleURL = MLX3DModelKey.canonical(bundleURL)
        self.bpeVocabularyURL = bpeVocabularyURL.map(MLX3DModelKey.canonical)
        self.precision = precision
        self.auxiliaryURLs = auxiliaryURLs.map(MLX3DModelKey.canonical)
    }

    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.id == rhs.id && lhs.bundleURL.path == rhs.bundleURL.path
            && lhs.bpeVocabularyURL?.path == rhs.bpeVocabularyURL?.path
            && lhs.precision == rhs.precision
            && lhs.auxiliaryURLs.map(\.path) == rhs.auxiliaryURLs.map(\.path)
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(id)
        hasher.combine(bundleURL.path)
        hasher.combine(bpeVocabularyURL?.path)
        hasher.combine(precision)
        hasher.combine(auxiliaryURLs.map(\.path))
    }
}

public enum MLX3DImageInput: Sendable {
    case file(URL)
    case cgImage(CGImage)

    /// Returns the first raw frame without applying EXIF orientation.
    /// Supply an upright CGImage when orientation matters.
    public func decoded() throws -> CGImage {
        switch self {
        case .cgImage(let image): return image
        case .file(let url):
            guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                  let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
                throw MLX3DRuntimeError.imageUnreadable(url.path)
            }
            return image
        }
    }
}

public enum MLX3DImageMeshOptions: Sendable {
    case automatic
    case shapE(ShapEImageToMeshOptions)
    case tripoSR(ImageToMeshOptions)
    case custom(any Sendable)
}

public enum MLX3DRequest: Sendable {
    case textToMesh(String, batchSize: Int = 1, options: TextToMeshOptions = .init())
    case imageToMesh(MLX3DImageInput, batchSize: Int? = nil, options: MLX3DImageMeshOptions = .automatic)
    /// When omitted, the FLiTo adapter takes precision from the provider key.
    case imageToGaussianSplats(MLX3DImageInput, options: ImageToGaussiansOptions? = nil)
    case textToGaussianSplats(String, options: (any Sendable)? = nil)
    /// Provider-specific splat configuration without a dependency on FLiTo options.
    case customImageToGaussianSplats(MLX3DImageInput, options: any Sendable)

    var meshCount: Int? {
        switch self {
        case .textToMesh(_, let count, _): count
        case .imageToMesh(_, let count, .shapE(let options)): count ?? options.batchSize
        case .imageToMesh(_, let count, _): count ?? 1
        default: nil
        }
    }

    public var capability: MLX3DCapability {
        switch self {
        case .textToMesh: .textToMesh
        case .imageToMesh: .imageToMesh
        case .imageToGaussianSplats, .customImageToGaussianSplats: .imageToGaussianSplats
        case .textToGaussianSplats: .textToGaussianSplats
        }
    }
}

public enum MLX3DOutput: Sendable {
    case meshes([Mesh])
    case gaussianSplats(GaussianSplats)
}

public enum MLX3DProviderError: Error, Sendable, Equatable {
    case invalidDescriptor(String)
    case duplicateProvider(String)
    case unknownProvider(String)
    case unsupportedRequest(String, MLX3DCapability)
    case incompatibleOptions(String)
    case invalidOutput(String)
    case unloaded(MLX3DProviderKey)
}

/// Implementations may receive concurrent calls. Isolate mutable model state in an actor.
public protocol MLX3DProvider: Sendable {
    static var descriptor: MLX3DProviderDescriptor { get }
    func generate(_ request: MLX3DRequest, progress: MLX3DProgressHandler?) async throws -> MLX3DOutput
}

/// Register a provider type once per session. The session coalesces loads for each key.
public protocol MLX3DLoadableProvider: MLX3DProvider {
    static func load(from key: MLX3DProviderKey) async throws -> Self
}

extension MLX3DProviderError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .invalidDescriptor(let id): "Invalid provider descriptor for '\(id)'."
        case .duplicateProvider(let id): "Provider '\(id)' is already registered."
        case .unknownProvider(let id): "Provider '\(id)' is not registered in this session."
        case .unsupportedRequest(let id, let capability): "Provider '\(id)' does not support \(capability.rawValue)."
        case .incompatibleOptions(let id): "The selected options are incompatible with provider '\(id)'."
        case .invalidOutput(let id): "Provider '\(id)' returned an unexpected output type or mesh count."
        case .unloaded(let key): "Provider '\(key.id)' was unloaded while loading \(key.bundleURL.path)."
        }
    }
}
