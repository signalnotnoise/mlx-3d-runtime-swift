import CoreGraphics
import Foundation
import ImageIO
import FLiToRuntime

public typealias GaussianPrecision = FLiToPrecision

public struct ImageToGaussiansOptions: Sendable {
    public var generation: FLiToGenerationOptions {
        didSet { inheritsProviderPrecision = false }
    }
    private(set) var inheritsProviderPrecision = false
    public var applyForegroundCutout: Bool
    public var foregroundRatio: CGFloat
    public var cutoutFailurePolicy: CutoutFailurePolicy

    public init(
        applyForegroundCutout: Bool = false,
        foregroundRatio: CGFloat = 0.85,
        cutoutFailurePolicy: CutoutFailurePolicy = .strict
    ) {
        self.init(generation: .init(), applyForegroundCutout: applyForegroundCutout,
                  foregroundRatio: foregroundRatio, cutoutFailurePolicy: cutoutFailurePolicy)
        inheritsProviderPrecision = true
    }

    public init(
        generation: FLiToGenerationOptions,
        applyForegroundCutout: Bool = false,
        foregroundRatio: CGFloat = 0.85,
        cutoutFailurePolicy: CutoutFailurePolicy = .strict
    ) {
        self.generation = generation
        self.applyForegroundCutout = applyForegroundCutout
        self.foregroundRatio = foregroundRatio
        self.cutoutFailurePolicy = cutoutFailurePolicy
    }
}

/// CPU snapshot. Scale and opacity are linear. PLY export applies the 3DGS transforms.
public struct GaussianSplats: Sendable {
    public let arrays: FLiToGaussianArrays
    public let occupiedVoxelCount: Int
    public let timingsMs: [String: Double]
    public var count: Int { arrays.count }
    public var shDegree: Int { arrays.shDegree }

    public func encodePLYData() throws -> Data {
        try GaussianExport.encodePLYData(arrays)
    }

    public func writePLY(to url: URL) throws {
        try GaussianExport.writePLY(arrays, to: url)
    }
}

/// Isolate MLX values through inference and snapshot creation. No suspension inside generate.
actor SessionFLiTo {
    private let model: FLiToModel

    init(key: MLX3DModelKey) throws {
        model = try FLiToModel.load(from: key.bundleURL, precision: key.flitoPrecision)
    }

    func generate(
        _ image: CGImage, options: FLiToGenerationOptions, progress: MLX3DProgressHandler?
    ) throws -> GaussianSplats {
        try Task.checkCancellation()
        let callback: FLiToProgressHandler?
        if let handler = progress {
            callback = { event in
                handler(.init(phase: event.phase, step: event.step, totalSteps: event.totalSteps))
            }
        } else {
            callback = nil
        }
        let result = try model.generate(cgImage: image, options: options, progress: callback)
        return try GaussianSplats(
            arrays: result.gaussians.snapshot(),
            occupiedVoxelCount: result.occupiedVoxelCount,
            timingsMs: result.timingsMs)
    }
}

extension MLX3DSession {
    public func imageToGaussians(
        imageURL: URL, modelBundleURL: URL,
        options: ImageToGaussiansOptions = .init(), progress: MLX3DProgressHandler? = nil
    ) async throws -> GaussianSplats {
        guard let source = CGImageSourceCreateWithURL(imageURL as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw MLX3DRuntimeError.imageUnreadable(imageURL.path)
        }
        return try await imageToGaussians(
            cgImage: image, modelBundleURL: modelBundleURL, options: options, progress: progress)
    }

    public func imageToGaussians(
        cgImage: CGImage, modelBundleURL: URL,
        options: ImageToGaussiansOptions = .init(), progress: MLX3DProgressHandler? = nil
    ) async throws -> GaussianSplats {
        var image = cgImage
        if options.applyForegroundCutout {
            do {
                guard let cutout = try await ImageBackgroundRemoval.foregroundCutout(
                    from: cgImage, ratio: options.foregroundRatio
                ) else {
                    throw MLX3DRuntimeError.imageUnsupported("Vision foreground cutout produced no subject.")
                }
                image = cutout
            } catch {
                if options.cutoutFailurePolicy == .strict || error is CancellationError { throw error }
            }
        }
        try Task.checkCancellation()
        let key = MLX3DModelKey.flito(modelBundleURL: modelBundleURL, precision: options.generation.precision)
        let model = try await flitoCache.model(for: key)
        return try await model.generate(image, options: options.generation, progress: progress)
    }
}

extension MLX3DRuntime {
    public static func imageToGaussians(
        imageURL: URL, modelBundleURL: URL,
        options: ImageToGaussiansOptions = .init(), progress: MLX3DProgressHandler? = nil
    ) async throws -> GaussianSplats {
        try await MLX3DSession().imageToGaussians(
            imageURL: imageURL, modelBundleURL: modelBundleURL, options: options, progress: progress)
    }

    public static func imageToGaussians(
        cgImage: CGImage, modelBundleURL: URL,
        options: ImageToGaussiansOptions = .init(), progress: MLX3DProgressHandler? = nil
    ) async throws -> GaussianSplats {
        try await MLX3DSession().imageToGaussians(
            cgImage: cgImage, modelBundleURL: modelBundleURL, options: options, progress: progress)
    }
}
