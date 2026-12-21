import Foundation
import FLiToRuntime

/// Row-major CPU buffers. Scales and opacity are linear, rotations are wxyz,
/// and spherical harmonics use [count, (shDegree + 1)², 3] coefficient-major RGB.
public struct GaussianSplatBuffers: Sendable, Equatable {
    public let positions: [Float]
    public let scales: [Float]
    public let rotations: [Float]
    public let opacity: [Float]
    public let sphericalHarmonics: [Float]
    public let shDegree: Int
    public var count: Int { positions.count / 3 }

    public init(
        positions: [Float], scales: [Float], rotations: [Float], opacity: [Float],
        sphericalHarmonics: [Float], shDegree: Int
    ) {
        self.positions = positions
        self.scales = scales
        self.rotations = rotations
        self.opacity = opacity
        self.sphericalHarmonics = sphericalHarmonics
        self.shDegree = shDegree
    }
}

extension GaussianSplats {
    public var buffers: GaussianSplatBuffers {
        .init(positions: arrays.xyz, scales: arrays.scaling, rotations: arrays.quaternion,
              opacity: arrays.opacity, sphericalHarmonics: arrays.rgbSH, shDegree: arrays.shDegree)
    }

    /// Validate buffer lengths at the provider boundary. Array storage is shared until mutation.
    public init(
        buffers: GaussianSplatBuffers, occupiedVoxelCount: Int = 0, timingsMs: [String: Double] = [:]
    ) throws {
        guard buffers.shDegree >= 0, buffers.shDegree < Int.max else { throw BufferError.invalidDegree }
        let side = buffers.shDegree + 1
        guard side <= Int.max / side / 3 / max(1, buffers.count) else { throw BufferError.invalidDegree }
        let n = buffers.count
        guard buffers.positions.count.isMultiple(of: 3) else { throw BufferError.invalidLength("positions") }
        guard buffers.scales.count == n * 3 else { throw BufferError.invalidLength("scales") }
        guard buffers.rotations.count == n * 4 else { throw BufferError.invalidLength("rotations") }
        guard buffers.opacity.count == n else { throw BufferError.invalidLength("opacity") }
        guard buffers.sphericalHarmonics.count == n * side * side * 3 else {
            throw BufferError.invalidLength("sphericalHarmonics")
        }
        let arrays = try FLiToGaussianArrays(
            xyz: buffers.positions, scaling: buffers.scales, quaternion: buffers.rotations,
            opacity: buffers.opacity, rgbSH: buffers.sphericalHarmonics, shDegree: buffers.shDegree)
        self.init(arrays: arrays, occupiedVoxelCount: occupiedVoxelCount, timingsMs: timingsMs)
    }

    public enum BufferError: LocalizedError, Equatable {
        case invalidDegree
        case invalidLength(String)

        public var errorDescription: String? {
            switch self {
            case .invalidDegree: "Invalid spherical harmonic degree."
            case .invalidLength(let field): "Invalid Gaussian buffer length for \(field)."
            }
        }
    }
}
