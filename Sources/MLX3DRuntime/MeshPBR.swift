import Foundation
import ImageIO

public enum PBRAlphaMode: Equatable, Sendable {
    case opaque, mask(cutoff: Float), blend
}

/// Select a single linear channel from a PNG. ORM uses R, G and B respectively.
public struct PBRChannel: Equatable, Sendable {
    public enum Component: String, Sendable { case r, g, b, a }
    public var texture: Int
    public var component: Component

    public init(_ texture: Int, _ component: Component = .r) {
        self.texture = texture
        self.component = component
    }
}

/// Linear factors multiply a map, or a vertex channel when no map is assigned.
/// A factor alone is a constant. Omitted inputs remain unauthored.
public struct PBRMaterial: Equatable, Sendable {
    public var alphaMode: PBRAlphaMode
    public var baseColorFactor: SIMD3<Float>?
    public var opacityFactor: Float?
    public var metallicFactor: Float?
    public var roughnessFactor: Float?
    public var emissiveFactor: SIMD3<Float>?
    public var occlusionStrength: Float
    public var normalScale: Float
    /// RGB map indices into MeshPBR.textures. Select base PNG alpha separately with opacityMap.
    public var baseColorMap: Int?
    public var metallicMap: PBRChannel?
    public var roughnessMap: PBRChannel?
    public var opacityMap: PBRChannel?
    public var normalMap: Int?
    public var occlusionMap: PBRChannel?
    public var emissiveMap: Int?

    public init(
        alphaMode: PBRAlphaMode = .opaque,
        baseColorFactor: SIMD3<Float>? = nil, opacityFactor: Float? = nil,
        metallicFactor: Float? = nil, roughnessFactor: Float? = nil,
        emissiveFactor: SIMD3<Float>? = nil, occlusionStrength: Float = 1, normalScale: Float = 1,
        baseColorMap: Int? = nil, metallicMap: PBRChannel? = nil, roughnessMap: PBRChannel? = nil,
        opacityMap: PBRChannel? = nil, normalMap: Int? = nil, occlusionMap: PBRChannel? = nil,
        emissiveMap: Int? = nil
    ) {
        self.alphaMode = alphaMode
        self.baseColorFactor = baseColorFactor
        self.opacityFactor = opacityFactor
        self.metallicFactor = metallicFactor
        self.roughnessFactor = roughnessFactor
        self.emissiveFactor = emissiveFactor
        self.occlusionStrength = occlusionStrength
        self.normalScale = normalScale
        self.baseColorMap = baseColorMap
        self.metallicMap = metallicMap
        self.roughnessMap = roughnessMap
        self.opacityMap = opacityMap
        self.normalMap = normalMap
        self.occlusionMap = occlusionMap
        self.emissiveMap = emissiveMap
    }
}

/// Optional metallic-roughness data. Mesh.vertexColors is sRGB when pbr is present.
/// Scalar channels are linear, one value per vertex. Vertex emission is linear RGB.
public struct MeshPBR: Equatable, Sendable {
    public enum UVs: Equatable, Sendable {
        /// Packed bottom-left UV pairs per vertex or per triangle corner in face index order.
        case vertex([Float]), faceVarying([Float])
    }

    public var materials: [PBRMaterial]
    public var metallic: [Float]?
    public var roughness: [Float]?
    public var opacity: [Float]?
    public var occlusion: [Float]?
    public var emissive: [Float]?
    public var normals: [Float]?
    public var uvs: UVs?
    /// Encoded RGB/RGBA PNGs shared by index. Base color and emission are sRGB.
    public var textures: [Data]
    /// One zero-based material index per triangle. Required for multiple materials.
    public var faceMaterials: [Int32]?

    public init(
        materials: [PBRMaterial] = [.init()], metallic: [Float]? = nil,
        roughness: [Float]? = nil, opacity: [Float]? = nil, occlusion: [Float]? = nil,
        emissive: [Float]? = nil, normals: [Float]? = nil, uvs: UVs? = nil,
        textures: [Data] = [], faceMaterials: [Int32]? = nil
    ) {
        self.materials = materials
        self.metallic = metallic
        self.roughness = roughness
        self.opacity = opacity
        self.occlusion = occlusion
        self.emissive = emissive
        self.normals = normals
        self.uvs = uvs
        self.textures = textures
        self.faceMaterials = faceMaterials
    }
}

public enum MeshPBRError: LocalizedError, Equatable {
    case invalid(String)
    case archiveTooLarge

    public var errorDescription: String? {
        switch self {
        case .invalid(let field): "Invalid PBR mesh field: \(field)."
        case .archiveTooLarge: "The mesh exceeds the uncompressed ZIP32 package limits."
        }
    }
}

extension Mesh {
    public init(positions: [Float], faces: [Int32], vertexColors: [Float]? = nil, pbr: MeshPBR) {
        self.init(positions: positions, faces: faces, vertexColors: vertexColors)
        self.pbr = pbr
    }

    /// Linear-time validation without building adjacency or duplicating geometry.
    public func validatePBR() throws {
        guard let pbr else { return }
        guard vertexCount > 0, positions.count.isMultiple(of: 3), positions.allSatisfy(\.isFinite),
              faceCount > 0, faces.count.isMultiple(of: 3), faces.allSatisfy({ $0 >= 0 && Int($0) < vertexCount })
        else { throw MeshPBRError.invalid("geometry") }
        func check(_ values: [Float]?, _ count: Int, _ field: String,
                   range: ClosedRange<Float> = 0...1) throws {
            guard let values else { return }
            guard values.count == count, values.allSatisfy({ $0.isFinite && range.contains($0) }) else {
                throw MeshPBRError.invalid(field)
            }
        }
        try check(vertexColors, positions.count, "vertexColors")
        try check(pbr.metallic, vertexCount, "metallic")
        try check(pbr.roughness, vertexCount, "roughness")
        try check(pbr.opacity, vertexCount, "opacity")
        try check(pbr.occlusion, vertexCount, "occlusion")
        try check(pbr.emissive, positions.count, "emissive", range: 0 ... .greatestFiniteMagnitude)
        try check(pbr.normals, positions.count, "normals", range: -1...1)
        if let normals = pbr.normals {
            for i in stride(from: 0, to: normals.count, by: 3) {
                let n = SIMD3(normals[i], normals[i+1], normals[i+2])
                guard abs((n * n).sum() - 1) < 0.01 else { throw MeshPBRError.invalid("unit normals") }
            }
        }
        let uvRange: ClosedRange<Float> = -Float.greatestFiniteMagnitude ... Float.greatestFiniteMagnitude
        switch pbr.uvs {
        case .vertex(let uv): try check(uv, 2 * vertexCount, "vertex UV", range: uvRange)
        case .faceVarying(let uv): try check(uv, 2 * faces.count, "corner UV", range: uvRange)
        case nil: break
        }
        guard !pbr.materials.isEmpty else { throw MeshPBRError.invalid("materials") }
        if let ids = pbr.faceMaterials {
            guard ids.count == faceCount, ids.allSatisfy({ pbr.materials.indices.contains(Int($0)) })
            else { throw MeshPBRError.invalid("faceMaterials") }
        } else if pbr.materials.count != 1 { throw MeshPBRError.invalid("faceMaterials") }
        var hasAlpha = [Bool]()
        for data in pbr.textures {
            guard data.count > 25, data.prefix(8).elementsEqual([137,80,78,71,13,10,26,10]),
                  let source = CGImageSourceCreateWithData(data as CFData, nil),
                  CGImageSourceGetStatus(source) == .statusComplete,
                  CGImageSourceGetCount(source) == 1,
                  CGImageSourceCreateImageAtIndex(source, 0, nil) != nil
            else { throw MeshPBRError.invalid("PNG") }
            let type = data[data.startIndex + 25]
            guard type == 2 || type == 6 else { throw MeshPBRError.invalid("RGB or RGBA PNG") }
            hasAlpha.append(type == 6)
        }
        for m in pbr.materials {
            if case .mask(let cutoff) = m.alphaMode, !(0...1).contains(cutoff) {
                throw MeshPBRError.invalid("alpha cutoff")
            }
            for value in [m.opacityFactor, m.metallicFactor, m.roughnessFactor, m.occlusionStrength].compactMap({ $0 }) {
                guard (0...1).contains(value) else { throw MeshPBRError.invalid("scalar factor") }
            }
            guard m.normalScale >= 0, (2 * m.normalScale).isFinite else { throw MeshPBRError.invalid("normalScale") }
            for i in 0..<3 {
                let e = m.emissiveFactor?[i] ?? 1
                guard (0...1).contains(m.baseColorFactor?[i] ?? 1), e >= 0, e.isFinite
                else { throw MeshPBRError.invalid("color factor") }
            }
            let maps = [m.metallicMap, m.roughnessMap, m.opacityMap, m.occlusionMap].compactMap { $0 }
            for index in [m.baseColorMap, m.normalMap, m.emissiveMap].compactMap({ $0 }) + maps.map(\.texture) {
                guard pbr.uvs != nil, hasAlpha.indices.contains(index) else { throw MeshPBRError.invalid("texture index or UV") }
            }
            for map in maps where map.component == .a && !hasAlpha[map.texture] {
                throw MeshPBRError.invalid("missing alpha channel")
            }
        }
    }
}
