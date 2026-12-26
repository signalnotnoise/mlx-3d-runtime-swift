import Foundation
import FLiToRuntime
import MLX3DRuntime
import ShapERuntime
import TripoSRRuntime

/// Links FLiToRuntime, MLX3DRuntime, ShapERuntime, and TripoSRRuntime in one executable.
/// It does not load weights.
@main
struct MLX3DExample {
    static func main() async throws {
        let session = MLX3DSession()
        for provider in await session.availableProviders {
            let operations = provider.capabilities.map(\.rawValue).sorted().joined(separator: ", ")
            print("\(provider.displayName) (\(provider.id)) supports \(operations)")
        }
        print("FLiToRuntime \(String(reflecting: FLiToModel.self))")
        var mesh = Mesh(
            positions: [0, 0, 0, 1, 0, 0, 0, 1, 0],
            faces: [0, 1, 2]
        )
        if CommandLine.arguments.count == 3, CommandLine.arguments[1] == "--pbr-demo" {
            try exportSamples(&mesh, to: URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true))
        }
        print("MLX3DRuntime vertices \(mesh.vertexCount) faces \(mesh.faceCount)")
        print("ShapERuntime \(String(reflecting: MarchingCubes.self))")
        print("TripoSRRuntime \(String(reflecting: TripoSRModel.self))")
    }
}

extension MLX3DExample {
    static func exportSamples(_ mesh: inout Mesh, to folder: URL) throws {
        mesh.vertexColors = [1, 0, 0, 0, 0.5, 0, 0, 0, 1]
        mesh.pbr = MeshPBR(materials: [.init(alphaMode: .blend)],
                           metallic: [0, 0.4, 1], roughness: [0.2, 0.5, 0.9], opacity: [1, 0.5, 0.25])
        try mesh.validatePBR()
        try MeshExport.writeUSDZ(mesh, to: folder.appendingPathComponent("vertex.usdz"))

        // This tiny RGBA fixture is shared across slots to demonstrate channel selection.
        guard let png = Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAF0lEQVR4nGP4z8DwHwjrGYC0fUPD//8APY8HuYZn3GYAAAAASUVORK5CYII=") else {
            throw MeshPBRError.invalid("example PNG")
        }
        let painted = PBRMaterial(alphaMode: .mask(cutoff: 0.4),
            baseColorFactor: SIMD3(1, 0.8, 0.6), metallicFactor: 0.7, roughnessFactor: 0.5,
            emissiveFactor: SIMD3(repeating: 0.2), occlusionStrength: 0.75,
            baseColorMap: 0, metallicMap: .init(0, .b), roughnessMap: .init(0, .g),
            opacityMap: .init(0, .a), normalMap: 0, occlusionMap: .init(0), emissiveMap: 0)
        let quad = Mesh(positions: [0,0,0, 1,0,0, 1,1,0, 0,1,0], faces: [0,1,2, 0,2,3],
            pbr: MeshPBR(materials: [painted, .init(baseColorFactor: SIMD3(0.1, 0.3, 0.6))],
                         normals: Array(repeating: [Float(0), 0, 1], count: 4).flatMap { $0 },
                         uvs: .faceVarying([0,0, 1,0, 1,1, 0,0, 1,1, 0,1]),
                         textures: [png], faceMaterials: [0, 1]))
        try MeshExport.writeUSDZ(quad, to: folder.appendingPathComponent("texture.usdz"))
    }
}
