import Foundation
import Testing
import MLX3DRuntime

struct PBRTests {
    private let png = Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAF0lEQVR4nGP4z8DwHwjrGYC0fUPD//8APY8HuYZn3GYAAAAASUVORK5CYII=")!
    private var mesh: Mesh {
        Mesh(positions: [0,0,0, 1,0,0, 0,1,0, 1,1,0], faces: [0,1,2, 1,3,2],
             vertexColors: [1,0,0, 0,0.5,0, 0,0,1, 1,1,1],
             pbr: MeshPBR(materials: [.init(alphaMode: .blend)],
                          metallic: [0, 0.25, 0.75, 1], roughness: [1, 0.75, 0.25, 0],
                          opacity: [1, 0, 0.5, 0.25]))
    }

    private func package(_ value: Mesh) throws -> (String, [Data]) {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".usdz")
        defer { try? FileManager.default.removeItem(at: url) }
        try MeshExport.writeUSDZ(value, to: url, options: .init(upAxis: .yUp))
        let data = try Data(contentsOf: url)
        var offset = 0
        func int(_ pos: Int, _ size: Int) -> Int {
            (0..<size).reduce(0) { $0 | (Int(data[offset + pos + $1]) << (8 * $1)) }
        }
        var entries = [Data]()
        while int(0, 4) == 0x04034b50 {
            #expect(int(8, 2) == 0)
            let start = offset + 30 + int(26, 2) + int(28, 2)
            #expect(start.isMultiple(of: 64))
            offset = start + int(18, 4)
            entries.append(data.subdata(in: start..<offset))
        }
        return (String(decoding: try #require(entries.first), as: UTF8.self), Array(entries.dropFirst()))
    }

    @Test func vertexPBRPreservesVariationAndCopySemantics() throws {
        let original = mesh
        var changed = original
        changed.pbr?.metallic?[0] = 1
        #expect(original != changed)
        let (layer, assets) = try package(original)
        #expect(assets.isEmpty)
        #expect(layer.contains("primvars:metallic = [0.0, 0.25, 0.75, 1.0]"))
        #expect(layer.contains("primvars:roughness = [1.0, 0.75, 0.25, 0.0]"))
        #expect(layer.contains("primvars:displayOpacity = [1.0, 0.0, 0.5, 0.25]"))
        #expect(layer.contains("0.21404"))
        #expect(layer.contains("inputs:metallic.connect = </Root/M0/metallic.outputs:result>"))
        #expect(!layer.contains("inputs:normal"))
        #expect(!layer.contains("inputs:emissiveColor"))
        #expect(!layer.contains("opacityThreshold"))
    }

    @Test func packedTexturesFactorsAndFaceAssignments() throws {
        var value = mesh
        value.pbr = MeshPBR(materials: [
            .init(alphaMode: .mask(cutoff: 0.4), metallicFactor: 0.5, normalScale: 0.75,
                  baseColorMap: 0, metallicMap: .init(0, .b), roughnessMap: .init(0, .g),
                  opacityMap: .init(0, .a), normalMap: 0, occlusionMap: .init(0), emissiveMap: 0),
            .init(roughnessFactor: 0.3)
        ], normals: [0,0,1, 0,0,1, 0,0,1, 0,0,1],
           uvs: .faceVarying([0,0, 1,0, 0,1, 0,0, 1,1, 0,1]),
           textures: [png], faceMaterials: [1,0])
        let (layer, assets) = try package(value)
        #expect(assets == [png])
        for text in ["faceVarying", "normals = [(0.0, 1.0, -0.0)", "material:binding = </Root/M1>",
                     "indices = [1]", "indices = [0]", "inputs:opacityThreshold = 0.4",
                     "metallic.outputs:b", "roughness.outputs:g", "opacity.outputs:a", "occlusion.outputs:r",
                     "inputs:scale = (1.5, 1.5, 2.0, 1.0)", "inputs:scale = (0.5, 0.5, 0.5, 1.0)",
                     "emissiveColor.outputs:rgb", "inputs:roughness = 0.3", "@textures/t0.png@",
                     "sourceColorSpace = \"sRGB\"", "sourceColorSpace = \"raw\""] {
            #expect(layer.contains(text), "Missing \(text)")
        }
    }

    @Test func invalidInputDoesNotOverwriteExistingOutput() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        try png.write(to: url)
        let invalid: [(inout Mesh) -> Void] = [
            { $0.faces[0] = -1 }, { $0.positions[0] = .infinity }, { $0.vertexColors?[0] = .nan },
            { $0.pbr?.metallic = [1] }, { $0.pbr?.opacity?[1] = -1 }, { $0.pbr?.roughness?[0] = 2 },
            { $0.pbr?.materials = [] }, { $0.pbr?.materials.append(.init()) },
            { $0.pbr?.faceMaterials = [0,1] }, { $0.pbr?.uvs = .vertex([0,1]) },
            { $0.pbr?.materials[0].alphaMode = .mask(cutoff: .nan) },
            { $0.pbr?.materials[0].normalMap = 0 }, { $0.pbr?.textures = [Data([0,1])] },
            { $0.pbr?.normals = Array(repeating: 0, count: 12) }
        ]
        for mutate in invalid {
            var broken = mesh
            mutate(&broken)
            #expect(throws: MeshPBRError.self) { try MeshExport.writeUSDZ(broken, to: url) }
        }
        #expect(try Data(contentsOf: url) == png)
    }

    @Test func geometryOnlyAndLegacyColorsStillUseLegacyLayer() throws {
        var value = mesh
        value.pbr = nil
        let colored = try package(value).0
        #expect(colored.contains("primvars:displayColor"))
        #expect(!colored.contains("UsdPreviewSurface"))
        value.vertexColors = nil
        #expect(try !package(value).0.contains("displayColor"))
    }
}

extension PBRTests {
    @Test func vertexFactorsAndMultipleStreamChunks() throws {
        let count = 12_000
        let material = PBRMaterial(alphaMode: .blend, baseColorFactor: SIMD3(0.25, 1, 1),
                                   opacityFactor: 0.5, metallicFactor: 0.5, occlusionStrength: 0.5)
        let value = Mesh(positions: mesh.positions, faces: Array(repeating: mesh.faces, count: count).flatMap { $0 },
                         vertexColors: mesh.vertexColors,
                         pbr: MeshPBR(materials: [material], metallic: [0, 0.5, 1, 0], opacity: [1, 0.5, 0, 1],
                                      occlusion: [0, 0.5, 1, 0]))
        let (layer, _) = try package(value)
        #expect(layer.utf8.count > 262144)
        #expect(layer.contains("primvars:displayColor_0 = [(0.25, 0.0, 0.0)"))
        #expect(layer.contains("primvars:displayOpacity_0 = [0.5, 0.25, 0.0, 0.5]"))
        #expect(layer.contains("primvars:metallic_0 = [0.0, 0.25, 0.5, 0.0]"))
        #expect(layer.contains("primvars:occlusion_0 = [0.5, 0.75, 1.0, 0.5]"))
        #expect(layer.contains("UsdPreviewSurface"))
    }
}
