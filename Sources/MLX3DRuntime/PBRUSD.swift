import Foundation

private typealias RGB = SIMD3<Float>

private func tuple(_ v: RGB) -> String { "(\(v.x), \(v.y), \(v.z))" }

private func linear(_ value: Float) -> Float {
    value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4)
}

private func triple(_ values: [Float], _ i: Int) -> RGB {
    RGB(values[3*i], values[3*i+1], values[3*i+2])
}

enum PBRUSD {
    static func write(_ mesh: Mesh, _ pbr: MeshPBR, to url: URL, axis: MeshExportUpAxis) throws {
        try mesh.validatePBR()
        try PBRArchive.write(to: url, textures: pbr.textures) { out in
            try out.append("""
            #usda 1.0
            (
                defaultPrim = "Root"
                metersPerUnit = 1
                upAxis = "\(axis == .yUp ? "Y" : "Z")"
            )
            def Xform "Root" {
                def Mesh "Mesh" (
                    prepend apiSchemas = ["MaterialBindingAPI"]
                ) {
                    uniform token subdivisionScheme = "none"

            """)
            try out.array("int[] faceVertexCounts", count: mesh.faceCount) { _ in "3" }
            try out.array("int[] faceVertexIndices", count: mesh.faces.count) { String(mesh.faces[$0]) }
            func spatial(_ field: String, _ values: [Float], interpolation: String? = nil) throws {
                try out.array(field, count: mesh.vertexCount, interpolation: interpolation) { i in
                    let v = triple(values, i)
                    return tuple(axis == .yUp ? RGB(v.x, v.z, -v.y) : v)
                }
            }
            try spatial("point3f[] points", mesh.positions)
            if let normals = pbr.normals { try spatial("normal3f[] normals", normals, interpolation: "vertex") }
            if let uv = pbr.uvs {
                let values: [Float]
                let mode: String
                switch uv {
                case .vertex(let data): values = data; mode = "vertex"
                case .faceVarying(let data): values = data; mode = "faceVarying"
                }
                try out.array("texCoord2f[] primvars:st", count: values.count / 2, interpolation: mode) {
                    "(\(values[$0*2]), \(values[$0*2+1]))"
                }
            }
            if let ids = pbr.faceMaterials, pbr.materials.count > 1 {
                var subsets = Array(repeating: [Int32](), count: pbr.materials.count)
                guard mesh.faceCount <= Int(Int32.max) else { throw MeshPBRError.archiveTooLarge }
                for (i, id) in ids.enumerated() { subsets[Int(id)].append(Int32(i)) }
                try out.append("        uniform token subsetFamily:materialBind:familyType = \"partition\"\n")
                for (i, faces) in subsets.enumerated() where !faces.isEmpty {
                    try out.append("""
                            def GeomSubset "Faces\(i)" (
                                prepend apiSchemas = ["MaterialBindingAPI"]
                            ) {
                                uniform token elementType = "face"
                                uniform token familyName = "materialBind"
                                rel material:binding = </Root/M\(i)>

                    """)
                    try out.array("int[] indices", count: faces.count) { String(faces[$0]) }
                    try out.append("        }\n")
                }
            } else {
                try out.append("        rel material:binding = </Root/M0>\n")
            }

            // Shader descriptions remain small. Stream attribute arrays directly into the mesh.
            var primvars = Set<String>()
            var shaders = ""
            for (i, material) in pbr.materials.enumerated() {
                var graph = PreviewMaterial(index: i)
                try graph.configure(material, mesh, pbr, out, &primvars)
                shaders += graph.layer
            }
            try out.append("    }\n" + shaders + "}\n")
        }
    }
}

private struct PreviewMaterial {
    let index: Int
    private var nodes = ""
    private var inputs = ""
    private var usesUV = false
    private var path: String { "/Root/M\(index)" }

    init(index: Int) { self.index = index }

    var layer: String {
        """
            def Material "M\(index)" {
                token outputs:surface.connect = <\(path)/Surface.outputs:surface>
                def Shader "Surface" {
                    uniform token info:id = "UsdPreviewSurface"
        \(inputs)            token outputs:surface
                }
        \(nodes)    }

        """
    }

    private mutating func reader(_ name: String, variable: String, type: String) {
        nodes += """
                def Shader "\(name)" {
                    uniform token info:id = "UsdPrimvarReader_\(type)"
                    string inputs:varname = "\(variable)"
                    \(type) outputs:result
                }

        """
    }

    private mutating func texture(
        _ name: String, _ type: String, _ map: Int, output: String, scale: RGB,
        bias: RGB = .zero, srgb: Bool = false
    ) {
        if !usesUV {
            reader("UV", variable: "st", type: "float2")
            usesUV = true
        }
        let alpha = output == "a"
        inputs += "            \(type) inputs:\(name).connect = <\(path)/\(name).outputs:\(output)>\n"
        nodes += """
                def Shader "\(name)" {
                    uniform token info:id = "UsdUVTexture"
                    asset inputs:file = @textures/t\(map).png@
                    token inputs:sourceColorSpace = "\(srgb ? "sRGB" : "raw")"
                    token inputs:wrapS = "repeat"
                    token inputs:wrapT = "repeat"
                    float2 inputs:st.connect = <\(path)/UV.outputs:result>
                    float4 inputs:scale = (\(scale.x), \(scale.y), \(scale.z), \(alpha ? scale.x : 1))
                    float4 inputs:bias = (\(bias.x), \(bias.y), \(bias.z), \(alpha ? bias.x : 0))
                    \(output == "rgb" ? "float3" : "float") outputs:\(output)
                }

        """
    }

    private mutating func input(
        _ name: String, variable: String, color: Bool = false,
        map: Int?, channel: String, values: [Float]?, factor: RGB?, bias: Float = 0,
        out: PBRArchive, written: inout Set<String>
    ) throws {
        let type = color ? "color3f" : "float"
        let scale = factor ?? RGB(repeating: 1)
        if let map {
            texture(name, type, map, output: channel, scale: scale, bias: RGB(repeating: bias), srgb: color)
        } else if let values {
            let key = scale == RGB(repeating: 1) && bias == 0 ? variable : "\(variable)_\(index)"
            if written.insert(key).inserted {
                try out.array("\(type)[] primvars:\(key)", count: values.count / (color ? 3 : 1),
                              interpolation: "vertex") { i in
                    if !color { return String(values[i] * scale.x + bias) }
                    var rgb = triple(values, i)
                    if name == "diffuseColor" { rgb = RGB(linear(rgb.x), linear(rgb.y), linear(rgb.z)) }
                    rgb *= scale
                    guard rgb.x.isFinite && rgb.y.isFinite && rgb.z.isFinite else {
                        throw MeshPBRError.invalid("color product")
                    }
                    return tuple(rgb)
                }
            }
            reader(name, variable: key, type: color ? "float3" : "float")
            inputs += "            \(type) inputs:\(name).connect = <\(path)/\(name).outputs:result>\n"
        } else if let factor {
            inputs += "            \(type) inputs:\(name) = \(color ? tuple(factor) : String(factor.x))\n"
        }
    }

    mutating func configure(_ m: PBRMaterial, _ mesh: Mesh, _ p: MeshPBR, _ out: PBRArchive,
                            _ written: inout Set<String>) throws {
        try input("diffuseColor", variable: "displayColor", color: true, map: m.baseColorMap,
                  channel: "rgb", values: mesh.vertexColors, factor: m.baseColorFactor, out: out, written: &written)
        try input("emissiveColor", variable: "emissiveColor", color: true, map: m.emissiveMap,
                  channel: "rgb", values: p.emissive, factor: m.emissiveFactor, out: out, written: &written)
        let channels: [(String, PBRChannel?, [Float]?, Float?)] = [
            ("metallic", m.metallicMap, p.metallic, m.metallicFactor),
            ("roughness", m.roughnessMap, p.roughness, m.roughnessFactor),
            ("opacity", m.opacityMap, p.opacity, m.opacityFactor),
            ("occlusion", m.occlusionMap, p.occlusion, m.occlusionMap != nil || p.occlusion != nil ? m.occlusionStrength : nil)
        ]
        for (name, map, values, factor) in channels {
            if name == "opacity" && m.alphaMode == .opaque { continue }
            try input(name, variable: name == "opacity" ? "displayOpacity" : name, map: map?.texture,
                      channel: map?.component.rawValue ?? "r", values: values,
                      factor: factor.map { RGB(repeating: $0) }, bias: name == "occlusion" ? 1 - m.occlusionStrength : 0,
                      out: out, written: &written)
        }
        if case .mask(let cutoff) = m.alphaMode {
            inputs += "            float inputs:opacityThreshold = \(cutoff)\n"
        }
        if let map = m.normalMap {
            let n = RGB(m.normalScale, m.normalScale, 1)
            texture("normal", "normal3f", map, output: "rgb", scale: 2 * n, bias: -n)
        }
    }
}
