import Foundation
import zlib

/// Stream stored ZIP entries. Backpatch local headers so readers never need data descriptors.
final class PBRArchive {
    private let file: FileHandle
    private var central = Data()
    private var offset = 0
    private var crc: UInt32 = 0
    private var text = ""

    private init(_ file: FileHandle) { self.file = file }

    static func write(to url: URL, textures: [Data], layer: (PBRArchive) throws -> Void) throws {
        guard textures.count < Int(UInt16.max) - 1 else { throw MeshPBRError.archiveTooLarge }
        let fm = FileManager.default
        let directory = url.deletingLastPathComponent()
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        let temp = directory.appendingPathComponent(UUID().uuidString)
        try Data().write(to: temp, options: .withoutOverwriting)
        defer { try? fm.removeItem(at: temp) }
        let handle = try FileHandle(forWritingTo: temp)
        defer { try? handle.close() }
        let archive = PBRArchive(handle)
        try archive.entry("mesh.usda") {
            try layer(archive)
            try archive.flush()
        }
        for (index, data) in textures.enumerated() {
            try archive.entry("textures/t\(index).png") { try archive.payload(data) }
        }
        let start = UInt32(archive.offset)
        let size = UInt32(archive.central.count)
        USDZArchive.appendEnd(&archive.central, count: UInt16(textures.count + 1), centralSize: size, centralOffset: start)
        try archive.write(archive.central)
        try handle.close()
        if fm.fileExists(atPath: url.path) {
            _ = try fm.replaceItemAt(url, withItemAt: temp)
        } else {
            try fm.moveItem(at: temp, to: url)
        }
    }

    private func entry(_ name: String, body: () throws -> Void) throws {
        let filename = Data(name.utf8)
        let start = offset
        var padding = (64 - (start + 30 + filename.count) % 64) % 64
        if padding > 0 && padding < 4 { padding += 64 }
        var extra = Data(count: padding)
        if padding > 0 {
            extra[0] = 0x86
            extra[1] = 0x19
            extra[2] = UInt8(padding - 4)
        }
        try write(Data(count: 30 + filename.count + padding))
        let begin = offset
        crc = 0
        try body()
        let size = UInt32(offset - begin)
        var header = Data()
        USDZArchive.appendLocalHeader(&header, name: filename, extra: extra, crc: crc, size: size)
        try file.seek(toOffset: UInt64(start))
        try file.write(contentsOf: header)
        try file.seek(toOffset: UInt64(offset))
        USDZArchive.appendCentralHeader(&central, name: filename, extra: Data(), crc: crc,
                                         size: size, localOffset: UInt32(start))
    }

    private func write(_ data: Data) throws {
        guard data.count < Int(UInt32.max) - offset else { throw MeshPBRError.archiveTooLarge }
        try file.write(contentsOf: data)
        offset += data.count
    }

    private func payload(_ data: Data) throws {
        try write(data)
        crc = data.withUnsafeBytes { bytes in
            UInt32(zlib.crc32(uLong(crc), bytes.bindMemory(to: UInt8.self).baseAddress, uInt(bytes.count)))
        }
    }

    func append(_ s: String) throws {
        text += s
        if text.utf8.count >= 262144 { try flush() }
    }

    private func flush() throws {
        try payload(Data(text.utf8))
        text.removeAll(keepingCapacity: true)
    }

    func array(_ declaration: String, count: Int, interpolation: String? = nil,
               element: (Int) throws -> String?) throws {
        try append("        \(declaration) = [")
        var first = true
        for i in 0..<count {
            guard let value = try element(i) else { continue }
            if !first { try append(", ") }
            try append(value)
            first = false
        }
        try append("]")
        if let interpolation { try append(" (interpolation = \"\(interpolation)\")") }
        try append("\n")
    }
}
