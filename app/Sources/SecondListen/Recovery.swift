import Foundation

/// A failed take is for manual recovery only, outside the training folder.
enum Recovery {
    static let directory = Settings.directory.appendingPathComponent("Recovery")

    static func write(_ pcm: Data, text: String) throws {
        let folder = directory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        var wav = Data()
        func field<T: FixedWidthInteger>(_ x: T) {
            withUnsafeBytes(of: x.littleEndian) { wav.append(contentsOf: $0) }
        }
        wav.append(contentsOf: "RIFF".utf8)
        field(UInt32(36 + pcm.count))
        wav.append(contentsOf: "WAVEfmt ".utf8)
        field(UInt32(16))
        field(UInt16(1)); field(UInt16(1))
        field(UInt32(16000)); field(UInt32(32000))
        field(UInt16(2)); field(UInt16(16))
        wav.append(contentsOf: "data".utf8)
        field(UInt32(pcm.count))
        wav.append(pcm)
        try wav.write(to: folder.appendingPathComponent("audio.wav"), options: .atomic)
        try text.write(to: folder.appendingPathComponent("transcript.txt"), atomically: true, encoding: .utf8)
        appLog("Second Listen: recovery in \(folder.path)")
    }
}
