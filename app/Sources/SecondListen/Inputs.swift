import AppKit
import AVFoundation
import CoreAudio

enum Inputs {
    static let models = URL(fileURLWithPath: Settings.dataRoot).appendingPathComponent("models")
    static var versions: [String] {
        let folders = (try? FileManager.default.contentsOfDirectory(at: models, includingPropertiesForKeys: nil)) ?? []
        return folders.filter { url in
            url.lastPathComponent != "base" &&
            url.lastPathComponent.range(of: "^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$", options: .regularExpression) != nil &&
            ["model.safetensors", "config.json", "tokenizer.json", "alignment_tokenizer/tokenizer.json"]
                .allSatisfy { FileManager.default.fileExists(atPath: url.appendingPathComponent($0).path) }
        }.map(\.lastPathComponent).sorted()
    }

    static func openModels() {
        try? FileManager.default.createDirectory(at: models, withIntermediateDirectories: true)
        NSWorkspace.shared.open(models)
    }

    struct Device {
        let id: AudioDeviceID
        let uid, name: String
    }

    static var devices: [Device] {
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        let system = AudioObjectID(kAudioObjectSystemObject)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(system, &address, 0, nil, &size) == noErr, size > 0 else { return [] }
        var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(system, &address, 0, nil, &size, &ids) == noErr else { return [] }
        return ids.compactMap { id in
            var streams = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams,
                mScope: kAudioDevicePropertyScopeInput, mElement: kAudioObjectPropertyElementMain)
            guard AudioObjectGetPropertyDataSize(id, &streams, 0, nil, &size) == noErr, size > 0 else { return nil }
            func string(_ selector: AudioObjectPropertySelector) -> String? {
                var value: Unmanaged<CFString>?
                var length = UInt32(MemoryLayout.size(ofValue: value))
                address.mSelector = selector
                guard AudioObjectGetPropertyData(id, &address, 0, nil, &length, &value) == noErr else { return nil }
                return value?.takeRetainedValue() as String?
            }
            guard let uid = string(kAudioDevicePropertyDeviceUID), let name = string(kAudioObjectPropertyName) else { return nil }
            return Device(id: id, uid: uid, name: name)
        }
    }

    static func select(_ uid: String, on engine: AVAudioEngine) throws {
        var id = devices.first { $0.uid == uid }?.id ?? 0
        let size = UInt32(MemoryLayout.size(ofValue: id))
        if uid.isEmpty {
            var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultInputDevice,
                mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
            var length = size
            AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &length, &id)
        }
        guard id != 0, let unit = engine.inputNode.audioUnit,
              AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &id, size) == noErr
        else { throw NSError(domain: "SecondListen", code: 2, userInfo: [NSLocalizedDescriptionKey: "Selected microphone unavailable. Check Settings."]) }
    }
}
