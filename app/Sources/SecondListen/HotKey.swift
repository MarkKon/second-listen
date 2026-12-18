import AppKit
import Carbon.HIToolbox

/// A global shortcut via Carbon RegisterEventHotKey (needs no Accessibility permission).
final class HotKey {
    struct Spec {
        let keyCode: UInt32
        let modifiers: UInt32
        let display: String
    }

    private static var actions: [UInt32: () -> Void] = [:]
    private static var handlerInstalled = false
    private static var nextID: UInt32 = 1

    private var ref: EventHotKeyRef?
    private let id: UInt32
    let spec: Spec

    enum Failure: LocalizedError {
        case invalid(String), taken(String), os(OSStatus)
        var errorDescription: String? {
            switch self {
            case .invalid(let s): return "Can't read shortcut “\(s)”. Use e.g. option+space or ctrl+shift+d."
            case .taken(let s): return "\(s) is already used by another app."
            case .os(let st): return "Could not register the shortcut (error \(st))."
            }
        }
    }

    init(_ string: String, action: @escaping () -> Void) throws {
        guard let spec = HotKey.parse(string) else { throw Failure.invalid(string) }
        self.spec = spec
        HotKey.installHandler()
        id = HotKey.nextID
        HotKey.nextID += 1
        var r: EventHotKeyRef?
        let st = RegisterEventHotKey(spec.keyCode, spec.modifiers,
                                     EventHotKeyID(signature: OSType(0x534C_534E), id: id),
                                     GetApplicationEventTarget(), 0, &r)
        if st == eventHotKeyExistsErr { throw Failure.taken(spec.display) }
        if st != noErr { throw Failure.os(st) }
        ref = r
        HotKey.actions[id] = action
    }

    deinit {
        if let ref { UnregisterEventHotKey(ref) }
        HotKey.actions[id] = nil
    }

    private static func installHandler() {
        guard !handlerInstalled else { return }
        handlerInstalled = true
        var type = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        InstallEventHandler(GetApplicationEventTarget(), { _, event, _ -> OSStatus in
            var hk = EventHotKeyID()
            GetEventParameter(event, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID),
                              nil, MemoryLayout<EventHotKeyID>.size, nil, &hk)
            let id = hk.id
            DispatchQueue.main.async { HotKey.actions[id]?() }
            return noErr
        }, 1, &type, nil, nil)
    }

    static func parse(_ s: String) -> Spec? {
        let parts = s.lowercased().split(separator: "+").map { $0.trimmingCharacters(in: .whitespaces) }
        guard let key = parts.last, let code = keyCodes[key] else { return nil }
        var mods: UInt32 = 0
        for m in parts.dropLast() {
            switch m {
            case "ctrl", "control", "⌃": mods |= UInt32(controlKey)
            case "opt", "option", "alt", "⌥": mods |= UInt32(optionKey)
            case "shift", "⇧": mods |= UInt32(shiftKey)
            case "cmd", "command", "⌘": mods |= UInt32(cmdKey)
            default: return nil
            }
        }
        var d = ""
        if mods & UInt32(controlKey) != 0 { d += "⌃" }
        if mods & UInt32(optionKey) != 0 { d += "⌥" }
        if mods & UInt32(shiftKey) != 0 { d += "⇧" }
        if mods & UInt32(cmdKey) != 0 { d += "⌘" }
        d += key.count == 1 ? key.uppercased() : key.prefix(1).uppercased() + key.dropFirst()
        return Spec(keyCode: code, modifiers: mods, display: d)
    }

    /// Turns a key event (from the settings recorder) into a spec string like "option+space".
    static func string(from e: NSEvent) -> String? {
        guard let name = keyCodes.first(where: { $0.value == UInt32(e.keyCode) })?.key else { return nil }
        var parts: [String] = []
        let f = e.modifierFlags
        if f.contains(.control) { parts.append("ctrl") }
        if f.contains(.option) { parts.append("option") }
        if f.contains(.shift) { parts.append("shift") }
        if f.contains(.command) { parts.append("cmd") }
        let isFKey = name.hasPrefix("f") && name.count > 1
        if parts.isEmpty && !isFKey { return nil }    // a bare letter would block typing
        return (parts + [name]).joined(separator: "+")
    }

    static let keyCodes: [String: UInt32] = {
        var m: [String: UInt32] = [
            "a": kVK_ANSI_A, "b": kVK_ANSI_B, "c": kVK_ANSI_C, "d": kVK_ANSI_D, "e": kVK_ANSI_E, "f": kVK_ANSI_F,
            "g": kVK_ANSI_G, "h": kVK_ANSI_H, "i": kVK_ANSI_I, "j": kVK_ANSI_J, "k": kVK_ANSI_K, "l": kVK_ANSI_L,
            "m": kVK_ANSI_M, "n": kVK_ANSI_N, "o": kVK_ANSI_O, "p": kVK_ANSI_P, "q": kVK_ANSI_Q, "r": kVK_ANSI_R,
            "s": kVK_ANSI_S, "t": kVK_ANSI_T, "u": kVK_ANSI_U, "v": kVK_ANSI_V, "w": kVK_ANSI_W, "x": kVK_ANSI_X,
            "y": kVK_ANSI_Y, "z": kVK_ANSI_Z,
            "0": kVK_ANSI_0, "1": kVK_ANSI_1, "2": kVK_ANSI_2, "3": kVK_ANSI_3, "4": kVK_ANSI_4,
            "5": kVK_ANSI_5, "6": kVK_ANSI_6, "7": kVK_ANSI_7, "8": kVK_ANSI_8, "9": kVK_ANSI_9,
            "space": kVK_Space, "return": kVK_Return, "enter": kVK_Return, "keypadenter": kVK_ANSI_KeypadEnter, "tab": kVK_Tab, "escape": kVK_Escape,
            "delete": kVK_Delete, "`": kVK_ANSI_Grave, "-": kVK_ANSI_Minus, "=": kVK_ANSI_Equal,
            "[": kVK_ANSI_LeftBracket, "]": kVK_ANSI_RightBracket, ";": kVK_ANSI_Semicolon, "'": kVK_ANSI_Quote,
            ",": kVK_ANSI_Comma, ".": kVK_ANSI_Period, "/": kVK_ANSI_Slash, "\\": kVK_ANSI_Backslash,
            "left": kVK_LeftArrow, "right": kVK_RightArrow, "up": kVK_UpArrow, "down": kVK_DownArrow,
        ].mapValues { UInt32($0) }
        let f = [kVK_F1, kVK_F2, kVK_F3, kVK_F4, kVK_F5, kVK_F6, kVK_F7, kVK_F8, kVK_F9, kVK_F10,
                 kVK_F11, kVK_F12, kVK_F13, kVK_F14, kVK_F15, kVK_F16, kVK_F17, kVK_F18, kVK_F19]
        for (i, c) in f.enumerated() { m["f\(i + 1)"] = UInt32(c) }
        return m
    }()
}
