import Foundation

/// Settings live in ~/Library/Application Support/Second Listen/settings.json.
/// Unknown keys are ignored, missing keys get defaults, so the file can be edited by hand.
struct Settings: Codable, Equatable {
    // The installed bundle still uses the engine from the checkout it was built in.
    static let defaultRoot = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent() // SecondListen
        .deletingLastPathComponent() // Sources
        .deletingLastPathComponent() // app
        .deletingLastPathComponent().path
    static let dataRoot = ProcessInfo.processInfo.environment["SECOND_LISTEN_DATA"].map {
        ($0 as NSString).expandingTildeInPath
    } ?? NSHomeDirectory() + "/data/second-listen"

    /// e.g. "option+space", "ctrl+shift+d", "cmd+option+f5"
    var hotkey = "option+space"
    var engineURL = "http://127.0.0.1:8766"
    /// Full command to start the engine. Empty = automatic:
    /// [enginePython, <projectRoot>/engine/server.py]
    var engineCommand: [String] = []
    var enginePython = defaultRoot + "/.venv/bin/python"
    var projectRoot = defaultRoot
    /// Where the engine saves sessions (used by "Open Sessions Folder").
    var sessionsFolder = dataRoot + "/dictation"
    /// Highlight words whose uncertainty is at least this many bits ...
    var uncertaintyThreshold = 1.0
    /// ... but at most this many per phrase.
    var maxHighlightsPerPhrase = 3
    /// Hide the overlay after this many idle seconds once dictation finished (0 = never).
    var autoHideSeconds = 12.0

    var autoPaste = false
    var microphone = ""
    var vocabulary = ""
    var model = EngineConfiguration()
    var recentCount = 5
    var reviewHotkey = "ctrl+option+r"

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = Settings()
        autoPaste = (try? c.decode(Bool.self, forKey: .autoPaste)) ?? false
        microphone = (try? c.decode(String.self, forKey: .microphone)) ?? ""
        vocabulary = (try? c.decode(String.self, forKey: .vocabulary)) ?? ""
        model = (try? c.decode(EngineConfiguration.self, forKey: .model)) ?? d.model
        recentCount = (try? c.decode(Int.self, forKey: .recentCount)) ?? d.recentCount
        reviewHotkey = (try? c.decode(String.self, forKey: .reviewHotkey)) ?? d.reviewHotkey
        hotkey = (try? c.decodeIfPresent(String.self, forKey: .hotkey)) ?? nil ?? d.hotkey
        engineURL = (try? c.decodeIfPresent(String.self, forKey: .engineURL)) ?? nil ?? d.engineURL
        engineCommand = (try? c.decodeIfPresent([String].self, forKey: .engineCommand)) ?? nil ?? d.engineCommand
        enginePython = (try? c.decodeIfPresent(String.self, forKey: .enginePython)) ?? nil ?? d.enginePython
        projectRoot = (try? c.decodeIfPresent(String.self, forKey: .projectRoot)) ?? nil ?? d.projectRoot
        sessionsFolder = (try? c.decodeIfPresent(String.self, forKey: .sessionsFolder)) ?? nil ?? d.sessionsFolder
        uncertaintyThreshold = (try? c.decodeIfPresent(Double.self, forKey: .uncertaintyThreshold)) ?? nil ?? d.uncertaintyThreshold
        maxHighlightsPerPhrase = (try? c.decodeIfPresent(Int.self, forKey: .maxHighlightsPerPhrase)) ?? nil ?? d.maxHighlightsPerPhrase
        autoHideSeconds = (try? c.decodeIfPresent(Double.self, forKey: .autoHideSeconds)) ?? nil ?? d.autoHideSeconds
    }

    /// The command actually used to start the engine.
    var resolvedEngineCommand: [String] {
        if !engineCommand.isEmpty { return engineCommand }
        var args = [enginePython, projectRoot + "/engine/server.py"]
        if let root = Self.runtime {
            args = [root + "/python/bin/python3.12", "-IB", root + "/engine/server.py"]
        }
        args += ["--sessions-folder", sessionsFolder]
        if let port = URL(string: engineURL)?.port { args += ["--port", String(port)] }
        return args + model.arguments
    }

    static var runtime: String? {
        guard let url = Bundle.main.resourceURL?.appendingPathComponent("Runtime"),
              FileManager.default.fileExists(atPath: url.appendingPathComponent("engine/server.py").path) else { return nil }
        return url.path
    }

    static var directory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Second Listen", isDirectory: true)
    }
    static var fileURL: URL { directory.appendingPathComponent("settings.json") }

    static func load() -> Settings {
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        if let data = try? Data(contentsOf: fileURL), let s = try? JSONDecoder().decode(Settings.self, from: data) {
            return s
        }
        let s = Settings()
        if !FileManager.default.fileExists(atPath: fileURL.path) { try? s.save() }
        return s
    }

    func save() throws {
        try FileManager.default.createDirectory(at: Settings.directory, withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try enc.encode(self).write(to: Settings.fileURL, options: .atomic)
    }
}

/// Splits a command line into words, honouring "double" and 'single' quotes.
func splitCommandLine(_ s: String) -> [String] { parseCommand(s) ?? [] }

func parseCommand(_ s: String) -> [String]? {
    var out: [String] = [], cur = "", quote: Character? = nil, has = false
    for ch in s {
        if let q = quote {
            if ch == q { quote = nil } else { cur.append(ch) }
        } else if ch == "\"" || ch == "'" {
            quote = ch; has = true
        } else if ch.isWhitespace {
            if has || !cur.isEmpty { out.append(cur); cur = ""; has = false }
        } else { cur.append(ch) }
    }
    guard quote == nil else { return nil }
    if has || !cur.isEmpty { out.append(cur) }
    return out
}

func joinCommandLine(_ a: [String]) -> String {
    a.map { word in
        if !word.isEmpty && !word.contains(where: { $0.isWhitespace || $0 == "'" || $0 == "\"" }) { return word }
        return "'" + word.replacingOccurrences(of: "'", with: "'\"'\"'") + "'"
    }.joined(separator: " ")
}

/// Logs to the unified log and to ~/Library/Application Support/Second Listen/app.log (trimmed at 1 MB).
func appLog(_ s: String) {
    NSLog("%@", s)
    let url = Settings.directory.appendingPathComponent("app.log")
    let line = Data("\(ISO8601DateFormatter().string(from: Date())) \(s)\n".utf8)
    if let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
       (attrs[.size] as? Int ?? 0) > 1_000_000 { try? FileManager.default.removeItem(at: url) }
    if let fh = try? FileHandle(forWritingTo: url) {
        fh.seekToEndOfFile(); fh.write(line); try? fh.close()
    } else {
        try? line.write(to: url)
    }
}

extension Settings {
    func launchChanged(from other: Settings) -> Bool {
        engineURL != other.engineURL || enginePython != other.enginePython ||
        projectRoot != other.projectRoot || sessionsFolder != other.sessionsFolder || engineCommand != other.engineCommand
    }
}
