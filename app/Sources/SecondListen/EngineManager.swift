import Foundation
import Combine

/// Knows whether the engine answers, and starts it if nothing listens on the port.
/// It stops the engine on quit only if this app started it.
@MainActor
final class EngineManager: ObservableObject {
    enum Status: Equatable {
        case unknown, loading(String), ready, down(String)

        var isReady: Bool { self == .ready }
        var text: String {
            switch self {
            case .unknown: return "Engine: checking…"
            case .loading(let s): return "Engine: \(s)"
            case .ready: return "Engine: ready"
            case .down(let s): return "Engine: \(s)"
            }
        }
    }

    @Published private(set) var status: Status = .unknown {
        didSet {
            updateConfiguration()
            if status != oldValue { appLog("Second Listen: \(status.text)"); onChange?() }
        }
    }
    @Published private(set) var live: EngineConfiguration?
    @Published private(set) var memory: EngineStats.Memory?
    @Published private(set) var loadingCheck = false
    @Published private(set) var applying = false
    @Published private(set) var pending = false
    @Published private(set) var problem: String?
    @Published var recording = false {
        didSet { if !recording { applyWhenReady() } }
    }
    private var readingStats = false
    private var version = 0

    func readStats() async {
        guard status.isReady, !readingStats else { return }
        readingStats = true
        defer { readingStats = false }
        let result = try? await client.stats()
        memory = status.isReady ? result?.memory : nil
    }

    private func updateConfiguration() {
        guard status.isReady else {
            loadingCheck = false
            live = nil
            memory = nil
            return
        }
        if !applying {
            live = client.runningConfig
            loadingCheck = live?.check == true && !client.checkReady && client.loadError == nil
            if !pending {
                if let error = client.loadError { problem = error }
                else if live == settings.model { problem = nil }
            }
        }
        applyWhenReady()
    }

    func requestConfiguration() {
        pending = true
        problem = nil
        applyWhenReady()
    }

    private func applyWhenReady() {
        guard pending, !applying, status.isReady else { return }
        let desired = settings.model
        if recording && (live?.nanoBits != desired.nanoBits || live?.version != desired.version) { return }
        applying = true
        version += 1
        Task { @MainActor in
            do {
                live = try await client.configure(desired)
                problem = nil
                pending = false
            } catch EngineError.http(409, _) {
                // A recording started during warm-up. Retry at the next idle health check.
            } catch {
                if case EngineError.http(404, _) = error {
                    problem = "This engine needs an update to switch models."
                } else {
                    problem = error.localizedDescription
                }
                pending = false
            }
            version += 1
            loadingCheck = false
            applying = false
            if settings.model != desired { requestConfiguration() }
            await readStats()
        }
    }

    var onChange: (() -> Void)?
    var settings: Settings
    let client: EngineClient
    private var process: Process?
    private var ensuring = false
    private var monitorTimer: Timer?
    let logURL: URL

    var startedByUs: Bool { process?.isRunning == true }

    init(settings: Settings, client: EngineClient) {
        self.settings = settings
        self.client = client
        let port = URL(string: client.base)?.port ?? 8766
        logURL = Settings.directory.appendingPathComponent(port == 8766 ? "engine.log" : "engine-\(port).log")
    }

    /// Check health; if nothing listens, start the engine; then wait until it is ready.
    func ensureRunning() {
        guard !ensuring else { return }
        ensuring = true
        Task { @MainActor in
            defer { ensuring = false }
            var spawned = false
            let deadline = Date().addingTimeInterval(240)
            while Date() < deadline {
                switch await client.health() {
                case .ready:
                    status = .ready
                    return
                case .loading(let s):
                    status = .loading(s.map { "loading model… (\($0))" } ?? "loading model…")
                case .down:
                    if let p = process, !p.isRunning {
                        status = .down("engine exited (code \(p.terminationStatus)), see \(logURL.lastPathComponent)")
                        process = nil
                        return
                    }
                    if !spawned && process == nil {
                        spawned = true
                        if let err = spawn() { status = .down(err); return }
                    }
                    status = .loading(spawned ? "starting engine, loading model…" : "waiting for engine…")
                }
                try? await Task.sleep(nanoseconds: 500_000_000)
            }
            status = .down("engine did not become ready in 4 minutes")
        }
    }

    /// Light periodic check that only updates the status (it never spawns; that happens on launch
    /// and when dictation starts, so a restart by someone else is not raced).
    func startMonitor() {
        monitorTimer?.invalidate()
        monitorTimer = Timer.scheduledTimer(withTimeInterval: 5, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self, !self.ensuring else { return }
                let version = self.version
                let health = await self.client.health()
                guard version == self.version, !self.ensuring else { return }
                switch health {
                case .ready: self.status = .ready
                case .loading(let s): self.status = .loading(s.map { "loading model… (\($0))" } ?? "loading model…")
                case .down: self.status = .down("not running")
                }
            }
        }
    }

    private func spawn() -> String? {
        if settings.engineCommand.isEmpty {
            guard let url = URL(string: settings.engineURL), url.scheme == "http",
                  ["127.0.0.1", "localhost"].contains(url.host ?? ""), url.port != nil,
                  url.path.isEmpty || url.path == "/" else {
                return "configured server unavailable"
            }
        }
        let cmd = settings.resolvedEngineCommand
        guard let exe = cmd.first, FileManager.default.isExecutableFile(atPath: exe) else {
            return "engine command not executable: \(cmd.first ?? "(empty)")"
        }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: exe)
        p.arguments = Array(cmd.dropFirst())
        if let script = cmd.last(where: { $0.hasSuffix(".py") }) {
            p.currentDirectoryURL = URL(fileURLWithPath: script).deletingLastPathComponent()
        }
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        p.environment = env
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        if let fh = try? FileHandle(forWritingTo: logURL) {
            fh.write(Data("--- \(Date()) \(joinCommandLine(cmd))\n".utf8))
            p.standardOutput = fh
            p.standardError = fh
        }
        do { try p.run() } catch { return "could not start engine: \(error.localizedDescription)" }
        process = p
        appLog("Second Listen: started engine pid \(p.processIdentifier): \(joinCommandLine(cmd))")
        return nil
    }

    /// Stop the engine, but only if we started it.
    func shutdown() {
        guard let p = process, p.isRunning else { return }
        p.terminate()
        let deadline = Date().addingTimeInterval(3)
        while p.isRunning && Date() < deadline { usleep(50_000) }
        if p.isRunning { kill(p.processIdentifier, SIGKILL) }
        process = nil
    }
}
