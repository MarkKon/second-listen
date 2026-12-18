import Foundation

struct SecondOpinion: Decodable {
    var model: String?
    var text: String?
    var disagree: [Int]?
}

struct Segment: Decodable {
    var id: Int
    var start: Double?
    var end: Double?
    var text: String
    var final: Bool
    var unc: [Double]?
    var edited: Bool
    var check: SecondOpinion?

    enum CodingKeys: String, CodingKey { case id, start, end, text, final, unc, edited, check }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(Int.self, forKey: .id)
        start = (try? c.decodeIfPresent(Double.self, forKey: .start)) ?? nil
        end = (try? c.decodeIfPresent(Double.self, forKey: .end)) ?? nil
        text = ((try? c.decodeIfPresent(String.self, forKey: .text)) ?? nil) ?? ""
        final = ((try? c.decodeIfPresent(Bool.self, forKey: .final)) ?? nil) ?? false
        unc = (try? c.decodeIfPresent([Double].self, forKey: .unc)) ?? nil
        edited = ((try? c.decodeIfPresent(Bool.self, forKey: .edited)) ?? nil) ?? false
        check = (try? c.decodeIfPresent(SecondOpinion.self, forKey: .check)) ?? nil
    }

    /// Words exactly as Python's str.split() would give them (unc and check indices refer to these).
    var words: [String] { text.split(whereSeparator: { $0.isWhitespace }).map(String.init) }
}

struct SessionState: Decodable {
    var id: String
    var seconds: Double
    var stopped: Bool
    var done: Bool
    var segments: [Segment]
    var decodeMs: Double?
    var checksPending: Int

    enum CodingKeys: String, CodingKey { case id, seconds, stopped, done, segments, checksPending = "checks_pending", decodeMs = "decode_ms" }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        seconds = ((try? c.decodeIfPresent(Double.self, forKey: .seconds)) ?? nil) ?? 0
        stopped = ((try? c.decodeIfPresent(Bool.self, forKey: .stopped)) ?? nil) ?? false
        done = ((try? c.decodeIfPresent(Bool.self, forKey: .done)) ?? nil) ?? false
        segments = ((try? c.decodeIfPresent([Segment].self, forKey: .segments)) ?? nil) ?? []
        checksPending = (try? c.decode(Int.self, forKey: .checksPending)) ?? 0
        decodeMs = (try? c.decodeIfPresent(Double.self, forKey: .decodeMs)) ?? nil
    }

    var fullText: String {
        segments.map { $0.text.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }.joined(separator: " ")
    }
}

enum EngineError: LocalizedError {
    case notRunning
    case http(Int, String)
    case bad(String)

    var errorDescription: String? {
        switch self {
        case .notRunning: return "Engine not reachable"
        case .http(let code, let msg): return "Engine error \(code): \(msg)"
        case .bad(let msg): return msg
        }
    }
}

enum Health { case ready, loading(String?), down }

/// Thin client for the engine's HTTP API. All calls are async and throw EngineError.
final class EngineClient {
    var base: String
    /// Optional engine features, read from /api/health.
    private(set) var runningConfig: EngineConfiguration?
    private(set) var checkReady = false
    private(set) var loadError: String?
    var canMerge = false
    var canType = false
    private let session: URLSession

    init(base: String) {
        self.base = base.hasSuffix("/") ? String(base.dropLast()) : base
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 20
        c.requestCachePolicy = .reloadIgnoringLocalCacheData
        c.httpMaximumConnectionsPerHost = 4
        session = URLSession(configuration: c)
    }

    private func call(_ method: String, _ path: String, body: Data? = nil, contentType: String = "application/json",
                      timeout: TimeInterval = 20) async throws -> (Data, Int) {
        guard let url = URL(string: base + path) else { throw EngineError.bad("Bad engine URL \(base)") }
        var r = URLRequest(url: url, timeoutInterval: timeout)
        r.httpMethod = method
        if let body { r.httpBody = body; r.setValue(contentType, forHTTPHeaderField: "Content-Type") }
        do {
            let (d, resp) = try await session.data(for: r)
            return (d, (resp as? HTTPURLResponse)?.statusCode ?? 0)
        } catch let e as URLError where [.cannotConnectToHost, .networkConnectionLost, .cannotFindHost, .notConnectedToInternet].contains(e.code) {
            throw EngineError.notRunning
        } catch let e as URLError where e.code == .timedOut {
            throw EngineError.bad("Engine did not answer in time")
        }
    }

    private func json<T: Decodable>(_ method: String, _ path: String, body: Data? = nil, contentType: String = "application/json") async throws -> T {
        let (d, code) = try await call(method, path, body: body, contentType: contentType)
        guard code == 200 else {
            let msg = (try? JSONSerialization.jsonObject(with: d) as? [String: Any])?["error"] as? String
            throw EngineError.http(code, msg ?? String(decoding: d.prefix(200), as: UTF8.self))
        }
        do { return try JSONDecoder().decode(T.self, from: d) }
        catch { throw EngineError.bad("Unexpected answer from engine: \(error.localizedDescription)") }
    }

    private func jsonBody(_ o: [String: Any]) -> Data { (try? JSONSerialization.data(withJSONObject: o)) ?? Data("{}".utf8) }

    func health() async -> Health {
        do {
            let (d, code) = try await call("GET", "/api/health", timeout: 3)
            if code == 200 {
                let j = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any]
                runningConfig = (try? JSONDecoder().decode(Details.self, from: d))?.config
                if runningConfig?.version == "base" { runningConfig?.version = nil }
                checkReady = j?["check_ready"] as? Bool ?? false
                loadError = j?["error"] as? String
                canMerge = j?["merge"] as? Bool ?? false
                canType = j?["typed"] as? Bool ?? false
                if let ready = j?["ready"] as? Bool, !ready { return .loading(j?["status"] as? String) }
                return .ready
            }
            // Older engine without /api/health: it only listens once the model is loaded.
            let (_, c2) = try await call("GET", "/", timeout: 3)
            return c2 == 200 ? .ready : .loading("HTTP \(c2)")
        } catch EngineError.notRunning {
            return .down
        } catch {
            return .loading("busy")   // listening but slow: probably loading
        }
    }

    func stats() async throws -> EngineStats { try await json("GET", "/api/stats") }

    private struct Details: Decodable { let config: EngineConfiguration? }

    func configure(_ desired: EngineConfiguration) async throws -> EngineConfiguration {
        var request = desired
        if runningConfig?.version != nil && request.version == nil { request.version = "base" }
        var result: EngineConfiguration = try await json("POST", "/api/config", body: JSONEncoder().encode(request))
        if result.version == "base" { result.version = nil }
        runningConfig = result
        return result
    }

    func start() async throws -> SessionState { try await json("POST", "/api/start", body: Data("{}".utf8)) }

    func sendAudio(_ sid: String, _ pcm: Data) async throws -> SessionState {
        try await json("POST", "/api/audio/\(sid)", body: pcm, contentType: "application/octet-stream")
    }

    func state(_ sid: String) async throws -> SessionState { try await json("GET", "/api/state/\(sid)") }

    func stop(_ sid: String) async throws -> SessionState { try await json("POST", "/api/stop/\(sid)", body: Data("{}".utf8)) }

    func cancel(_ sid: String) async {
        // Older engines only know stop. Never leave a cancelled session recording.
        do {
            let (_, code) = try await call("POST", "/api/cancel/\(sid)", body: Data("{}".utf8))
            if code == 200 { return }
        } catch { }
        _ = try? await stop(sid)
    }

    func edit(_ sid: String, segment: Int, text: String) async throws -> SessionState {
        try await json("POST", "/api/edit/\(sid)", body: jsonBody(["segment": segment, "text": text]))
    }

    /// Replace several contiguous phrases by one phrase with `text` (engine feature "merge").
    func merge(_ sid: String, segments: [Int], text: String) async throws -> SessionState {
        try await json("POST", "/api/merge/\(sid)", body: jsonBody(["segments": segments, "text": text]))
    }

    /// Text typed after phrase `after` that has no audio (engine feature "typed"). Never a training label.
    func typed(_ sid: String, after: Int, text: String) async throws -> SessionState {
        try await json("POST", "/api/typed/\(sid)", body: jsonBody(["after_segment": after < 0 ? NSNull() as Any : after, "text": text]))
    }

    struct Saved: Decodable { var saved: String }
    func save(_ sid: String, verified: Bool) async throws -> String {
        let s: Saved = try await json("POST", "/api/save/\(sid)", body: jsonBody(["verified": verified]))
        return s.saved
    }

    func segmentAudio(_ sid: String, _ seg: Int, word: Int? = nil) async throws -> Data {
        let (d, code) = try await call("GET", "/api/segment/\(sid)/\(seg)" + (word.map { "/\($0)" } ?? ""))
        guard code == 200 else { throw EngineError.http(code, "no audio for this phrase") }
        return d
    }
}
