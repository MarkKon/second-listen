import Foundation

enum ModelPreset: String, CaseIterable {
    case light = "Light", balanced = "Balanced", quality = "Max Quality"

    var icon: String {
        switch self {
        case .light: "leaf"
        case .balanced: "scale.3d"
        case .quality: "waveform.badge.magnifyingglass"
        }
    }

    var detail: String {
        switch self {
        case .light: "Nano only"
        case .balanced: "4-bit check"
        case .quality: "6-bit check"
        }
    }

    var estimate: String {
        switch self {
        case .light: "≈ 0.5 GiB"
        case .balanced: "≈ 1.6 GiB"
        case .quality: "≈ 2.1 GiB"
        }
    }
}

struct EngineConfiguration: Codable, Equatable {
    var version: String?
    var nanoBits = 8
    var check = true
    var checkBits = 4
    var context = 20.0
    var revise = true
    var join = true
    var refresh = 150
    var cache = 128

    enum CodingKeys: String, CodingKey {
        case version, nanoBits = "nano_bits", check, checkBits = "check_bits", context = "context_s"
        case revise, join, refresh = "redecode_ms", cache = "cache_limit_mb"
    }

    var preset: ModelPreset? {
        guard nanoBits == 8 else { return nil }
        if !check { return .light }
        return checkBits == 4 ? .balanced : checkBits == 6 ? .quality : nil
    }

    mutating func select(_ preset: ModelPreset) {
        nanoBits = 8
        check = preset != .light
        if check { checkBits = preset == .quality ? 6 : 4 }
    }

    static func precision(_ n: Int) -> String { n == 16 ? "BF16" : "\(n)-bit" }

    var summary: String {
        "Nano \(Self.precision(nanoBits))" + (check ? "  ·  2B \(Self.precision(checkBits))" : " only")
    }

    var arguments: [String] {
        var a = ["--nano-bits", String(nanoBits), "--check-bits", String(checkBits),
                 "--context-s", String(context), "--redecode-ms", String(refresh), "--cache-limit-mb", String(cache)]
        if let version { a += ["--version", version] }
        if !check { a.append("--no-check") }
        if !join { a.append("--no-join") }
        if !revise { a.append("--no-revise") }
        return a
    }
}

struct EngineStats: Decodable {
    struct Memory: Decodable {
        let active, cache, peak, rss: Int
        enum CodingKeys: String, CodingKey {
            case active = "mlx_active_mb", cache = "mlx_cache_mb", peak = "mlx_peak_mb", rss = "rss_mb"
        }
    }
    let memory: Memory?
}
