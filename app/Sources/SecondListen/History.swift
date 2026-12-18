import SwiftUI

struct Take: Identifiable {
    let id: URL
    let date, text, version: String
    let verified: Bool
    let duration: Double
    let changed, words, errors: Int

    private struct Record: Decodable {
        struct Phrase: Decodable { let id: Int; let text, model_text: String }
        struct Note: Decodable { let after_segment: Int?; let text: String }
        let segments: [Phrase]
        let typed: [Note]?
        let saved_at: String
        let version: String?
        let verified: Bool
        let duration: Double
    }

    init(folder: URL) throws {
        let data = try Data(contentsOf: folder.appendingPathComponent("session.json"))
        let record = try JSONDecoder().decode(Record.self, from: data)
        id = folder
        date = record.saved_at
        duration = record.duration
        version = record.version ?? "base"
        verified = record.verified
        let notes = Dictionary(grouping: record.typed ?? [], by: \.after_segment)
        var pieces = notes[nil]?.map(\.text) ?? []
        var count = 0, edits = 0, corrections = 0
        for phrase in record.segments {
            pieces.append(phrase.text)
            pieces += notes[phrase.id]?.map(\.text) ?? []
            if phrase.text != phrase.model_text { corrections += 1 }
            if verified {
                let reference = Self.tokens(phrase.text)
                count += reference.count
                edits += Self.distance(reference, Self.tokens(phrase.model_text))
            }
        }
        changed = corrections
        words = count
        errors = edits
        text = pieces.filter { !$0.isEmpty }.joined(separator: " ")
    }

    static func tokens(_ text: String) -> [String] {
        text.lowercased().split(whereSeparator: \.isWhitespace)
            .map { $0.filter { $0.isLetter || $0.isNumber } }.filter { !$0.isEmpty }
    }

    static func distance(_ a: [String], _ b: [String]) -> Int {
        if a == b { return 0 }
        var previous = Array(0...b.count)
        for (i, x) in a.enumerated() {
            var row = [i + 1]
            for (j, y) in b.enumerated() {
                row.append(min(previous[j] + (x == y ? 0 : 1), previous[j+1] + 1, row[j] + 1))
            }
            previous = row
        }
        return previous[b.count]
    }

    static func load(_ path: String) throws -> ([Take], Int) {
        let folders = try FileManager.default.contentsOfDirectory(at: URL(fileURLWithPath: path),
            includingPropertiesForKeys: nil, options: .skipsHiddenFiles)
        var skipped = 0
        let takes = folders.compactMap { folder -> Take? in
            guard FileManager.default.fileExists(atPath: folder.appendingPathComponent("session.json").path) else { return nil }
            do { return try Take(folder: folder) } catch { skipped += 1; return nil }
        }
        return (takes.sorted { $0.date > $1.date }, skipped)
    }
}

struct HistoryView: View {
    let path: String
    @State private var takes = [Take]()
    @State private var query = ""
    @State private var message = ""
    @State private var refresh = UUID()
    @State private var copied: URL?

    var body: some View {
        let verified = takes.filter(\.verified)
        let words = verified.map(\.words).reduce(0, +)
        let errors = verified.map(\.errors).reduce(0, +)
        HStack(spacing: 22) {
            metric("Saved takes", String(takes.count))
            metric("Verified audio", String(format: "%.1f min", verified.map(\.duration).reduce(0, +) / 60))
            metric("Changed phrases", String(takes.map(\.changed).reduce(0, +)))
            metric("Word error rate", words > 0 ? String(format: "%.1f%%", 100 * Double(errors) / Double(words)) : "—")
        }
        Text("Estimated against verified text only. Ignores case, punctuation and typed notes. Missed mistakes can make the rate look better.")
            .font(.caption).foregroundStyle(.secondary)
        HStack {
            TextField("Search local transcripts", text: $query).textFieldStyle(.roundedBorder)
            Button("Refresh", systemImage: "arrow.clockwise") { refresh = UUID() }
        }
        if !message.isEmpty { Text(message).foregroundStyle(.secondary) }
        LazyVStack(alignment: .leading, spacing: 15) {
            ForEach(takes.filter { query.isEmpty || $0.text.localizedCaseInsensitiveContains(query) }) { take in
                VStack(alignment: .leading, spacing: 7) {
                    HStack {
                        Text(take.date.prefix(16).replacingOccurrences(of: "T", with: " "))
                        Text(take.verified ? "Verified" : "Unverified")
                        Text(take.version).lineLimit(1)
                        Spacer()
                        Button(copied == take.id ? "Copied" : "Copy") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(take.text, forType: .string)
                            copied = take.id
                        }
                        Button("Show") { NSWorkspace.shared.activateFileViewerSelecting([take.id]) }
                    }.font(.caption).foregroundStyle(.secondary)
                    Text(take.text).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                    Divider()
                }
            }
        }.task(id: refresh) {
            message = "Reading saved takes…"
            do {
                let (rows, skipped) = try await Task.detached { [path] in try Take.load(path) }.value
                guard !Task.isCancelled else { return }
                takes = rows
                message = skipped > 0 ? "Skipped \(skipped) unreadable takes." : rows.isEmpty ? "No saved takes." : ""
            } catch { message = error.localizedDescription }
        }
    }

    private func metric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading) {
            Text(value).font(.title2.bold()).monospacedDigit()
            Text(label).font(.caption).foregroundStyle(.secondary)
        }
    }
}
