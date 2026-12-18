import Foundation

/// Keep both forms so copying from history never has to guess which text was typed.
struct ClipboardTranscript: Equatable {
    let original: String
    let cleaned: String

    init(parts: [(text: String, spoken: Bool)]) {
        original = parts.map(\.text).joined(separator: " ")
        var result: [String] = []
        var speech: [String] = []
        func flush() {
            guard !speech.isEmpty else { return }
            let text = Self.clean(speech.joined(separator: " "))
            if !text.isEmpty { result.append(text) }
            speech.removeAll()
        }
        for part in parts {
            if part.spoken { speech.append(part.text) }
            else {
                flush()
                result.append(part.text)
            }
        }
        flush()
        // Never replace a nonempty dictation with an empty clipboard.
        cleaned = result.isEmpty ? original : result.joined(separator: " ")
    }

    private static let fillers: Set<String> = ["uh", "uhh", "um", "umm", "uhm", "erm", "erhm", "urm", "ah", "ahh"]
    private static let repeats: Set<String> = [
        "a", "an", "the", "i", "we", "you", "they", "it", "my", "our", "your",
        "to", "into", "in", "on", "for", "of", "with", "and", "or", "but", "just"
    ]

    private struct Word {
        let stem: String
        var mark: String
        let key: String

        init(_ token: Substring) {
            mark = token.last.map { ",.!?-–—".contains($0) ? String($0) : "" } ?? ""
            stem = String(token.dropLast(mark.count))
            // Leave acronyms, numbers, quoted terms and code alone.
            key = stem.allSatisfy(\.isLetter) && (stem.count == 1 || stem != stem.uppercased())
                ? stem.lowercased() : ""
        }
    }

    private static func clean(_ text: String) -> String {
        var words: [Word] = []
        var capitalize = false
        let tokens = text.split(separator: " ").map(Word.init)
        for (index, word) in tokens.enumerated() {
            if fillers.contains(word.key) || (word.key == "err" && word.mark == "," && (words.isEmpty || words.last?.mark == ",")) {
                if let last = words.last, last.mark == "," || last.mark.isEmpty {
                    words[words.count - 1].mark = [".", "!", "?"].contains(word.mark) ? word.mark : ""
                } else if word.stem.first?.isUppercase == true {
                    capitalize = true
                }
                continue
            }
            if let last = words.last, !word.key.isEmpty, !last.key.isEmpty,
               word.key.hasPrefix(last.key), word.key != last.key,
               (["-", "–", "—"].contains(last.mark) && last.key.count >= 2 ||
                last.mark == "," && last.key.count >= 4 && word.key.count >= last.key.count + 3
                    && word.stem.first?.isLowercase == true
                    && (word.mark != "," || (index + 1 < tokens.count && fillers.contains(tokens[index + 1].key)))) {
                words.removeLast()
            }
            words.append(word)
            if capitalize {
                capitalize = false
                if let first = word.stem.first, first.isLowercase, !word.key.isEmpty {
                    words[words.count - 1] = Word(Substring(first.uppercased() + String(word.stem.dropFirst()) + word.mark))
                }
            }

            // Compare adjacent spans of up to four words. Keep the first spelling
            // and the final punctuation, including across ASR segment boundaries.
            let end = words.count
            for n in (1...4).reversed() where end >= 2 * n {
                let mid = end - n
                let start = mid - n
                if n == 1 && !repeats.contains(word.key) { continue }
                if n > 1 && words[start..<mid].allSatisfy({ $0.key == word.key }) { continue }
                let boundary = words[mid - 1].mark
                guard ["", ",", "-", "–", "—"].contains(boundary) ||
                        (boundary == "." && n > 1 && words[mid].stem.first?.isLowercase == true),
                      (0..<n).allSatisfy({ i in
                          let a = words[start + i], b = words[mid + i]
                          return !a.key.isEmpty && a.key == b.key &&
                              (i == n - 1 || (a.mark.isEmpty && b.mark.isEmpty))
                      }) else { continue }
                words[mid - 1].mark = word.mark
                words.removeLast(n)
                break
            }
        }
        return words.map { $0.stem + $0.mark }.joined(separator: " ")
    }
}
