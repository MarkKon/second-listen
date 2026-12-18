import Foundation

/// UTF-16 offsets relative to one displayed phrase. Only offer replacements when
/// the entire changed block agrees with the server's disagreement mask.
struct ReviewTarget {
    var range: NSRange
    var replacement: String?
    var personal = false

    static func dictionary(_ rules: String, in text: String) -> [Self] {
        let source = text as NSString
        var result = [Self]()
        for line in rules.split(whereSeparator: \.isNewline) {
            let pair = line.split(separator: "=", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
            guard pair.count == 2, !pair[0].isEmpty, !pair[1].isEmpty else { continue }
            let pattern = #"(?<![\p{L}\p{N}_])"# + NSRegularExpression.escapedPattern(for: pair[0]) + #"(?![\p{L}\p{N}_])"#
            guard let regex = try? NSRegularExpression(pattern: pattern, options: .caseInsensitive) else { continue }
            for match in regex.matches(in: text, range: NSRange(location: 0, length: source.length)) {
                if source.substring(with: match.range) != pair[1] &&
                    !result.contains(where: { NSIntersectionRange($0.range, match.range).length > 0 }) {
                    result.append(Self(range: match.range, replacement: pair[1], personal: true))
                }
            }
        }
        return result
    }

    static func targets(words: [String], highlights: Set<Int>, disputed: Set<Int>, check: String?) -> [Self] {
        var offset = 0
        let ranges = words.map { word in
            let range = NSRange(location: offset, length: word.utf16.count)
            offset = NSMaxRange(range) + 1
            return range
        }
        let other = (check ?? "").split(whereSeparator: \.isWhitespace).map(String.init)
        func key(_ s: String) -> String { s.lowercased().filter { $0.isLetter || $0.isNumber } }
        let diff = other.map(key).difference(from: words.map(key))
        let removed = Set(diff.removals.compactMap { if case .remove(let i, _, _) = $0 { return i }; return nil })
        let inserted = Set(diff.insertions.compactMap { if case .insert(let i, _, _) = $0 { return i }; return nil })
        var remaining = highlights.union(disputed)
        var result: [Self] = []
        var i = 0, j = 0
        while i < words.count || j < other.count {
            let a = i, b = j
            while removed.contains(i) { i += 1 }
            while inserted.contains(j) { j += 1 }
            if a < i, b < j, (a..<i).allSatisfy(disputed.contains) {
                result.append(Self(range: NSUnionRange(ranges[a], ranges[i-1]),
                                   replacement: other[b..<j].joined(separator: " ")))
                remaining.subtract(a..<i)
            } else if a == i, b < j, !words.isEmpty {
                // Insertion: include one unchanged neighbour so the user sees the insertion point.
                let anchor = i > 0 ? i-1 : 0
                if disputed.contains(anchor), remaining.contains(anchor) {
                    let extra = other[b..<j].joined(separator: " ")
                    result.append(Self(range: ranges[anchor], replacement: i > 0
                        ? words[anchor] + " " + extra : extra + " " + words[anchor]))
                    remaining.remove(anchor)
                }
            }
            i += 1; j += 1
        }
        for index in remaining where words.indices.contains(index) {
            let word = words[index]
            let suffix = word.reversed().prefix { ".,!?;:".contains($0) }.count
            var r = ranges[index]
            if suffix < r.length { r.length -= suffix }
            result.append(Self(range: r))
        }
        return result.sorted { $0.range.location < $1.range.location }
    }

    /// Retire the touched span, preserving unrelated review items in the same phrase.
    func afterEdit(_ edit: NSRange, delta: Int) -> Self? {
        if NSMaxRange(range) <= edit.location { return self }
        guard NSMaxRange(edit) <= range.location else { return nil }
        var copy = self
        copy.range.location += delta
        return copy
    }
}
