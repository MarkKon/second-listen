import Foundation

func check<T: Equatable>(_ a: T, _ b: T) { precondition(a == b, "\(a) != \(b)") }

@main
struct ReviewTests {
    static func main() {
        let matches = ReviewTarget.dictionary("low rah = LoRA\nlow = slow", in: "🧪 Low rah, glow low.")
        check(matches.map(\.replacement), ["LoRA", "slow"])
        check(matches.map(\.range.location), [3, 17])
        testMultiword()
        testInsertionAndDeletion()
        testNoSpeculativeReplacement()
        print("Review tests passed")
    }

    static func testMultiword() {
        let words = ["🧪", "there", "have", "been", "low", "rah."]
        let items = ReviewTarget.targets(words: words, highlights: [2,3], disputed: [1,2,4,5],
                                         check: "🧪 there's been LoRA.")
        check(items.map(\.replacement), ["there's", nil, "LoRA."])
        let text = words.joined(separator: " ") as NSString
        check(items.map { text.substring(with: $0.range) }, ["there have", "been", "low rah."])
        let edit = items[0].range
        let changed = text.replacingCharacters(in: edit, with: "there's") as NSString
        let rest = items.compactMap { $0.afterEdit(edit, delta: 7 - edit.length) }
        check(rest.map { changed.substring(with: $0.range) }, ["been", "low rah."])
    }

    static func testInsertionAndDeletion() {
        let words = ["a", "test."]
        let insertion = ReviewTarget.targets(words: words, highlights: [], disputed: [0,1], check: "a um test.")
        check(insertion.first?.replacement, "a um")
        let deletion = ReviewTarget.targets(words: words, highlights: [], disputed: [1], check: "a")
        precondition(deletion.first?.replacement == nil)
        check(deletion.first?.range, NSRange(location: 2, length: 4))
    }

    static func testNoSpeculativeReplacement() {
        let items = ReviewTarget.targets(words: ["one", "two"], highlights: [0], disputed: [1], check: "three")
        check(items.count, 2)
        precondition(items.allSatisfy { $0.replacement == nil })
    }
}
