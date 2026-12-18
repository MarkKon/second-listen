// swiftc Sources/SecondListen/ClipboardTranscript.swift Tests/ClipboardTranscriptTests.swift -o /tmp/sl-copy && /tmp/sl-copy
import Foundation

@main
struct ClipboardTranscriptTests {
    static func main() {
        let cases = [
            ("I want to, uh, to implement this in, um, Python.", "I want to implement this in Python."),
            ("Um, please, erm, run this, uh.", "Please run this."),
            ("bench, benchmark, uh, and implem- implement", "benchmark and implement"),
            ("I think, I think we should", "I think we should"),
            ("into a, into a prompt", "into a prompt"),
            ("all the. all the various", "all the various"),
            ("we could, uh, we could try", "we could try"),
            ("just, just do it", "just do it"),
            ("very, very important. I had had enough.", "very, very important. I had had enough."),
            ("no, no, don't do that", "no, no, don't do that"),
            ("I like, actually, you know, Rust.", "I like, actually, you know, Rust."),
            ("Use UM and UH or \"um\" and err on the safe side.", "Use UM and UH or \"um\" and err on the safe side."),
            ("To err, after all, is human.", "To err, after all, is human."),
            ("List data, database, and tables.", "List data, database, and tables."),
            ("I think. I think again.", "I think. I think again."),
            ("no no no no", "no no no no"),
            ("Um, uh.", "Um, uh."),
            ("", "")
        ]
        for (input, expected) in cases {
            let copy = ClipboardTranscript(parts: [(input, true)])
            precondition(copy.original == input)
            precondition(copy.cleaned == expected, "\(input) → \(copy.cleaned), expected \(expected)")
        }
        let mixed = ClipboardTranscript(parts: [
            ("we could, uh,", true), ("we could try", true),
            ("um, the the", false), ("the benchmark", true)
        ])
        precondition(mixed.original == "we could, uh, we could try um, the the the benchmark")
        precondition(mixed.cleaned == "we could try um, the the the benchmark")
        print("Clipboard transcript tests passed")
    }
}
