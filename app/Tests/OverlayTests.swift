import AppKit

@main
struct OverlayTests {
    @MainActor static func main() throws {
        _ = NSApplication.shared
        let editor = OverlayController()
        editor.canMerge = true
        editor.vocabulary = "low rah = LoRA"
        let state = try JSONDecoder().decode(SessionState.self, from: Data(#"{"id":"test","segments":[{"id":1,"text":"🧪 low rah.","final":true},{"id":2,"text":"Next phrase","final":true}]}"#.utf8))
        editor.render(state)
        var replay = -1
        editor.onReplay = { _, word in replay = word ?? -1 }
        editor.replayWord(at: 4)
        precondition(replay == 1)
        precondition(editor.typeForTest(find: "low rah", text: "LoRA"))
        editor.render(state)
        precondition(editor.clipboardTranscript().original == "🧪 LoRA. Next phrase")
        editor.restore(redo: false)
        precondition(editor.clipboardTranscript().original == "🧪 low rah. Next phrase")
        editor.restore(redo: true)
        precondition(editor.typeForTest(find: "$END", text: " note"))
        editor.restore(redo: false)
        precondition(editor.clipboardTranscript().original == "🧪 LoRA. Next phrase")
        editor.restore(redo: true)
        precondition(editor.clipboardTranscript().original.hasSuffix("phrase note"))
        precondition(editor.typeForTest(find: "$BOUNDARY", text: "! N"))
        editor.restore(redo: false)
        precondition(editor.clipboardTranscript().original == "🧪 LoRA. Next phrase note")
        print("Overlay tests passed")
    }
}
