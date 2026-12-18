import Foundation

@main
struct SettingsTests {
    @MainActor static func main() throws {
        let old = try JSONDecoder().decode(Settings.self, from: Data(#"{"hotkey":"ctrl+shift+d","autoHideSeconds":0}"#.utf8))
        precondition(old.hotkey == "ctrl+shift+d" && old.autoHideSeconds == 0)
        precondition(old.model.preset == .balanced && old.reviewHotkey == "ctrl+option+r")
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().path
        precondition(old.projectRoot == root && old.enginePython == root + "/.venv/bin/python")
        precondition(!old.autoPaste && old.microphone.isEmpty && old.vocabulary.isEmpty)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let sample = #"{"saved_at":"today","duration":5,"verified":true,"segments":[{"id":1,"text":"two cats","model_text":"two caps"}],"typed":[{"after_segment":1,"text":"note"}]}"#
        try Data(sample.utf8).write(to: dir.appendingPathComponent("session.json"))
        let take = try Take(folder: dir)
        precondition(take.text == "two cats note" && take.words == 2 && take.errors == 1 && take.changed == 1)
        var new = old
        new.autoPaste = true
        new.microphone = "device"
        new.vocabulary = "low rah = LoRA"
        new.model.version = "candidate"
        new.engineURL = "http://localhost:9031/"
        new.sessionsFolder = "/tmp/Test Sessions"
        new.model.context = 7.5
        new.model.cache = 0
        new.model.refresh = 75
        new.model.select(.light)
        precondition(new.model.preset == .light && !new.model.check)
        precondition(new.resolvedEngineCommand.suffix(1) == ["--no-check"])
        new.model.select(.quality)
        precondition(new.model.preset == .quality && new.model.checkBits == 6)
        precondition(new.model.context == 7.5 && new.model.cache == 0 && new.model.refresh == 75)
        let args = new.resolvedEngineCommand
        for (flag, value) in [("--port", "9031"), ("--cache-limit-mb", "0"), ("--context-s", "7.5"),
                              ("--redecode-ms", "75"), ("--sessions-folder", new.sessionsFolder), ("--check-bits", "6")] {
            precondition(args[args.firstIndex(of: flag)! + 1] == value)
        }
        let decoded = try JSONDecoder().decode(Settings.self, from: JSONEncoder().encode(new))
        precondition(new == decoded)
        new.engineCommand = ["/usr/bin/env", "name with spaces", "it's", "a\"b", ""]
        precondition(splitCommandLine(joinCommandLine(new.engineCommand)) == new.engineCommand)
        precondition(new.resolvedEngineCommand == new.engineCommand)
        var applied: Settings?
        let editor = SettingsEditor(settings: new) { applied = $0; return nil }
        var toggled = new
        toggled.autoPaste.toggle()
        editor.sync(toggled)
        precondition(editor.draft.autoPaste == toggled.autoPaste && !editor.changed)
        editor.sync(new)
        editor.command = "'unfinished"
        editor.apply()
        precondition(editor.error != nil && applied == nil)
        editor.revert()
        editor.draft.reviewHotkey = ""
        var quick = new
        quick.model.select(.light)
        editor.sync(quick)
        precondition(editor.changed && !editor.draft.model.check && editor.draft.reviewHotkey == "")
        editor.apply()
        precondition(!editor.changed && applied?.reviewHotkey == "" && applied?.model == quick.model)
        precondition(applied?.engineCommand == new.engineCommand)
        print("Settings tests passed")
    }
}
