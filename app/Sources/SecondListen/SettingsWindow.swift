import AppKit
import SwiftUI

enum SettingsPane: String, CaseIterable {
    case history = "History"
    case models = "Models & Memory", speech = "Transcription", review = "Dictation & Review", advanced = "Advanced"

    var icon: String {
        switch self {
        case .history: "clock.arrow.circlepath"
        case .models: "cpu"
        case .speech: "waveform"
        case .review: "text.badge.checkmark"
        case .advanced: "gearshape.2.fill"
        }
    }

    var tint: Color {
        switch self {
        case .history: .blue
        case .models: .indigo
        case .speech: .teal
        case .review: .orange
        case .advanced: .gray
        }
    }
}

@MainActor
final class SettingsEditor: ObservableObject {
    @Published var pane = SettingsPane.models
    @Published var draft: Settings
    @Published var saved: Settings
    @Published var command: String
    var changed: Bool { draft != saved || command != joinCommandLine(saved.engineCommand) }
    func revert() {
        stopRecording()
        draft = saved
        command = joinCommandLine(saved.engineCommand)
        error = nil
    }
    @Published var error: String?
    @Published var recording: WritableKeyPath<Settings, String>?
    private var monitor: Any?
    private let onSave: (Settings) -> String?
    let initial: Settings

    init(settings: Settings, onSave: @escaping (Settings) -> String?) {
        command = joinCommandLine(settings.engineCommand)
        initial = settings
        draft = settings
        saved = settings
        self.onSave = onSave
    }

    func sync(_ new: Settings) {
        if draft.autoPaste == saved.autoPaste { draft.autoPaste = new.autoPaste }
        // Menu presets should not discard unrelated edits in an open window.
        if draft.model.nanoBits == saved.model.nanoBits && draft.model.checkBits == saved.model.checkBits &&
            draft.model.check == saved.model.check {
            draft.model.nanoBits = new.model.nanoBits
            draft.model.checkBits = new.model.checkBits
            draft.model.check = new.model.check
        }
        saved = new
    }

    func apply() {
        stopRecording()
        var new = draft
        if command != joinCommandLine(saved.engineCommand) {
            guard let args = parseCommand(command) else { error = "Close the quotation mark in the engine command."; return }
            new.engineCommand = args
        }
        error = onSave(new)
        if error == nil {
            saved = new
            revert()
        }
    }

    func record(_ key: WritableKeyPath<Settings, String>) {
        if recording == key { stopRecording(); return }
        stopRecording()
        error = nil
        recording = key
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] e in
            guard let self else { return e }
            if e.keyCode == 53 { self.stopRecording() }
            else if let value = HotKey.string(from: e) {
                self.draft[keyPath: key] = value
                self.error = nil
                self.stopRecording()
            } else {
                self.error = "Use a modifier with a key, or press a function key."
            }
            return nil
        }
    }

    func stopRecording() {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
        recording = nil
    }
}

@MainActor
final class SettingsWindowController: NSObject, NSWindowDelegate {
    let window: NSWindow
    let editor: SettingsEditor
    private let engine: EngineManager
    private var statsTask: Task<Void, Never>?

    init(settings: Settings, engine: EngineManager, onSave: @escaping (Settings) -> String?) {
        editor = SettingsEditor(settings: settings, onSave: onSave)
        self.engine = engine
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 800, height: 610),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        super.init()
        window.title = "Second Listen Settings"
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.isReleasedWhenClosed = false
        window.delegate = self
        let host = NSHostingView(rootView: SettingsView(editor: editor, engine: engine).ignoresSafeArea())
        host.sizingOptions = [.minSize]
        window.contentView = host
        window.setContentSize(NSSize(width: 800, height: 610))
        window.center()
        window.setFrameAutosaveName("SecondListenSettings")
    }

    func show() {
        NSApp.setActivationPolicy(.regular)
        if window.isMiniaturized { window.deminiaturize(nil) }
        NSApp.activate()
        window.makeKeyAndOrderFront(nil)
        statsTask?.cancel()
        statsTask = Task { [weak self] in
            while !Task.isCancelled {
                if self?.window.isVisible == true { await self?.engine.readStats() }
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    func windowDidResignKey(_ notification: Notification) { editor.stopRecording() }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        guard editor.changed else { return true }
        let alert = NSAlert()
        alert.messageText = "Apply your changes?"
        alert.informativeText = "Closing without applying will discard your changes."
        for title in ["Apply", "Cancel", "Discard Changes"] { alert.addButton(withTitle: title) }
        alert.beginSheetModal(for: window) { [weak self] response in
            guard let self else { return }
            if response == .alertFirstButtonReturn { self.editor.apply() }
            else if response == .alertThirdButtonReturn { self.editor.revert() }
            if !self.editor.changed { self.window.close() }
        }
        return false
    }

    func windowWillClose(_ notification: Notification) {
        editor.stopRecording()
        editor.error = nil
        statsTask?.cancel()
        NSApp.setActivationPolicy(.accessory)
    }
}

struct SettingsView: View {
    @ObservedObject var editor: SettingsEditor
    @ObservedObject var engine: EngineManager

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 0) {
                sidebar
                Divider()
                VStack(spacing: 0) {
                    HStack {
                        Text(editor.pane.rawValue).font(.title2.bold())
                        Spacer()
                        if editor.pane == .models {
                            Text("Cohere Transcribe 2").foregroundStyle(.secondary).font(.callout)
                        }
                    }.padding(.horizontal, 24).frame(height: 62)
                    ScrollView {
                        VStack(alignment: .leading, spacing: 20) {
                            switch editor.pane {
                            case .history: HistoryView(path: editor.saved.sessionsFolder).id(editor.saved.sessionsFolder)
                            case .models: models
                            case .speech: transcription
                            case .review: review
                            case .advanced: advanced
                            }
                        }.frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 24).padding(.bottom, 20)
                    }.id(editor.pane)
                }
            }
            Divider()
            footer
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .frame(minWidth: 750, minHeight: 540)
        .onChange(of: editor.pane) { editor.stopRecording() }
        .onChange(of: editor.draft) { editor.error = nil }
        .onChange(of: editor.command) { editor.error = nil }
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 10) {
                Image(systemName: "waveform").font(.system(size: 21, weight: .semibold)).foregroundStyle(.white)
                    .frame(width: 38, height: 38)
                    .background(LinearGradient(colors: [.cyan, .blue, .indigo], startPoint: .topLeading, endPoint: .bottomTrailing),
                                in: RoundedRectangle(cornerRadius: 10))
                    .shadow(color: .indigo.opacity(0.18), radius: 3, y: 2)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Second Listen").font(.headline)
                    Text("Settings").foregroundStyle(.secondary).font(.callout)
                }
            }.padding(.leading, 7).padding(.top, 44).padding(.bottom, 20)
            ForEach(SettingsPane.allCases, id: \.self) { pane in
                let selected = editor.pane == pane
                Button {
                    editor.pane = pane
                } label: {
                    HStack(spacing: 9) {
                        Image(systemName: pane.icon).font(.system(size: 13, weight: .medium))
                            .foregroundStyle(.white).frame(width: 23, height: 23)
                            .background(pane.tint.gradient, in: RoundedRectangle(cornerRadius: 6))
                        Text(pane.rawValue).fontWeight(selected ? .medium : .regular)
                        Spacer()
                    }.padding(7).contentShape(Rectangle())
                        .background(selected ? Color.primary.opacity(0.1) : Color.clear, in: RoundedRectangle(cornerRadius: 9))
                }.buttonStyle(.plain).accessibilityAddTraits(selected ? .isSelected : [])
            }
            Spacer()
        }.padding(.horizontal, 12).frame(width: 204).background(.regularMaterial)
    }

    private var footer: some View {
        let changed = editor.changed
        let mismatch = engine.live != nil && engine.live != editor.saved.model
        let failed = engine.problem != nil
        return HStack(spacing: 10) {
            if engine.applying || engine.loadingCheck {
                ProgressView().controlSize(.small)
            } else if editor.error != nil || failed {
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            } else if changed && engine.status.isReady && !engine.pending {
                Image(systemName: "pencil").foregroundStyle(.secondary)
            } else {
                Circle().fill(engine.status.isReady && !engine.pending ? .green : .orange).frame(width: 8, height: 8)
            }
            Group {
                if let error = editor.error { Text(error).foregroundStyle(.red) }
                else if engine.applying { Text("Applying \(engine.settings.model.summary)…") }
                else if engine.pending { Text(engine.status.isReady ? "Waiting for dictation to finish…" : "Saved · Waiting for engine…") }
                else if let problem = engine.problem { Text(problem) }
                else if !engine.status.isReady { Text(engine.status.text) }
                else if changed { Text("Unsaved changes") }
                else if editor.saved.launchChanged(from: editor.initial) { Text("Relaunch Second Listen to use the new engine setup.") }
                else if engine.loadingCheck { Text("Nano ready · Loading 2B…") }
                else if let live = engine.live {
                    Text("Ready").fontWeight(.medium)
                    Text(live.summary).foregroundStyle(.secondary)
                    if mismatch { Text("Differs from saved settings").foregroundStyle(.secondary) }
                } else { Text("This engine does not report its settings.") }
            }.font(.callout).lineLimit(3).help(editor.error ?? engine.problem ?? engine.status.text)
            Spacer(minLength: 0)
            Button("Revert") { editor.revert() }
                .disabled(!changed)
            Button(!changed && failed ? "Retry" : "Apply") {
                if changed { editor.apply() } else { engine.requestConfiguration() }
            }.keyboardShortcut(.defaultAction)
                .disabled(editor.recording != nil || engine.applying || (!changed && (engine.pending || !(mismatch || failed))))
        }.padding(.horizontal, 20).padding(.vertical, 12).frame(minHeight: 54)
    }

    @ViewBuilder private var models: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                heading("Model preset")
                Spacer()
                if editor.draft.model.preset == nil { Text("Custom").font(.callout).foregroundStyle(.secondary) }
            }
            HStack(spacing: 10) {
                ForEach(ModelPreset.allCases, id: \.self) { preset in
                    let selected = editor.draft.model.preset == preset
                    Button { editor.draft.model.select(preset) } label: {
                        VStack(alignment: .leading, spacing: 5) {
                            HStack {
                                Image(systemName: preset.icon).font(.title2).foregroundStyle(Color.accentColor)
                                Spacer()
                                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                                    .foregroundStyle(selected ? Color.accentColor : Color.secondary.opacity(0.45))
                            }.frame(height: 24).padding(.bottom, 3)
                            Text(preset.rawValue).font(.headline)
                            Text(preset.detail + " · " + preset.estimate).font(.caption).foregroundStyle(.secondary)
                        }.padding(13).frame(maxWidth: .infinity, alignment: .leading)
                            .background(selected ? Color.accentColor.opacity(0.08) : Color(nsColor: .controlBackgroundColor), in: cardShape)
                            .overlay(cardShape.strokeBorder(selected ? Color.accentColor : border, lineWidth: selected ? 1.6 : 1))
                            .contentShape(cardShape)
                    }.buttonStyle(.plain).accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
        }
        group("Nano version") {
            row("Local weights", "Apply while idle to switch or roll back.") {
                Picker("", selection: $editor.draft.model.version) {
                    Text("Original Nano").tag(nil as String?)
                    ForEach(Inputs.versions, id: \.self) { Text($0).tag(Optional($0)) }
                }.labelsHidden().frame(width: 180)
            }
            Button("Open versions folder…") { Inputs.openModels() }
        }
        group("Precision") {
            row("Live transcription", "Nano writes as you speak.") {
                precision($editor.draft.model.nanoBits)
            }
            Divider()
            row("Second opinion", "2B flags words it heard differently.") {
                if editor.draft.model.check { precision($editor.draft.model.checkBits) }
                toggle("Second opinion", $editor.draft.model.check)
            }
        }
        group("Memory") {
            if let m = engine.memory {
                VStack(spacing: 10) {
                    HStack {
                        Text("MLX active").fontWeight(.medium)
                        Spacer()
                        Text("\(m.active) MiB").font(.headline).monospacedDigit()
                    }
                    ProgressView(value: Double(m.active), total: Double(max(1, m.peak, m.active)))
                        .progressViewStyle(.linear).accessibilityLabel("Active relative to peak")
                        .help("MLX memory in use compared with its highest reading since launch.")
                    HStack {
                        Text("Peak \(m.peak) MiB")
                        Spacer()
                        Text("Cached \(m.cache) MiB")
                        Spacer()
                        Text("Process RSS \(m.rss) MiB").help("Resident memory reported by macOS. This can overlap MLX allocations.")
                    }.font(.callout).foregroundStyle(.secondary).monospacedDigit()
                }.padding(.vertical, 13)
                Divider()
            } else {
                Text("Live memory readings unavailable").foregroundStyle(.secondary).padding(.vertical, 12)
                Divider()
            }
            row("Cache limit", "Temporary buffers, separate from model weights.") {
                stepper($editor.draft.model.cache, range: 0...4096, step: 32, unit: "MiB")
            }
        }
    }

    private func precision(_ value: Binding<Int>) -> some View {
        Picker("Precision", selection: value) {
            ForEach([4, 6, 8, 16], id: \.self) { bits in Text(EngineConfiguration.precision(bits)).tag(bits) }
        }.labelsHidden().frame(width: 92)
    }

    @ViewBuilder private var transcription: some View {
        group("Live text") {
            VStack(alignment: .leading, spacing: 4) {
                row("Refresh interval", "Shorter intervals run Nano more often.") {
                    stepper($editor.draft.model.refresh, range: 50...1000, step: 25, unit: "ms")
                }
                Slider(value: Binding(get: { Double(editor.draft.model.refresh) },
                                      set: { editor.draft.model.refresh = Int($0) }), in: 50...1000, step: 25)
                    .accessibilityLabel("Refresh interval in milliseconds")
                HStack {
                    Text("Faster updates")
                    Spacer()
                    Text("Less processing")
                }.font(.caption).foregroundStyle(.secondary)
            }.padding(.bottom, 12)
        }
        group("Phrase boundaries") {
            row("Speech context", "Include earlier speech when settling a phrase.") {
                Stepper(value: $editor.draft.model.context, in: 0...34) {
                    Text(editor.draft.model.context == 0 ? "Off" : "\(editor.draft.model.context.formatted()) s").monospacedDigit()
                }.fixedSize()
            }
            Divider()
            row("Revise previous phrase", "Allow word changes as more context arrives. Your edits stay intact.") {
                toggle("Revise previous phrase", $editor.draft.model.revise)
            }.disabled(editor.draft.model.context == 0)
            Divider()
            row("Join sentence breaks", "Check punctuation across pauses when context decoding is unavailable.") {
                toggle("Join sentence breaks", $editor.draft.model.join)
            }
        }
        Button("Restore Transcription Defaults") {
            let d = EngineConfiguration()
            editor.draft.model.refresh = d.refresh
            editor.draft.model.context = d.context
            editor.draft.model.revise = d.revise
            editor.draft.model.join = d.join
        }
    }

    @ViewBuilder private var review: some View {
        group("Input and output") {
            row("Microphone", "Applies on the next recording.") {
                Picker("", selection: $editor.draft.microphone) {
                    Text("System default").tag("")
                    ForEach(Inputs.devices, id: \.uid) { Text($0.name).tag($0.uid) }
                }.labelsHidden().frame(width: 190)
            }
            row("Paste after stopping", "Only into the same active app. Requires Accessibility.") {
                toggle("Auto-paste", $editor.draft.autoPaste)
            }
            if editor.draft.autoPaste {
                Button("Open Accessibility settings…") {
                    NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!)
                }
            }
        }
        group("Personal dictionary") {
            Text("One suggestion per line, e.g. low rah = LoRA. Review with Tab and accept with ⌥↩.")
                .font(.callout).foregroundStyle(.secondary)
            TextEditor(text: $editor.draft.vocabulary).font(.body.monospaced()).frame(height: 90)
                .border(Color.secondary.opacity(0.25))
        }
        group("Keyboard shortcuts") {
            shortcut("Start or stop dictation", \.hotkey)
            Divider()
            shortcut("Review finished transcript", \.reviewHotkey)
        }
        group("Review highlights") {
            row("Uncertainty threshold", "Lower values highlight more words in yellow.") {
                Stepper(value: $editor.draft.uncertaintyThreshold, in: 0.1...16, step: 0.1) {
                    Text("\(editor.draft.uncertaintyThreshold, specifier: "%.1f") bits").monospacedDigit()
                }.fixedSize()
            }
            Divider()
            row("Highlights per phrase", "Second opinions appear separately in purple.") {
                stepper($editor.draft.maxHighlightsPerPhrase, range: 0...100, zero: "Off")
            }
        }
        group("After dictation") {
            row("Hide after inactivity", "Saves unverified and closes the overlay.") {
                Stepper(value: $editor.draft.autoHideSeconds, in: 0...3600) {
                    Text(editor.draft.autoHideSeconds == 0 ? "Never" : "\(editor.draft.autoHideSeconds.formatted()) s").monospacedDigit()
                }.fixedSize()
            }
            Divider()
            row("Recent transcripts", "Kept in the menu until you quit.") {
                stepper($editor.draft.recentCount, range: 0...20, zero: "Off")
            }
        }
    }

    private func shortcut(_ title: String, _ key: WritableKeyPath<Settings, String>) -> some View {
        let recording = editor.recording == key
        let value = editor.draft[keyPath: key]
        return row(title, recording ? "Press Escape to cancel." : nil) {
            if key == \.reviewHotkey && !value.isEmpty {
                Button { editor.stopRecording(); editor.draft.reviewHotkey = "" } label: {
                    Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                }.buttonStyle(.plain).help("Disable review shortcut")
            }
            Button(recording ? "Press keys…" : HotKey.parse(value)?.display ?? "Record…") {
                editor.record(key)
            }.frame(minWidth: 86).help("Record a new shortcut")
        }
    }

    @ViewBuilder private var advanced: some View {
        group("Engine connection") {
            field("Engine URL", $editor.draft.engineURL)
            Divider()
            if Settings.runtime == nil {
                field("Project folder", $editor.draft.projectRoot, folder: true)
                Divider()
                field("Python executable", $editor.draft.enginePython, folder: false)
                Divider()
            } else { Text("Using bundled Python and engine.") }
            field("Sessions folder", $editor.draft.sessionsFolder, folder: true)
            Divider()
            VStack(alignment: .leading, spacing: 6) {
                Text("Custom launch command").fontWeight(.medium)
                TextField("Automatic", text: $editor.command, axis: .vertical)
                    .font(.system(.callout, design: .monospaced)).lineLimit(1...4)
                Text("Leave blank for automatic launch. A custom command supplies its own arguments and output folder.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }.padding(.vertical, 12)
        }
        Text("Connection and launch changes take effect after relaunch. Only connect to a trusted engine. It receives your audio and edits.")
            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        group("Files & diagnostics") {
            HStack {
                Button("Settings File") { NSWorkspace.shared.activateFileViewerSelecting([Settings.fileURL]) }
                Button("App Log") { openLog(Settings.directory.appendingPathComponent("app.log")) }
                Button("Engine Log") { openLog(engine.logURL) }
                Spacer()
                Button("Open Folder") { NSWorkspace.shared.open(Settings.directory) }
            }.padding(.vertical, 12)
        }
    }

    private func openLog(_ url: URL) {
        if FileManager.default.fileExists(atPath: url.path) { NSWorkspace.shared.open(url) }
        else { editor.error = "No \(url.lastPathComponent) yet." }
    }

    private func field(_ label: String, _ path: Binding<String>, folder: Bool? = nil) -> some View {
        HStack {
            Text(label).frame(width: 118, alignment: .leading)
            TextField(label, text: path).labelsHidden().truncationMode(.middle)
            if let folder {
                Button {
                    let panel = NSOpenPanel()
                    panel.canChooseDirectories = folder
                    panel.canCreateDirectories = folder
                    panel.canChooseFiles = !folder
                    panel.directoryURL = URL(fileURLWithPath: path.wrappedValue).deletingLastPathComponent()
                    if panel.runModal() == .OK, let url = panel.url { path.wrappedValue = url.path }
                } label: { Image(systemName: "folder") }.help("Choose \(label)")
            }
        }.padding(.vertical, 10)
    }

    private var cardShape: RoundedRectangle { RoundedRectangle(cornerRadius: 12, style: .continuous) }
    private var border: Color { Color.primary.opacity(0.1) }

    private func heading(_ title: String) -> some View {
        Text(title).font(.headline).padding(.leading, 2).accessibilityAddTraits(.isHeader)
    }

    private func group<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            heading(title)
            VStack(alignment: .leading, spacing: 0, content: content)
                .padding(.horizontal, 15).frame(maxWidth: .infinity, alignment: .leading)
                .background(Color(nsColor: .controlBackgroundColor).opacity(0.65), in: cardShape)
                .overlay(cardShape.strokeBorder(border))
        }
    }

    private func row<Content: View>(_ title: String, _ note: String? = nil, @ViewBuilder control: () -> Content) -> some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                if let note {
                    Text(note).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 4)
            control()
        }.padding(.vertical, 10).frame(minHeight: 44).accessibilityElement(children: .contain)
    }

    private func stepper(_ value: Binding<Int>, range: ClosedRange<Int>, step: Int = 1, unit: String = "", zero: String? = nil) -> some View {
        Stepper(value: value, in: range, step: step) {
            Text(value.wrappedValue == 0 && zero != nil ? zero! : "\(value.wrappedValue) \(unit)").monospacedDigit()
        }.fixedSize()
    }

    private func toggle(_ title: String, _ value: Binding<Bool>) -> some View {
        Toggle(title, isOn: value).labelsHidden().toggleStyle(.switch).controlSize(.small)
    }
}
