import AppKit

/// A small settings window: shortcut (type it or record it), engine command, highlight threshold, auto-hide.
@MainActor
final class SettingsWindowController: NSObject, NSWindowDelegate {
    private let window: NSWindow
    private let hotkeyField = NSTextField()
    private let recordButton = NSButton()
    private let commandField = NSTextField()
    private let thresholdField = NSTextField()
    private let hideField = NSTextField()
    private let message = NSTextField(wrappingLabelWithString: "")
    private var settings: Settings
    private let onSave: (Settings) -> String?
    private var monitor: Any?

    init(settings: Settings, onSave: @escaping (Settings) -> String?) {
        self.settings = settings
        self.onSave = onSave
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 560, height: 260),
                          styleMask: [.titled, .closable], backing: .buffered, defer: false)
        super.init()
        window.title = "Second Listen Settings"
        window.isReleasedWhenClosed = false
        window.delegate = self
        build()
    }

    private func label(_ s: String) -> NSTextField {
        let l = NSTextField(labelWithString: s)
        l.alignment = .right
        return l
    }

    private func build() {
        recordButton.title = "Record…"
        recordButton.bezelStyle = .rounded
        recordButton.target = self
        recordButton.action = #selector(record)
        hotkeyField.placeholderString = "option+space"
        commandField.placeholderString = "automatic"
        commandField.lineBreakMode = .byTruncatingMiddle
        let hkRow = NSStackView(views: [hotkeyField, recordButton])
        hkRow.spacing = 8
        let small = NSFont.systemFont(ofSize: NSFont.smallSystemFontSize)
        let cmdNote = NSTextField(wrappingLabelWithString: "Leave empty for automatic: \(joinCommandLine(Settings().resolvedEngineCommand)). Used only when nothing answers on the engine URL.")
        cmdNote.font = small
        cmdNote.textColor = .secondaryLabelColor
        message.font = small
        message.textColor = .systemRed

        let grid = NSGridView(views: [
            [label("Shortcut:"), hkRow],
            [label("Engine command:"), commandField],
            [NSGridCell.emptyContentView, cmdNote],
            [label("Highlight above (bits):"), thresholdField],
            [label("Auto-hide after (s):"), hideField],
        ])
        grid.column(at: 0).xPlacement = .trailing
        grid.rowSpacing = 8
        grid.columnSpacing = 10
        hotkeyField.widthAnchor.constraint(equalToConstant: 200).isActive = true
        commandField.widthAnchor.constraint(equalToConstant: 380).isActive = true
        cmdNote.widthAnchor.constraint(equalToConstant: 380).isActive = true
        thresholdField.widthAnchor.constraint(equalToConstant: 80).isActive = true
        hideField.widthAnchor.constraint(equalToConstant: 80).isActive = true

        let openFile = NSButton(title: "Open settings.json", target: self, action: #selector(openFile))
        openFile.bezelStyle = .rounded
        let save = NSButton(title: "Save", target: self, action: #selector(saveClicked))
        save.bezelStyle = .rounded
        save.keyEquivalent = "\r"
        let spacer = NSView()
        spacer.setContentHuggingPriority(.init(1), for: .horizontal)
        let buttons = NSStackView(views: [openFile, spacer, save])

        let root = NSStackView(views: [grid, message, buttons])
        root.orientation = .vertical
        root.alignment = .leading
        root.spacing = 12
        root.edgeInsets = NSEdgeInsets(top: 20, left: 20, bottom: 20, right: 20)
        buttons.widthAnchor.constraint(equalTo: grid.widthAnchor).isActive = true
        window.contentView = root
    }

    func show(settings: Settings) {
        self.settings = settings
        hotkeyField.stringValue = settings.hotkey
        commandField.stringValue = joinCommandLine(settings.engineCommand)
        thresholdField.stringValue = String(settings.uncertaintyThreshold)
        hideField.stringValue = String(settings.autoHideSeconds)
        message.stringValue = ""
        window.center()
        NSApp.activate()
        window.makeKeyAndOrderFront(nil)
    }

    @objc private func record() {
        stopRecording()
        recordButton.title = "Press keys…"
        // A local monitor only sees keys sent to this window: no Accessibility permission needed.
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] e in
            guard let self else { return e }
            if e.keyCode == 53 { self.stopRecording(); return nil }
            if let s = HotKey.string(from: e) {
                self.hotkeyField.stringValue = s
                self.stopRecording()
            } else {
                self.message.stringValue = "Use at least one modifier (⌃ ⌥ ⇧ ⌘) or an F-key."
            }
            return nil
        }
    }

    private func stopRecording() {
        if let m = monitor { NSEvent.removeMonitor(m) }
        monitor = nil
        recordButton.title = "Record…"
    }

    @objc private func openFile() {
        settings.save()
        NSWorkspace.shared.open(Settings.fileURL)
    }

    @objc private func saveClicked() {
        stopRecording()
        var s = settings
        s.hotkey = hotkeyField.stringValue.trimmingCharacters(in: .whitespaces)
        s.engineCommand = splitCommandLine(commandField.stringValue)
        guard let thr = Double(thresholdField.stringValue), thr > 0 else { message.stringValue = "The threshold must be a positive number."; return }
        guard let hide = Double(hideField.stringValue), hide >= 0 else { message.stringValue = "Auto-hide must be 0 (never) or more seconds."; return }
        s.uncertaintyThreshold = thr
        s.autoHideSeconds = hide
        if let err = onSave(s) { message.stringValue = err; return }
        settings = s
        window.close()
    }

    func windowWillClose(_ notification: Notification) { stopRecording() }
}
