import AppKit
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private var statusItem: NSStatusItem!
    private var settings = Settings.load()
    private var client: EngineClient!
    private var engine: EngineManager!
    private var controller: DictationController!
    private var hotKey: HotKey?
    private var hotKeyError: String?
    private var settingsWindow: SettingsWindowController?
    private var testAudio: URL?

    func applicationDidFinishLaunching(_ note: Notification) {
        // one instance only
        let me = NSRunningApplication.current
        if let id = Bundle.main.bundleIdentifier,
           NSRunningApplication.runningApplications(withBundleIdentifier: id).contains(where: { $0 != me }) {
            appLog("Second Listen is already running")
            NSApp.terminate(nil)
            return
        }

        let args = ProcessInfo.processInfo.arguments
        let env = ProcessInfo.processInfo.environment
        func arg(_ name: String) -> String? {
            if let i = args.firstIndex(of: name), i + 1 < args.count { return args[i + 1] }
            return nil
        }
        if let p = arg("--test-audio") ?? env["SECOND_LISTEN_TEST_AUDIO"] { testAudio = URL(fileURLWithPath: p) }

        // test-only overrides (not saved)
        if let u = env["SECOND_LISTEN_ENGINE_URL"] { settings.engineURL = u }
        if let c = env["SECOND_LISTEN_ENGINE_COMMAND"] { settings.engineCommand = splitCommandLine(c) }
        if let t = env["SECOND_LISTEN_THRESHOLD"].flatMap(Double.init) { settings.uncertaintyThreshold = t }
        client = EngineClient(base: settings.engineURL)
        engine = EngineManager(settings: settings, client: client)
        controller = DictationController(settings: settings, client: client, engine: engine,
                                         capture: AudioCapture(source: testAudio.map { .file($0) } ?? .mic))
        if let d = arg("--test-snapshots") ?? env["SECOND_LISTEN_TEST_SNAPSHOTS"] {
            controller.testSnapshotDir = URL(fileURLWithPath: d)
            try? FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true)
        }
        controller.testEdit = arg("--test-edit") ?? env["SECOND_LISTEN_TEST_EDIT"]
        controller.testEditDuring = arg("--test-edit-during") ?? env["SECOND_LISTEN_TEST_EDIT_DURING"]
        controller.testFinishKey = arg("--test-finish") ?? env["SECOND_LISTEN_TEST_FINISH"]
        controller.testQuitWhenDone = args.contains("--test-quit") || env["SECOND_LISTEN_TEST_QUIT"] != nil

        engine.onChange = { [weak self] in
            self?.updateIcon()
        }
        controller.onPhaseChange = { [weak self] in
            guard let self else { return }
            self.engine.recording = [.recording, .finishing].contains(self.controller.phase)
            self.updateIcon()
        }
        installEditMenu()

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        let menu = NSMenu()
        menu.delegate = self
        statusItem.menu = menu
        updateIcon()

        registerHotKey()
        engine.ensureRunning()
        engine.startMonitor()

        let launch = NSAppleEventManager.shared().currentAppleEvent
        let login = launch?.paramDescriptor(forKeyword: keyAEPropData)?.enumCodeValue == keyAELaunchedAsLogInItem
        if testAudio != nil || args.contains("--background") || login {
            NSApp.setActivationPolicy(.accessory)
        } else {
            openSettings()
        }

        if testAudio != nil {
            appLog("Second Listen TEST: streaming \(testAudio!.path) instead of the microphone")
            controller.start()
            if let ops = controller.testEditDuring {
                Timer.scheduledTimer(withTimeInterval: 20, repeats: false) { [weak self] _ in
                    Task { @MainActor in await self?.controller.runTestEdits(ops, label: "during recording") }
                }
            }
            if controller.testSnapshotDir != nil {
                Timer.scheduledTimer(withTimeInterval: 15, repeats: false) { [weak self] _ in
                    Task { @MainActor in self?.controller.testSnapshotWhileRecording() }
                }
            }
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        openSettings()
        return true
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let controller, controller.phase != .idle || controller.saving > 0 else { return .terminateNow }
        Task { @MainActor in
            await controller.prepareForQuit()
            NSApp.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    func applicationWillTerminate(_ note: Notification) {
        appLog("Second Listen: terminating")
        engine?.shutdown()
    }

    // MARK: hotkey

    private func registerHotKey() {
        hotKey = nil
        do {
            hotKey = try HotKey(settings.hotkey) { [weak self] in self?.handleDictationKey() }
            hotKeyError = nil
            controller.hotkeyDisplay = hotKey!.spec.display
        } catch {
            hotKeyError = error.localizedDescription
            appLog("Second Listen: \(error.localizedDescription)")
        }
    }

    // MARK: menu bar

    private func updateIcon() {
        guard let button = statusItem?.button else { return }
        var name = "waveform", tint: NSColor? = nil, tip = "Second Listen"
        switch controller?.phase ?? .idle {
        case .recording: name = "waveform.circle.fill"; tint = .systemRed; tip = "Second Listen: recording"
        case .finishing: name = "waveform.circle"; tip = "Second Listen: finishing"
        case .finished: name = "checkmark.bubble"; tip = "Second Listen: ready for review"
        default:
            switch engine?.status ?? .unknown {
            case .loading, .unknown: name = "hourglass"; tip = "Second Listen: \(engine?.status.text ?? "")"
            case .down: name = "waveform.badge.exclamationmark"; tip = "Second Listen: \(engine.status.text)"
            case .ready: break
            }
        }
        var img = NSImage(systemSymbolName: name, accessibilityDescription: tip)
            ?? NSImage(systemSymbolName: "waveform", accessibilityDescription: tip)
        if let tint, let i = img?.withSymbolConfiguration(.init(paletteColors: [tint])) {
            img = i
            img?.isTemplate = false
        } else {
            img?.isTemplate = true
        }
        button.image = img
        button.toolTip = tip
    }

    private func installEditMenu() {
        let main = NSMenu()
        let appMenu = NSMenu()
        appMenu.addItem(item("Settings…", #selector(openSettings), key: ","))
        appMenu.addItem(item("Quit Second Listen", #selector(quit), key: "q"))
        main.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = appMenu
        let edit = NSMenu(title: "Edit")
        for (name, action, key) in [("Undo", "undo:", "z"), ("Cut", "cut:", "x"), ("Copy", "copy:", "c"),
                                    ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")] {
            edit.addItem(withTitle: name, action: NSSelectorFromString(action), keyEquivalent: key)
        }
        edit.addItem(withTitle: "Redo", action: NSSelectorFromString("redo:"), keyEquivalent: "z")
            .keyEquivalentModifierMask = [.command, .shift]
        main.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = edit
        let window = NSMenu(title: "Window")
        window.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        main.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = window
        NSApp.mainMenu = main
    }

    private func handleDictationKey() {
        if let editor = settingsWindow?.editor, let key = editor.recording {
            editor.draft[keyPath: key] = settings.hotkey
            editor.stopRecording()
        } else { controller.toggle() }
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        menu.autoenablesItems = false
        let header = NSMenuItem(title: "Second Listen", action: nil, keyEquivalent: "")
        let view = NSHostingView(rootView: MenuStatus(engine: engine, phase: controller.phase))
        view.frame = NSRect(x: 0, y: 0, width: 292, height: 63)
        header.view = view
        menu.addItem(header)
        Task { await engine.readStats() }
        if let error = hotKeyError {
            menu.addItem(item("Shortcut unavailable…", #selector(openSettings), "exclamationmark.triangle"))
            menu.items.last?.toolTip = error
        }
        menu.addItem(.separator())
        let title: String, symbol: String
        switch controller.phase {
        case .recording: title = "Stop Dictation"; symbol = "stop.circle.fill"
        case .finishing: title = "Finishing…"; symbol = "hourglass"
        case .finished: title = "Verify and Close"; symbol = "checkmark.circle"
        case .idle: title = "Start Dictation"; symbol = "mic"
        }
        let toggle = item(title, #selector(toggleDictation), symbol)
        if let spec = hotKey?.spec { toggle.title += "    \(spec.display)" }
        toggle.isEnabled = controller.phase != .finishing
        menu.addItem(toggle)
        if controller.phase == .recording || controller.phase == .finishing {
            menu.addItem(item("Cancel Dictation    Esc", #selector(cancelTake), "xmark.circle"))
        }
        if controller.phase == .finished, let name = controller.pasteDestination {
            menu.addItem(item("Paste into " + name, #selector(pasteTake), "doc.on.clipboard"))
        }
        let paste = item("Auto-Paste on Stop", #selector(togglePaste), "clipboard")
        paste.state = settings.autoPaste ? .on : .off
        menu.addItem(paste)
        if controller.phase == .finishing {
            menu.addItem(item("Keep in Recovery and Close", #selector(keepForRecovery), "lifepreserver"))
        }
        if controller.phase == .finished {
            menu.addItem(item("Copy Original", #selector(copyOriginal), "doc.on.doc"))
            menu.addItem(item("Review Transcript", #selector(review), "text.magnifyingglass"))
            menu.addItem(item("Save Unverified and Close", #selector(closeUnverified), "tray.and.arrow.down"))
            menu.addItem(item("Discard Without Saving", #selector(discard), "trash"))
        }
        if !controller.recent.isEmpty {
            menu.addItem(item("Copy Last Transcript", #selector(copyRecent), "doc.on.doc"))
            let submenu = NSMenu()
            let originals = NSMenu()
            for (index, transcript) in controller.recent.enumerated() {
                let text = transcript.original
                let title = String(text.prefix(58)).replacingOccurrences(of: "\n", with: " ") + (text.count > 58 ? "…" : "")
                let entry = item(title, #selector(copyRecent))
                entry.tag = index
                submenu.addItem(entry)
                let original = item(title, #selector(copyRecentOriginal))
                original.tag = index
                originals.addItem(original)
            }
            submenu.addItem(.separator())
            let originalMenu = item("Copy Original", nil, "doc.on.doc")
            originalMenu.submenu = originals
            submenu.addItem(originalMenu)
            submenu.addItem(item("Clear Recent Transcripts", #selector(clearRecent), "xmark.circle"))
            let parent = item("Copy Recent", nil, "clock.arrow.circlepath")
            parent.submenu = submenu
            menu.addItem(parent)
        }
        menu.addItem(.separator())
        let models = NSMenu()
        models.autoenablesItems = false
        for (index, preset) in ModelPreset.allCases.enumerated() {
            let option = item(preset.rawValue + "    " + preset.estimate, #selector(selectPreset), preset.icon)
            option.tag = index
            option.state = engine.live?.preset == preset ? .on : .off
            models.addItem(option)
        }
        models.addItem(.separator())
        models.addItem(item("Models & Memory…", #selector(openModels), "slider.horizontal.3"))
        let live = engine.live ?? settings.model
        let preset = item("Model Preset    " + (live.preset?.rawValue ?? "Custom"), nil, "cpu")
        preset.submenu = models
        menu.addItem(preset)
        let check = item("Second Opinion", #selector(toggleCheck), "ear")
        check.state = live.check ? .on : .off
        check.isEnabled = !engine.applying
        menu.addItem(check)
        if case .down = engine.status {
            menu.addItem(item("Start Engine", #selector(startEngine), "play.circle"))
        }
        if engine.problem != nil {
            menu.addItem(item("Review Engine Settings…", #selector(openModels), "exclamationmark.triangle"))
        }
        menu.addItem(.separator())
        menu.addItem(item("History & Statistics…", #selector(openHistory), "clock.arrow.circlepath"))
        menu.addItem(item("Open Sessions Folder", #selector(openSessions), "folder"))
        if FileManager.default.fileExists(atPath: Recovery.directory.path) {
            menu.addItem(item("Open Recovery Folder", #selector(openRecovery), "lifepreserver"))
        }
        menu.addItem(item("Show Engine Log", #selector(openLog), "doc.text"))
        menu.addItem(item("Settings…", #selector(openSettings), "gearshape", key: ","))
        menu.addItem(.separator())
        menu.addItem(item("Quit Second Listen", #selector(quit), "power", key: "q"))
    }

    private func item(_ t: String, _ a: Selector?, _ icon: String? = nil, key: String = "") -> NSMenuItem {
        let i = NSMenuItem(title: t, action: a, keyEquivalent: key)
        i.target = self
        if let icon { i.image = NSImage(systemSymbolName: icon, accessibilityDescription: nil) }
        return i
    }

    @objc private func review() { if controller.phase == .finished { controller.overlay.review() } }
    @objc private func closeUnverified() { controller.close(verified: false) }
    @objc private func clearRecent() { controller.clearRecent() }
    @objc private func openHistory() { openSettings(); settingsWindow?.editor.pane = .history }
    @objc private func openModels() { openSettings(); settingsWindow?.editor.pane = .models }
    @objc private func selectPreset(_ sender: NSMenuItem) {
        var new = settings
        new.model.select(ModelPreset.allCases[sender.tag])
        applyQuickSetting(new)
    }

    @objc private func cancelTake() { controller.escape() }
    @objc private func pasteTake() { controller.paste(manual: true) }
    @objc private func togglePaste() {
        var new = settings
        new.autoPaste.toggle()
        if let error = apply(new) {
            openSettings()
            settingsWindow?.editor.error = error
        } else { settingsWindow?.editor.sync(new) }
    }

    @objc private func toggleCheck() {
        var new = settings
        new.model.check = !(engine.live ?? settings.model).check
        applyQuickSetting(new)
    }

    private func applyQuickSetting(_ new: Settings) {
        if let error = apply(new) {
            openModels()
            settingsWindow?.editor.error = error
        } else {
            settingsWindow?.editor.sync(new)
            if !engine.pending && engine.live != new.model { engine.requestConfiguration() }
        }
    }

    @objc private func copyOriginal() { controller.copyOriginal() }
    @objc private func copyRecentOriginal(_ sender: NSMenuItem) { controller.copyRecent(sender.tag, original: true) }
    @objc private func copyRecent(_ sender: NSMenuItem) { controller.copyRecent(sender.tag) }
    @objc private func keepForRecovery() { controller.keepForRecovery() }
    @objc private func discard() { controller.discard() }
    @objc private func openRecovery() { NSWorkspace.shared.open(Recovery.directory) }
    @objc private func toggleDictation() { controller.toggle() }
    @objc private func startEngine() { engine.ensureRunning() }
    @objc private func quit() { NSApp.terminate(nil) }

    @objc private func openSessions() {
        let url = URL(fileURLWithPath: engine.settings.sessionsFolder)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSWorkspace.shared.open(url)
    }

    @objc private func openLog() {
        if FileManager.default.fileExists(atPath: engine.logURL.path) { NSWorkspace.shared.open(engine.logURL) }
        else { NSWorkspace.shared.open(Settings.directory) }
    }

    @objc private func openSettings() {
        if settingsWindow == nil {
            settingsWindow = SettingsWindowController(settings: settings, engine: engine) { [weak self] new in
                self?.apply(new) ?? nil
            }
        }
        settingsWindow?.show()
    }

    /// Returns an error message if the new settings can't be used.
    private func apply(_ new: Settings) -> String? {
        guard let dictation = HotKey.parse(new.hotkey) else { return "Record a dictation shortcut." }
        let review = HotKey.parse(new.reviewHotkey)
        if !new.reviewHotkey.isEmpty && review == nil { return "Record a review shortcut." }
        if review?.keyCode == dictation.keyCode && review?.modifiers == dictation.modifiers {
            return "Use different shortcuts for dictation and review."
        }
        for spec in [dictation, review].compactMap({ $0 }) {
            if ["⌘Return", "⌘Enter", "⌘Keypadenter", "Escape"].contains(spec.display) {
                return "That shortcut is reserved for closing the transcript."
            }
        }
        guard let url = URLComponents(string: new.engineURL), ["http", "https"].contains(url.scheme),
              let host = url.host, !host.isEmpty, url.query == nil, url.fragment == nil,
              url.user == nil, url.password == nil, (1...65535).contains(url.port ?? 80)
        else { return "Enter an HTTP or HTTPS engine URL with a valid host and port." }
        guard new.sessionsFolder.hasPrefix("/") else { return "Choose an absolute sessions folder." }
        if new.launchChanged(from: settings) {
            guard let exe = new.resolvedEngineCommand.first, exe.hasPrefix("/"),
                  FileManager.default.isExecutableFile(atPath: exe) else { return "Choose an executable with an absolute path." }
            if Settings.runtime == nil && new.engineCommand.isEmpty && !FileManager.default.fileExists(atPath: new.projectRoot + "/engine/server.py") {
                return "Choose the project folder containing engine/server.py."
            }
        }
        let old = settings
        do {
            // Reserve replacements first so a conflict leaves all old preferences intact.
            let replacement = new.hotkey == old.hotkey ? nil : try HotKey(new.hotkey) { [weak self] in self?.handleDictationKey() }
            if new.reviewHotkey != old.reviewHotkey && review != nil {
                _ = try HotKey(new.reviewHotkey) {}
            }
            try new.save()
            if let replacement {
                hotKey = replacement
                hotKeyError = nil
                controller.hotkeyDisplay = replacement.spec.display
                controller.overlay.updateFooter(hotkey: replacement.spec.display)
            }
        } catch { return error.localizedDescription }
        if new.autoPaste && !old.autoPaste { DictationController.requestPasteAccess() }
        settings = new
        // Never redirect outstanding audio, edits, or saves to a different server.
        engine.settings.model = new.model
        controller.settings = new
        if new.model != old.model { engine.requestConfiguration() }
        return nil
    }
}

private struct MenuStatus: View {
    @ObservedObject var engine: EngineManager
    let phase: DictationController.Phase

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Circle().fill(phase == .recording ? .red : engine.status.isReady && engine.problem == nil ? .green : .orange)
                    .frame(width: 8, height: 8)
                Text(phase == .recording ? "Recording" : "Second Listen").font(.headline)
                Spacer()
                if let m = engine.memory { Text("\(m.active) MiB").monospacedDigit().foregroundStyle(.secondary) }
            }
            Text(detail).font(.callout).foregroundStyle(.secondary).lineLimit(1)
        }.padding(.horizontal, 16).frame(width: 292, height: 63)
    }

    private var detail: String {
        if engine.applying { return "Switching models…" }
        if engine.pending { return engine.status.isReady ? "Waiting for dictation to finish…" : "Waiting for engine…" }
        if engine.problem != nil { return "Check engine settings" }
        if engine.loadingCheck { return "Nano ready · Loading 2B…" }
        return engine.live?.summary ?? engine.status.text
    }
}
