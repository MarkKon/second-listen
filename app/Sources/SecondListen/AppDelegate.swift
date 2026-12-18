import AppKit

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
        controller.onPhaseChange = { [weak self] in self?.updateIcon() }

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        let menu = NSMenu()
        menu.delegate = self
        statusItem.menu = menu
        updateIcon()

        registerHotKey()
        engine.ensureRunning()
        engine.startMonitor()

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
            hotKey = try HotKey(settings.hotkey) { [weak self] in self?.controller.toggle() }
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

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        let st = NSMenuItem(title: engine.status.text + (engine.startedByUs ? " (started by Second Listen)" : ""), action: nil, keyEquivalent: "")
        st.isEnabled = false
        menu.addItem(st)
        if let e = hotKeyError {
            let i = NSMenuItem(title: "Shortcut: \(e)", action: nil, keyEquivalent: "")
            i.isEnabled = false
            menu.addItem(i)
        }
        menu.addItem(.separator())
        let title: String
        switch controller.phase {
        case .recording: title = "Stop Dictation"
        case .finishing: title = "Finishing…"
        case .finished: title = "All Correct, Close"
        default: title = "Start Dictation"
        }
        let toggle = NSMenuItem(title: title, action: #selector(toggleDictation), keyEquivalent: "")
        toggle.target = self
        if let spec = hotKey?.spec { toggle.title += "    \(spec.display)" }
        toggle.isEnabled = controller.phase != .finishing
        menu.addItem(toggle)
        if controller.phase == .finishing {
            menu.addItem(item("Keep in Recovery and Close", #selector(keepForRecovery)))
        }
        if controller.phase == .finished {
            menu.addItem(item("Discard Without Saving", #selector(discard)))
        }
        if !controller.recent.isEmpty {
            menu.addItem(item("Copy Last Transcript", #selector(copyRecent)))
            let submenu = NSMenu()
            for (index, text) in controller.recent.enumerated() {
                let title = String(text.prefix(58)) + (text.count > 58 ? "…" : "")
                let entry = item(title, #selector(copyRecent))
                entry.tag = index
                submenu.addItem(entry)
            }
            let parent = NSMenuItem(title: "Copy Recent", action: nil, keyEquivalent: "")
            parent.submenu = submenu
            menu.addItem(parent)
        }
        if FileManager.default.fileExists(atPath: Recovery.directory.path) {
            menu.addItem(item("Open Recovery Folder", #selector(openRecovery)))
        }
        if case .down = engine.status {
            menu.addItem(item("Start Engine", #selector(startEngine)))
        }
        menu.addItem(.separator())
        menu.addItem(item("Open Sessions Folder", #selector(openSessions)))
        menu.addItem(item("Settings…", #selector(openSettings), key: ","))
        menu.addItem(item("Show Engine Log", #selector(openLog)))
        menu.addItem(.separator())
        menu.addItem(item("Quit Second Listen", #selector(quit), key: "q"))
    }

    private func item(_ t: String, _ a: Selector, key: String = "") -> NSMenuItem {
        let i = NSMenuItem(title: t, action: a, keyEquivalent: key)
        i.target = self
        return i
    }

    @objc private func copyRecent(_ sender: NSMenuItem) { controller.copyRecent(sender.tag) }
    @objc private func keepForRecovery() { controller.keepForRecovery() }
    @objc private func discard() { controller.discard() }
    @objc private func openRecovery() { NSWorkspace.shared.open(Recovery.directory) }
    @objc private func toggleDictation() { controller.toggle() }
    @objc private func startEngine() { engine.ensureRunning() }
    @objc private func quit() { NSApp.terminate(nil) }

    @objc private func openSessions() {
        let url = URL(fileURLWithPath: settings.sessionsFolder)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSWorkspace.shared.open(url)
    }

    @objc private func openLog() {
        if FileManager.default.fileExists(atPath: engine.logURL.path) { NSWorkspace.shared.open(engine.logURL) }
        else { NSWorkspace.shared.open(Settings.directory) }
    }

    @objc private func openSettings() {
        if settingsWindow == nil {
            settingsWindow = SettingsWindowController(settings: settings) { [weak self] new in
                self?.apply(new) ?? nil
            }
        }
        settingsWindow?.show(settings: settings)
    }

    /// Returns an error message if the new settings can't be used.
    private func apply(_ new: Settings) -> String? {
        guard HotKey.parse(new.hotkey) != nil else { return HotKey.Failure.invalid(new.hotkey).errorDescription }
        let old = settings
        settings = new
        settings.save()
        if new.hotkey != old.hotkey {
            registerHotKey()
            if let e = hotKeyError {
                settings.hotkey = old.hotkey
                settings.save()
                registerHotKey()
                return e
            }
        }
        client.base = new.engineURL
        engine.settings = new
        controller.settings = new
        return nil
    }
}
