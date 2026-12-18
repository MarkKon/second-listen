import AppKit
import AVFoundation

/// One dictation at a time: start → stream audio → stop → wait until settled → copy → save/dismiss.
@MainActor
final class DictationController {
    enum Phase: Equatable { case idle, recording, finishing, finished }

    private(set) var phase: Phase = .idle { didSet { onPhaseChange?(); updateFinishKeys() } }
    var onPhaseChange: (() -> Void)?

    var settings: Settings {
        didSet {
            applySettings()
            recent = Array(recent.prefix(min(20, max(0, settings.recentCount))))
            if phase != .idle, let state { overlay.render(state) }
            if phase == .finished {
                if oldValue.reviewHotkey != settings.reviewHotkey {
                    reviewKey = nil
                    finishKeys.removeAll()
                    updateFinishKeys()
                }
                if oldValue.autoHideSeconds != settings.autoHideSeconds {
                    hideTimer?.invalidate()
                    lastInteraction = Date()
                    scheduleAutoHide()
                }
            }
        }
    }
    let client: EngineClient
    let engine: EngineManager
    let capture: AudioCapture
    let overlay = OverlayController()
    var hotkeyDisplay = "⌥Space"
    /// Test hooks
    var testSnapshotDir: URL?
    var testEdit: String?
    var testQuitWhenDone = false
    var testFinishKey: String?
    var testEditDuring: String?
    private var escapeKey: HotKey?
    private var finishKeys: [HotKey] = []
    private var acceptWhenSettled = false
    private var editTask: Task<Void, Never>?

    private var sid: String?
    private var state: SessionState?
    private var uploadTask: Task<Void, Never>?
    private(set) var saving = 0
    private var saveTask: Task<Void, Never>?
    private var pcm = Data()
    private var documentEdited = false
    private final class SyncStatus { var failed = false }
    private var sync = SyncStatus()
    private(set) var recent: [ClipboardTranscript] = []
    private var reviewKey: HotKey?
    private var clockTimer: Timer?
    private var hideTimer: Timer?
    private var startedAt = Date()
    private var lastInteraction = Date()
    private var status = "", statusIsError = false
    private var player: AVAudioPlayer?
    private var lastCopied: ClipboardTranscript?
    private var destination: NSRunningApplication?
    private var useOriginal = false

    init(settings: Settings, client: EngineClient, engine: EngineManager, capture: AudioCapture) {
        self.settings = settings
        self.client = client
        self.engine = engine
        self.capture = capture
        capture.onLevel = { [weak self] l in self?.overlay.setLevel(l) }
        capture.onSourceEnded = { [weak self] in
            guard let self, self.phase == .recording else { return }
            appLog("Second Listen: test audio ended, stopping")
            self.stop()
        }
        overlay.onSegmentEdited = { [weak self] seg, text in self?.postEdit(seg, text) }
        overlay.onTypedEdited = { [weak self] after, text in self?.postTyped(after, text) }
        overlay.onMerge = { [weak self] ids, text in self?.postMerge(ids, text) }
        overlay.onDocumentChanged = { [weak self] in
            self?.documentEdited = true
            self?.lastInteraction = Date()
            if self?.phase == .finished { self?.recopyIfChanged() }
        }
        overlay.onReplay = { [weak self] seg, word in self?.replay(seg, word: word) }
        overlay.onKey = { [weak self] e in self?.handleKey(e) ?? false }
        overlay.onInteraction = { [weak self] in self?.lastInteraction = Date() }
        overlay.onButton = { [weak self] id in self?.close(verified: id == "verify") }

        applySettings()
    }

    private func applySettings() {
        overlay.vocabulary = settings.vocabulary
        overlay.threshold = settings.uncertaintyThreshold
        overlay.maxHighlights = settings.maxHighlightsPerPhrase
    }

    // MARK: start / stop

    func toggle() {
        switch phase {
        case .idle: start()
        case .finished: close(verified: true)          // second press = all correct, close
        case .recording: stop()
        case .finishing:                                // pressed again before the last phrase settled
            acceptWhenSettled = true
            setStatus("Closing as soon as the last phrase settles…")
        }
    }

    func start() {
        guard phase == .idle else { return }
        reset()
        destination = NSWorkspace.shared.frontmostApplication
        capture.microphone = settings.microphone
        overlay.render(nil)
        overlay.setPlaceholder("Listening…")
        overlay.show()
        if !capture.isTest {
            switch AVCaptureDevice.authorizationStatus(for: .audio) {
            case .authorized: break
            case .notDetermined:
                setStatus("Asking for microphone access…")
                overlay.setMode(.waiting, hotkey: hotkeyDisplay)
                AVCaptureDevice.requestAccess(for: .audio) { ok in
                    DispatchQueue.main.async {
                        if ok { self.start() } else { self.micDenied() }
                    }
                }
                return
            default:
                micDenied(); return
            }
        }
        engine.ensureRunning()
        beginRecording()
    }

    private func micDenied() {
        phase = .idle
        overlay.setMode(.message, hotkey: hotkeyDisplay)
        overlay.setPlaceholder("Microphone access is off. Turn it on in System Settings › Privacy & Security › Microphone › Second Listen.")
        setStatus("No microphone access", error: true)
        scheduleHide(after: 8)
    }

    private func reset() {
        sid = nil; state = nil
        pcm = Data()
        documentEdited = false
        sync = SyncStatus()
        acceptWhenSettled = false
        editTask = nil
        lastCopied = nil
        useOriginal = false
        status = ""; statusIsError = false
        hideTimer?.invalidate()
    }

    private func beginRecording() {
        do { try capture.beginTake() } catch {
            phase = .idle
            setStatus("Microphone: \(error.localizedDescription)", error: true)
            overlay.setMode(.message, hotkey: hotkeyDisplay)
            scheduleHide(after: 6)
            return
        }
        phase = .recording
        appLog("Second Listen: recording (\(capture.isTest ? "test audio" : "microphone"))")
        startedAt = Date()
        overlay.setPlaceholder("Listening…")
        overlay.setMode(.recording, hotkey: hotkeyDisplay)
        setStatus("")
        startClock()
        uploadTask = Task { @MainActor in await stream() }
    }

    /// Keep a full local take until save succeeds. The engine reports the length
    /// it received, so a dropped POST response needn't duplicate the last chunk.
    private func stream() async {
        var sent = 0
        var probe = false
        var stopped = false
        var offline = false
        var recoveryOnly = false
        while !Task.isCancelled {
            let ending = phase == .finishing
            pcm.append(capture.drain())
            if recoveryOnly {
                if ending { finish(lost: true); return }
                try? await Task.sleep(nanoseconds: 250_000_000)
                continue
            }
            do {
                if sid == nil {
                    if !engine.status.isReady {
                        setStatus("Buffering locally · waiting for engine…")
                        try await Task.sleep(nanoseconds: 100_000_000)
                        continue
                    }
                    // Let start return an ID even if Escape arrives during the request.
                    let st = try await Task { [client] in try await client.start() }.value
                    guard !Task.isCancelled else {
                        Task { [client] in await client.cancel(st.id) }
                        return
                    }
                    sid = st.id
                    apply(st)
                    overlay.sendInitialNote()
                }
                guard let id = sid else { return }
                let st: SessionState
                if probe {
                    st = try await client.state(id)
                    guard !Task.isCancelled else { return }
                    sent = Int((st.seconds * 16000).rounded()) * 2
                    guard sent >= 0, sent <= pcm.count else { throw EngineError.bad("Unexpected audio length") }
                    stopped = st.stopped
                    probe = false
                } else if sent < pcm.count {
                    let end = min(sent + 320000, pcm.count)
                    st = try await client.sendAudio(id, pcm.subdata(in: sent..<end))
                    sent = end
                } else if ending && !stopped {
                    st = try await client.stop(id)
                    stopped = true
                } else {
                    st = try await client.state(id)
                }
                guard !Task.isCancelled else { return }
                if offline || status.hasPrefix("Buffering") {
                    offline = false
                    setStatus(phase == .recording ? "" : "Finishing…")
                }
                apply(st)
                if ending && st.done {
                    finish()
                    // Copy immediately. Late checks can add review targets while the panel stays open.
                    for _ in 0..<200 {
                        guard phase == .finished, sid == id, (state?.checksPending ?? 0) > 0 else { break }
                        try await Task.sleep(nanoseconds: 100_000_000)
                        guard phase == .finished, sid == id else { return }
                        if let late = try? await client.state(id), phase == .finished, sid == id { apply(late) }
                    }
                    return
                }
                if sent == pcm.count && (!ending || stopped) {
                    try await Task.sleep(nanoseconds: ending ? 30_000_000 : 100_000_000)
                }
            } catch {
                guard !Task.isCancelled, phase == .recording || phase == .finishing else { return }
                if case EngineError.http(let code, _) = error, code == 404 || code == 400 {
                    if documentEdited || code == 400 {
                        // A fresh decode may split phrases differently. Never attach old labels by ID.
                        recoveryOnly = true
                        sync.failed = true
                        setStatus("Session lost · recording locally for recovery", error: true)
                        continue
                    }
                    sid = nil; state = nil; sent = 0; stopped = false
                    overlay.render(nil)
                }
                probe = sid != nil
                if !offline { appLog("Second Listen: buffering locally: \(error.localizedDescription)") }
                offline = true
                setStatus("Buffering locally · reconnecting…")
                try? await Task.sleep(nanoseconds: 750_000_000)
            }
        }
    }

    /// Escape hatch if the engine remains unavailable after Stop.
    func keepForRecovery() {
        guard phase == .finishing else { return }
        uploadTask?.cancel()
        pcm.append(capture.drain())
        let transcript = overlay.clipboardTranscript()
        let text = transcript.original
        if !text.isEmpty { copy(transcript) }
        phase = .idle
        overlay.hide()
        recover(pcm, text: text, error: EngineError.bad("Manual recovery"))
        pcm = Data()
    }

    func stop() {
        guard phase == .recording else { return }
        appLog("Second Listen: stop after \(String(format: "%.2f", Date().timeIntervalSince(startedAt))) s")
        capture.endTake()
        phase = .finishing
        clockTimer?.invalidate()
        overlay.setMode(.finishing, hotkey: hotkeyDisplay)
        if !status.hasPrefix("Buffering") { setStatus("Finishing…") }
    }

    /// The engine says everything is settled (joins included), so the text is final: copy it now.
    private func finish(lost: Bool = false) {
        player?.stop()
        appLog("Second Listen: finished session \(sid ?? "-") (\(state?.segments.count ?? 0) phrases\(lost ? ", engine lost it" : ""))")
        phase = .finished
        let transcript = overlay.clipboardTranscript()
        let text = transcript.original
        if text.isEmpty {
            if lost {
                phase = .idle
                recover(pcm, text: text, error: EngineError.bad("Session lost"))
                pcm = Data()
                return
            }
            pcm = Data()
            overlay.setPlaceholder("Nothing heard.")
            overlay.setMode(.message, hotkey: hotkeyDisplay)
            setStatus("Nothing heard")
            phase = .idle
            scheduleHide(after: 1.2)
            return
        }
        copy(transcript)
        let n = transcript.cleaned.split(separator: " ").count
        setStatus("Copied ✓ · \(n) word\(n == 1 ? "" : "s")")
        if settings.autoPaste && !lost && !capture.isTest { paste(manual: false) }
        if lost { setStatus("Session lost · copied partial text · close for recovery", error: true) }
        overlay.setMode(.finished, hotkey: hotkeyDisplay)
        runTestHooksAfterFinish()
        if acceptWhenSettled && !lost {          // ⌥Space was pressed again while finishing
            close(verified: true)
            return
        }
        updateFinishKeys()
        lastInteraction = Date()
        scheduleAutoHide()
    }

    var pasteDestination: String? {
        guard !capture.isTest, let destination, destination != .current, !destination.isTerminated else { return nil }
        return destination.localizedName
    }

    // Explicit paste can return to the named app. Automatic paste never switches apps.
    func paste(manual: Bool) {
        guard phase == .finished, !capture.isTest else { return }
        let transcript = overlay.clipboardTranscript()
        let text = useOriginal ? transcript.original : transcript.cleaned
        guard !text.isEmpty else { return }
        if manual { copy(transcript) }
        guard let app = destination, pasteDestination != nil else {
            setStatus("Copied · original app unavailable")
            return
        }
        guard AXIsProcessTrusted() else {
            setStatus("Copied · allow Accessibility to paste")
            if manual { Self.requestPasteAccess() }
            return
        }
        guard manual || (app.isActive && !overlay.panel.isKeyWindow) else {
            setStatus("Copied · focus changed")
            return
        }
        if manual { app.activate() }
        let revision = NSPasteboard.general.changeCount
        let currentTake = sync
        Task { @MainActor in
            // Let the menu close and the shortcut modifiers come up before sending ⌘V.
            for _ in 0..<20 {
                try? await Task.sleep(for: .milliseconds(25))
                guard sync === currentTake, destination == app else { return }
                if app.isActive && !overlay.panel.isKeyWindow &&
                    NSEvent.modifierFlags.intersection([.command, .option, .control, .shift]).isEmpty { break }
                if !manual && !app.isActive { break }
            }
            guard app.isActive, !app.isTerminated, !overlay.panel.isKeyWindow,
                  NSEvent.modifierFlags.intersection([.command, .option, .control, .shift]).isEmpty,
                  NSPasteboard.general.changeCount == revision,
                  NSPasteboard.general.string(forType: .string) == text,
                  let down = CGEvent(keyboardEventSource: nil, virtualKey: 9, keyDown: true),
                  let up = CGEvent(keyboardEventSource: nil, virtualKey: 9, keyDown: false) else {
                if phase == .finished { setStatus("Paste skipped · check focus and clipboard") }
                return
            }
            for event in [down, up] {
                event.flags = .maskCommand
                event.postToPid(app.processIdentifier)
            }
            if phase == .finished { setStatus("Paste sent to " + (app.localizedName ?? "app")) }
        }
    }

    static func requestPasteAccess() {
        let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true]
        _ = AXIsProcessTrustedWithOptions(options as CFDictionary)
    }

    func copyOriginal() {
        guard phase == .finished else { return }
        useOriginal = true
        copy(overlay.clipboardTranscript())
    }

    private func copy(_ transcript: ClipboardTranscript) {
        let text = useOriginal ? transcript.original : transcript.cleaned
        guard !text.isEmpty else { return }
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        lastCopied = transcript
    }

    private func apply(_ st: SessionState) {
        guard st.id == sid, phase != .idle else { return }
        state = st
        overlay.render(st)
        if phase == .recording { updateClock() }
        if phase == .finished { recopyIfChanged() }   // e.g. a late revision: the clipboard always holds the final text
        overlay.canMerge = client.canMerge
    }

    // MARK: fixing

    /// Edits are sent in order (each waits for the previous), so the engine sees them as typed.
    private func chain(_ what: String, _ op: @escaping (String) async throws -> SessionState) {
        guard let sid else { return }
        let failure = sync
        let previous = editTask
        editTask = Task { @MainActor in
            await previous?.value
            do {
                let st = try await op(sid)
                guard self.sid == sid else { return }
                apply(st)
            } catch {
                appLog("Second Listen: \(what) failed: \(error.localizedDescription)")
                failure.failed = true
                if self.sid == sid, phase != .idle { setStatus("Fix not sent: \(error.localizedDescription)", error: true) }
            }
        }
    }

    private func postEdit(_ seg: Int, _ text: String) {
        chain("edit") { [client] sid in try await client.edit(sid, segment: seg, text: text) }
    }

    /// Typed text goes to the engine only if it supports it; otherwise it stays local (and in the clipboard).
    private func postTyped(_ after: Int, _ text: String) {
        guard client.canType, sid != nil else { return }
        chain("typed") { [client] sid in try await client.typed(sid, after: after, text: text) }
    }

    private func postMerge(_ ids: [Int], _ text: String) {
        guard let first = ids.first else { return }
        chain("merge") { [client, weak self] sid in
            let st = try await client.merge(sid, segments: ids, text: text)
            await MainActor.run { guard self?.sid == sid else { return }; self?.overlay.mergeResolved(first: first, state: st) }
            return st
        }
    }

    private func recopyIfChanged() {
        let transcript = overlay.clipboardTranscript()
        let text = transcript.original
        guard !text.isEmpty, transcript != lastCopied else { return }
        copy(transcript)
        setStatus("Copied ✓ (updated)")
    }

    private func replay(_ seg: Int, word: Int?) {
        guard let sid else { return }
        Task { @MainActor in
            do {
                let wav = try await client.segmentAudio(sid, seg, word: word)
                guard self.sid == sid, phase != .idle else { return }
                player?.stop()
                player = try AVAudioPlayer(data: wav)
                player?.play()
            } catch {
                setStatus("Replay failed: \(error.localizedDescription)", error: true)
            }
        }
    }

    // MARK: finishing: one key closes

    /// Keys typed into the overlay while it has focus (and no phrase is being fixed).
    private func handleKey(_ e: NSEvent) -> Bool {
        let flags = e.modifierFlags.intersection(.deviceIndependentFlagsMask)
        let isEnter = e.keyCode == 36 || e.keyCode == 76
        if phase == .finished, e.keyCode == 51,
           flags.intersection([.command, .option, .control, .shift]) == .command {
            discard()
            return true
        }
        if e.keyCode == 53 {                                 // Esc
            escape()
            return true
        }
        if phase == .finished && isEnter && flags.contains(.command) { close(verified: true); return true }
        return false
    }

    func escape() {
        switch phase {
        case .idle: return
        case .finished: close(verified: false)
        case .recording, .finishing:
            if phase == .recording { capture.endTake() }
            clockTimer?.invalidate()
            uploadTask?.cancel()
            _ = capture.drain()
            if let sid { Task { [client] in await client.cancel(sid) } }
            phase = .idle
            player?.stop()
            overlay.hide()
            overlay.render(nil)
            reset()
        }
    }

    // Escape follows the whole take. Verification shortcuts only belong to review.
    private func updateFinishKeys() {
        if phase == .idle { escapeKey = nil }
        else if escapeKey == nil {
            do { escapeKey = try HotKey("escape") { [weak self] in self?.escape() } }
            catch { appLog("Second Listen: Escape unavailable: \(error.localizedDescription)") }
        }
        let want = phase == .finished && overlay.isVisible
        if !want { reviewKey = nil }
        if want && finishKeys.isEmpty {
            if !settings.reviewHotkey.isEmpty {
                do { reviewKey = try HotKey(settings.reviewHotkey) { [weak self] in self?.overlay.review() } }
                catch { appLog("Second Listen: review shortcut: \(error.localizedDescription)") }
            }
            overlay.reviewShortcut = reviewKey?.spec.display ?? "Click to"
            for spec in ["cmd+return", "cmd+keypadenter"] {
                do { finishKeys.append(try HotKey(spec) { [weak self] in self?.close(verified: true) }) }
                catch { appLog("Second Listen: could not register \(spec): \(error.localizedDescription)") }
            }
        } else if !want && !finishKeys.isEmpty {
            finishKeys.removeAll()          // deinit unregisters
        }
    }

    func discard() {
        guard phase == .finished else { return }
        appLog("Second Listen: discarded \(sid ?? "-")")
        phase = .idle
        hideTimer?.invalidate()
        player?.stop()
        overlay.hide()
        overlay.render(nil)
        reset()
    }

    func clearRecent() { recent.removeAll() }

    func copyRecent(_ index: Int, original: Bool = false) {
        guard recent.indices.contains(index) else { return }
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(original ? recent[index].original : recent[index].cleaned, forType: .string)
    }

    @discardableResult
    func close(verified: Bool) -> Task<Void, Never>? {
        guard phase == .finished else { return nil }
        overlay.flushPendingEdits()
        let transcript = overlay.clipboardTranscript()
        let text = transcript.original
        if !text.isEmpty {
            let expected = useOriginal ? text : transcript.cleaned
            if transcript != lastCopied || (verified && NSPasteboard.general.string(forType: .string) != expected) {
                copy(transcript)
            }
            recent.insert(transcript, at: 0)
            recent = Array(recent.prefix(min(20, max(0, settings.recentCount))))
        }
        phase = .idle
        hideTimer?.invalidate()
        player?.stop()
        overlay.hide()
        guard let sid, state?.segments.isEmpty == false || sync.failed else {
            if sync.failed { recover(pcm, text: text, error: EngineError.bad("No active session")) }
            pcm = Data()
            return nil
        }
        let labels = overlay.phraseTexts()
        let failure = sync
        let pendingEdits = editTask
        let audio = pcm
        pcm = Data()
        saving += 1
        let priorSave = saveTask
        let task = Task { @MainActor in
            defer { saving -= 1 }
            await priorSave?.value
            await pendingEdits?.value
            do {
                guard !failure.failed else { throw EngineError.bad("Unsynced corrections") }
                let final = try await client.state(sid)
                let actual = final.segments.map { $0.text.split(whereSeparator: \.isWhitespace).joined(separator: " ") }
                guard final.done, actual.filter({ !$0.isEmpty }) == labels else {
                    throw EngineError.bad("Transcript changed before save")
                }
                let path = try await client.save(sid, verified: verified)
                appLog("Second Listen: saved \(path) verified=\(verified)")
            } catch {
                recover(audio, text: text, error: error)
            }
        }
        saveTask = task
        return task
    }

    private func recover(_ audio: Data, text: String, error: Error) {
        appLog("Second Listen: save failed: \(error.localizedDescription)")
        guard !capture.isTest else { return }
        do {
            try Recovery.write(audio, text: text)
            if phase == .idle {
                overlay.show()
                overlay.setMode(.message, hotkey: hotkeyDisplay)
                setStatus("Unsaved · audio and text in Recovery", error: true)
                scheduleHide(after: 8)
            }
        } catch {
            appLog("Second Listen: recovery failed: \(error)")
            if phase == .idle {
                overlay.show()
                overlay.setMode(.message, hotkey: hotkeyDisplay)
                setStatus("Could not save recovery · check disk space", error: true)
            }
        }
    }

    private func scheduleAutoHide() {
        guard settings.autoHideSeconds > 0 else { return }
        hideTimer?.invalidate()
        hideTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.phase == .finished else { return }
                if self.overlay.hasFocus || self.overlay.mouseInside { self.lastInteraction = Date(); return }
                if Date().timeIntervalSince(self.lastInteraction) >= self.settings.autoHideSeconds { self.close(verified: false) }
            }
        }
    }

    /// Hide the overlay after `s` seconds unless a new dictation has started meanwhile.
    private func scheduleHide(after s: Double) {
        hideTimer?.invalidate()
        hideTimer = Timer.scheduledTimer(withTimeInterval: s, repeats: false) { [weak self] _ in
            Task { @MainActor in if self?.phase == .idle { self?.overlay.hide() } }
        }
    }

    // MARK: header

    private func setStatus(_ s: String, error: Bool = false) {
        status = s; statusIsError = error
        updateHeader()
    }

    private func startClock() {
        clockTimer?.invalidate()
        clockTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.updateClock() }
        }
    }

    private func updateClock() { updateHeader() }

    private func updateHeader() {
        let secs: Double
        switch phase {
        case .recording: secs = Date().timeIntervalSince(startedAt)
        default: secs = state?.seconds ?? 0
        }
        let t = String(format: "%d:%02d", Int(secs) / 60, Int(secs) % 60)
        var s = status
        if s.isEmpty, phase == .recording, let ms = state?.decodeMs { s = "\(Int(ms)) ms per pass" }
        overlay.setHeader(recording: phase == .recording, time: t, status: s, error: statusIsError)
    }

    // MARK: quitting

    /// Before quitting: stop a running take and save anything unsaved (unverified).
    func prepareForQuit() async {
        destination = nil
        if phase == .recording { stop() }
        for _ in 0..<50 where phase == .finishing { try? await Task.sleep(nanoseconds: 100_000_000) }
        if phase == .finishing { keepForRecovery() }
        if phase == .finished { close(verified: false) }
        await saveTask?.value
    }

    // MARK: test hooks

    private func runTestHooksAfterFinish() {
        let snapDir = testSnapshotDir
        if let snapDir { overlay.snapshot(to: snapDir.appendingPathComponent("overlay-finished.png")) }
        appLog("Second Listen TEST: finished sid=\(sid ?? "-") renders=\(overlay.renderStats) text=\(state?.fullText ?? "")")
        guard testEdit != nil || testQuitWhenDone || testFinishKey != nil else { return }
        Task { @MainActor in
            if let edit = testEdit { await runTestEdits(edit, label: "after finish") }
            if let key = testFinishKey {
                try? await Task.sleep(nanoseconds: 800_000_000)
                appLog("Second Listen TEST: finishing with \(key)")
                if key == "discard" { discard() } else if key == "hotkey" { toggle() } else { close(verified: key == "verify") }
                try? await Task.sleep(nanoseconds: 300_000_000)
                if let snapDir, overlay.isVisible { overlay.snapshot(to: snapDir.appendingPathComponent("overlay-closing.png")) }
                try? await Task.sleep(nanoseconds: 1_200_000_000)
                if key != "discard", let last = recent.first {
                    copyRecent(0)
                    appLog("Second Listen TEST: recopy matched=\(NSPasteboard.general.string(forType: .string) == last.cleaned)")
                }
                appLog("Second Listen TEST: after finish phase=\(phase) panel visible=\(overlay.panel.isVisible) finish keys=\(finishKeys.count)")
                appLog("Second Listen TEST: clipboard=\(NSPasteboard.general.string(forType: .string) ?? "")")
            }
            if testQuitWhenDone {
                try? await Task.sleep(nanoseconds: 500_000_000)
                if phase == .finished { await close(verified: false)?.value }
                appLog("Second Listen TEST: quitting")
                await saveTask?.value
                NSApp.terminate(nil)
            }
        }
    }

    /// ops separated by "||": "find=>replacement"; find "$END" = caret at the very end.
    func runTestEdits(_ edit: String, label: String) async {
        for op in edit.components(separatedBy: "||") {
            try? await Task.sleep(nanoseconds: 400_000_000)
            let parts = op.components(separatedBy: "=>")
            guard parts.count == 2 else { continue }
            let ok = overlay.typeForTest(find: parts[0], text: parts[1])
            appLog("Second Listen TEST (\(label)): edit \(op.debugDescription) accepted=\(ok)")
        }
        if let snapDir = testSnapshotDir {
            overlay.snapshot(to: snapDir.appendingPathComponent("overlay-edits-\(label.replacingOccurrences(of: " ", with: "-")).png"))
        }
        try? await Task.sleep(nanoseconds: 1_500_000_000)      // the debounced edits go out
        appLog("Second Listen TEST (\(label)): document=\(overlay.clipboardTranscript().original)")
        appLog("Second Listen TEST (\(label)): engine text=\(state?.fullText ?? "")")
        appLog("Second Listen TEST (\(label)): clipboard=\(NSPasteboard.general.string(forType: .string) ?? "")")
    }

    func testSnapshotWhileRecording() {
        guard let dir = testSnapshotDir else { return }
        overlay.snapshot(to: dir.appendingPathComponent("overlay-recording.png"))
    }
}
