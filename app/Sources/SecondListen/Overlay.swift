import AppKit

/// A floating, non-activating panel. It can become key (so fixes can be typed) without activating the app.
final class OverlayPanel: NSPanel {
    var keyHandler: ((NSEvent) -> Bool)?

    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }

    override func sendEvent(_ e: NSEvent) {
        if e.type == .keyDown, let h = keyHandler, h(e) { return }
        super.sendEvent(e)
    }
}

/// The transcript: one plain editable text view. Engine updates are held back while the mouse is down.
final class TranscriptView: NSTextView {
    weak var overlay: OverlayController?

    override func mouseDown(with e: NSEvent) {
        overlay?.interaction()
        if e.modifierFlags.contains(.option) {
            let point = convert(e.locationInWindow, from: nil)
            if let layout = layoutManager, let container = textContainer {
                let origin = textContainerOrigin
                let location = NSPoint(x: point.x - origin.x, y: point.y - origin.y)
                overlay?.replayWord(at: layout.characterIndex(for: location, in: container,
                                                             fractionOfDistanceBetweenInsertionPoints: nil))
            }
            return
        }
        overlay?.mouseTracking = true
        super.mouseDown(with: e)            // runs the selection loop until mouse up
        overlay?.mouseTracking = false
    }

    @objc func undo(_ sender: Any?) { overlay?.restore(redo: false) }
    @objc func redo(_ sender: Any?) { overlay?.restore(redo: true) }

    override func paste(_ sender: Any?) { pasteAsPlainText(sender) }
}

/// Small horizontal level meter.
final class LevelMeter: NSView {
    var level: Float = 0 { didSet { needsDisplay = true } }
    override var intrinsicContentSize: NSSize { NSSize(width: 54, height: 6) }
    override func draw(_ dirtyRect: NSRect) {
        let r = bounds.insetBy(dx: 0, dy: max(0, (bounds.height - 6) / 2))
        NSColor.tertiaryLabelColor.withAlphaComponent(0.35).setFill()
        NSBezierPath(roundedRect: r, xRadius: 3, yRadius: 3).fill()
        let db = 20 * log10(max(level, 1e-5))       // RMS on a -55…-5 dB scale
        let f = CGFloat(max(0, min(1, (db + 55) / 50)))
        guard f > 0.01 else { return }
        var fill = r
        fill.size.width = max(6, r.width * f)
        (f > 0.92 ? NSColor.systemOrange : NSColor.systemGreen).setFill()
        NSBezierPath(roundedRect: fill, xRadius: 3, yRadius: 3).fill()
    }
}

/// What the overlay shows in its footer.
enum OverlayMode { case hidden, waiting, recording, finishing, finished, message }

/// The overlay and its document model.
///
/// The text storage holds every phrase ("segment") of the session plus any text the user typed
/// outside a phrase, separated by single spaces. `runs` maps every character to what it belongs to.
/// Engine updates replace only the runs of phrases the user hasn't touched, one phrase at a time,
/// and keep the user's cursor and selection where they were. A phrase the user typed in becomes
/// user-owned: the engine's text never replaces it again, and its new text is sent to the engine.
@MainActor
final class OverlayController: NSObject, NSTextViewDelegate, NSWindowDelegate {
    // callbacks to the dictation controller
    var onSegmentEdited: ((Int, String) -> Void)?
    var onTypedEdited: ((Int, String) -> Void)?             // (after_segment, text)
    var onMerge: (([Int], String) -> Void)?
    var onReplay: ((Int, Int?) -> Void)?
    var vocabulary = ""
    var onKey: ((NSEvent) -> Bool)?
    var onInteraction: (() -> Void)?
    var onButton: ((String) -> Void)?
    var onDocumentChanged: (() -> Void)?

    var threshold = 1.0
    var maxHighlights = 3
    var canMerge = false
    var mode: OverlayMode = .hidden
    /// replaced = one phrase replaced/inserted/removed; skipped = a state that changed nothing (test stats)
    private(set) var renderStats = (replaced: 0, skipped: 0)
    private(set) var rejectedEdits = 0

    let panel: OverlayPanel
    private let textView: TranscriptView
    private let scroll = NSScrollView()
    private let placeholderLabel = NSTextField(wrappingLabelWithString: "")
    private let dot = NSView()
    private let timeLabel = NSTextField(labelWithString: "")
    private let meter = LevelMeter()
    private let statusLabel = NSTextField(labelWithString: "")
    private let hintLabel = NSTextField(labelWithString: "")
    private let buttons = NSStackView()
    private var textHeight: NSLayoutConstraint!
    private let width: CGFloat = 640
    private let font = NSFont.systemFont(ofSize: 15)

    // document model
    enum RunKind: Equatable, Hashable { case seg(Int), typed(Int), sep }
    private struct Run { var kind: RunKind; var range: NSRange }
    private var runs: [Run] = []
    private var owned = Set<Int>()
    private var mergedAway = Set<Int>()
    private var segs: [Int: Segment] = [:]
    private var applying = false
    private var sendTimers: [RunKind: Timer] = [:]
    private var restyleOnChange: Int?
    private var targets: [Int: [ReviewTarget]] = [:]

    private var lastState: SessionState?
    private var deferred = false
    var mouseTracking = false { didSet { if !mouseTracking && deferred { deferred = false; render(lastState) } } }
    private var followTail = true

    override init() {
        panel = OverlayPanel(contentRect: NSRect(x: 0, y: 0, width: 640, height: 120),
                             styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        textView = TranscriptView(usingTextLayoutManager: false)
        super.init()
        buildPanel()
    }

    // MARK: building

    private func buildPanel() {
        panel.isFloatingPanel = true
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        panel.hidesOnDeactivate = false
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.isMovableByWindowBackground = true
        panel.isReleasedWhenClosed = false
        panel.delegate = self
        panel.keyHandler = { [weak self] e in self?.handleKey(e) ?? false }

        let fx = NSVisualEffectView()
        fx.material = .popover
        fx.blendingMode = .behindWindow
        fx.state = .active
        fx.maskImage = OverlayController.roundedMask(radius: 14)
        panel.contentView = fx

        dot.wantsLayer = true
        dot.layer?.cornerRadius = 4.5
        dot.layer?.backgroundColor = NSColor.tertiaryLabelColor.cgColor
        dot.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([dot.widthAnchor.constraint(equalToConstant: 9), dot.heightAnchor.constraint(equalToConstant: 9)])

        timeLabel.font = .monospacedDigitSystemFont(ofSize: 12, weight: .medium)
        timeLabel.textColor = .secondaryLabelColor
        statusLabel.font = .systemFont(ofSize: 12)
        statusLabel.textColor = .secondaryLabelColor
        statusLabel.lineBreakMode = .byTruncatingTail
        statusLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        meter.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([meter.widthAnchor.constraint(equalToConstant: 54), meter.heightAnchor.constraint(equalToConstant: 10)])

        let spacer = NSView()
        spacer.setContentHuggingPriority(.init(1), for: .horizontal)
        let header = NSStackView(views: [dot, timeLabel, meter, spacer, statusLabel])
        header.orientation = .horizontal
        header.spacing = 8
        header.alignment = .centerY

        textView.overlay = self
        textView.delegate = self
        textView.isEditable = true
        textView.isSelectable = true
        textView.isRichText = true
        textView.allowsUndo = false        // engine updates edit the same storage; undo would corrupt it
        textView.drawsBackground = false
        textView.font = font
        textView.textContainerInset = NSSize(width: 0, height: 2)
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]
        textView.textContainer?.widthTracksTextView = true
        textView.textContainer?.lineFragmentPadding = 0
        textView.isAutomaticSpellingCorrectionEnabled = false
        textView.isAutomaticQuoteSubstitutionEnabled = false
        textView.isAutomaticDashSubstitutionEnabled = false
        textView.isAutomaticTextReplacementEnabled = false
        textView.isContinuousSpellCheckingEnabled = false
        textView.isGrammarCheckingEnabled = false
        textView.isAutomaticLinkDetectionEnabled = false
        textView.frame = NSRect(x: 0, y: 0, width: width - 36, height: 40)
        textView.minSize = NSSize(width: 0, height: 20)
        textView.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        textView.textContainer?.containerSize = NSSize(width: width - 36, height: CGFloat.greatestFiniteMagnitude)
        textView.insertionPointColor = .controlAccentColor
        textView.typingAttributes = ownedAttrs
        scroll.documentView = textView
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.borderType = .noBorder
        NotificationCenter.default.addObserver(self, selector: #selector(scrolled), name: NSView.boundsDidChangeNotification, object: scroll.contentView)
        scroll.contentView.postsBoundsChangedNotifications = true

        placeholderLabel.font = font
        placeholderLabel.textColor = .tertiaryLabelColor

        hintLabel.font = .systemFont(ofSize: 11)
        hintLabel.textColor = .tertiaryLabelColor
        hintLabel.lineBreakMode = .byTruncatingTail
        hintLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        buttons.orientation = .horizontal
        buttons.spacing = 6
        for (title, id) in [("All correct  ⌘↩", "verify"), ("Close  esc", "close")] {
            let b = NSButton(title: title, target: self, action: #selector(buttonPressed(_:)))
            b.identifier = NSUserInterfaceItemIdentifier(id)
            b.bezelStyle = .recessed
            b.controlSize = .small
            b.font = .systemFont(ofSize: 11)
            buttons.addArrangedSubview(b)
        }
        let spacer2 = NSView()
        spacer2.setContentHuggingPriority(.init(1), for: .horizontal)
        let footer = NSStackView(views: [hintLabel, spacer2, buttons])
        footer.orientation = .horizontal
        footer.alignment = .centerY

        for v in [header, scroll, placeholderLabel, footer] {
            v.translatesAutoresizingMaskIntoConstraints = false
            fx.addSubview(v)
        }
        textHeight = scroll.heightAnchor.constraint(equalToConstant: 28)
        NSLayoutConstraint.activate([
            header.topAnchor.constraint(equalTo: fx.topAnchor, constant: 12),
            header.leadingAnchor.constraint(equalTo: fx.leadingAnchor, constant: 18),
            header.trailingAnchor.constraint(equalTo: fx.trailingAnchor, constant: -18),
            header.heightAnchor.constraint(equalToConstant: 18),
            scroll.topAnchor.constraint(equalTo: header.bottomAnchor, constant: 8),
            scroll.leadingAnchor.constraint(equalTo: fx.leadingAnchor, constant: 18),
            scroll.trailingAnchor.constraint(equalTo: fx.trailingAnchor, constant: -18),
            textHeight,
            placeholderLabel.topAnchor.constraint(equalTo: scroll.topAnchor, constant: 2),
            placeholderLabel.leadingAnchor.constraint(equalTo: scroll.leadingAnchor),
            placeholderLabel.trailingAnchor.constraint(equalTo: scroll.trailingAnchor),
            footer.topAnchor.constraint(equalTo: scroll.bottomAnchor, constant: 8),
            footer.leadingAnchor.constraint(equalTo: fx.leadingAnchor, constant: 18),
            footer.trailingAnchor.constraint(equalTo: fx.trailingAnchor, constant: -14),
            footer.heightAnchor.constraint(equalToConstant: 20),
        ])
    }

    /// Grey for text that may still change (the prototype's --mute colours).
    static let liveColor = NSColor(name: "liveText") { ap in
        ap.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.56, green: 0.55, blue: 0.53, alpha: 1)
            : NSColor(srgbRed: 0.50, green: 0.49, blue: 0.46, alpha: 1)
    }

    static func roundedMask(radius r: CGFloat) -> NSImage {
        let edge = 2 * r + 1
        let img = NSImage(size: NSSize(width: edge, height: edge), flipped: false) { rect in
            NSColor.black.setFill()
            NSBezierPath(roundedRect: rect, xRadius: r, yRadius: r).fill()
            return true
        }
        img.capInsets = NSEdgeInsets(top: r, left: r, bottom: r, right: r)
        img.resizingMode = .stretch
        return img
    }

    // MARK: showing

    func show() {
        if !panel.isVisible {
            let mouse = NSEvent.mouseLocation
            let screen = NSScreen.screens.first(where: { NSMouseInRect(mouse, $0.frame, false) }) ?? NSScreen.main
            textHeight.constant = 0          // a new session may start small again
            relayout()
            if let vf = screen?.visibleFrame {
                let h = panel.frame.height
                panel.setFrame(NSRect(x: vf.midX - width / 2, y: vf.maxY - h - 10, width: width, height: h), display: false)
            }
            followTail = true
        }
        panel.orderFrontRegardless()
    }

    /// Closing the panel hands the keyboard back to the app you were in (it never stopped being active).
    func hide() {
        let wasKey = panel.isKeyWindow
        mode = .hidden
        panel.orderOut(nil)
        if wasKey, let front = NSWorkspace.shared.frontmostApplication, front != NSRunningApplication.current {
            front.activate()
        }
    }

    /// Hand the keyboard back without hiding the panel (hiding and re-showing it is what flickered):
    /// the panel is non-activating, so the app you were in is still active; it just takes the keys back.
    func giveBackFocus() {
        guard panel.isKeyWindow else { return }
        if let front = NSWorkspace.shared.frontmostApplication, front != NSRunningApplication.current { front.activate() }
    }

    var isVisible: Bool { panel.isVisible }
    var mouseInside: Bool { panel.isVisible && NSMouseInRect(NSEvent.mouseLocation, panel.frame, false) }
    var hasFocus: Bool { panel.isKeyWindow }

    func setHeader(recording: Bool, time: String, status: String, error: Bool = false) {
        timeLabel.stringValue = time
        statusLabel.stringValue = status
        statusLabel.textColor = error ? .systemRed : .secondaryLabelColor
        statusLabel.toolTip = status
        dot.layer?.backgroundColor = (recording ? NSColor.systemRed : NSColor.tertiaryLabelColor).cgColor
        if recording && dot.layer?.animation(forKey: "pulse") == nil {
            let a = CABasicAnimation(keyPath: "opacity")
            a.fromValue = 1; a.toValue = 0.3; a.duration = 0.6; a.autoreverses = true; a.repeatCount = .infinity
            dot.layer?.add(a, forKey: "pulse")
        } else if !recording {
            dot.layer?.removeAnimation(forKey: "pulse")
        }
        meter.isHidden = !recording
        if !recording { meter.level = 0 }
    }

    func setLevel(_ l: Float) { if mode == .recording { meter.level = l } }

    func setMode(_ m: OverlayMode, hotkey: String) {
        mode = m
        updateFooter(hotkey: hotkey)
    }

    var reviewShortcut = "⌃⌥R" { didSet { updateFooter() } }
    private var hotkeyDisplay = "⌥Space"
    func updateFooter(hotkey: String? = nil) {
        if let hotkey { hotkeyDisplay = hotkey }
        buttons.isHidden = mode != .finished
        switch mode {
        case .recording: hintLabel.stringValue = "\(hotkeyDisplay) stop   ·   Esc cancel   ·   click to edit   ·   ⇥ review   ·   ⌥R replay"
        case .finishing: hintLabel.stringValue = "finishing the last phrase…   ·   Esc cancel"
        case .finished: hintLabel.stringValue = "\(reviewShortcut) review   ·   ⌥R replay   ·   ⌘⌫ discard in editor"

        case .waiting: hintLabel.stringValue = "Waiting for microphone permission…"
        case .hidden, .message: hintLabel.stringValue = ""
        }
        if mode == .recording || mode == .finished {
            if panel.isKeyWindow, let item = currentTarget(), item.personal, let alt = item.replacement {
                hintLabel.stringValue = "Dictionary · ⌥↩ use “" + alt + "” · ⇥ skip"
            } else if panel.isKeyWindow, let alt = currentTarget()?.replacement {
                hintLabel.stringValue = "⌥↩ use “" + alt + "”   ·   ⇥ next   ·   ⌥R replay"
            } else if panel.isKeyWindow {
                hintLabel.stringValue = "⇧⇥ / ⇥ review   ·   ⌥R replay" + (mode == .finished ? "   ·   ⌘⌫ discard" : "")
            }
        }
        hintLabel.toolTip = hintLabel.stringValue
    }

    @objc private func buttonPressed(_ b: NSButton) {
        interaction()
        onButton?(b.identifier?.rawValue ?? "")
    }

    func interaction() { onInteraction?() }

    func setPlaceholder(_ s: String) {
        placeholderLabel.stringValue = s
        placeholderLabel.isHidden = !runs.isEmpty
    }

    // MARK: styling

    private var baseAttrs: [NSAttributedString.Key: Any] {
        let p = NSMutableParagraphStyle()
        p.lineSpacing = 3
        return [.font: font, .foregroundColor: NSColor.labelColor, .paragraphStyle: p]
    }

    /// A phrase the user has typed in: plain text with a subtle green underline.
    private var ownedAttrs: [NSAttributedString.Key: Any] {
        var a = baseAttrs
        a[.underlineStyle] = NSUnderlineStyle.single.rawValue
        a[.underlineColor] = NSColor.systemGreen.withAlphaComponent(0.6)
        a[.toolTip] = "corrected"
        return a
    }

    /// Text typed outside any phrase (no audio behind it).
    private var typedAttrs: [NSAttributedString.Key: Any] {
        var a = baseAttrs
        a[.foregroundColor] = NSColor.systemBlue
        a[.toolTip] = "typed (not dictated)"
        return a
    }

    private func renderSegment(_ s: Segment) -> NSAttributedString {
        let out = NSMutableAttributedString()
        let ws = s.words
        let unc = (s.unc?.count == ws.count) ? s.unc : nil
        var top = Set<Int>()
        if let unc {
            top = Set(unc.enumerated().filter { $0.element >= threshold }
                .sorted { $0.element > $1.element }.prefix(max(0, maxHighlights)).map(\.offset))
        }
        let disagree = (!s.edited && s.final) ? Set((s.check?.disagree ?? []).filter { $0 >= 0 && $0 < ws.count }) : []
        targets[s.id] = s.final && !s.edited
            ? ReviewTarget.targets(words: ws, highlights: top, disputed: disagree, check: s.check?.text) : []
        for (i, w) in ws.enumerated() {
            if i > 0 { out.append(NSAttributedString(string: " ", attributes: wordAttrs(s, nil, false, false, nil))) }
            out.append(NSAttributedString(string: w, attributes: wordAttrs(s, unc?[i], top.contains(i), disagree.contains(i), s.check)))
        }
        if s.final && !s.edited && !vocabulary.isEmpty {
            let matches = ReviewTarget.dictionary(vocabulary, in: out.string)
            for match in matches {
                targets[s.id]?.removeAll { NSIntersectionRange($0.range, match.range).length > 0 }
                targets[s.id]?.append(match)
                out.addAttributes(wordAttrsForReview(match), range: match.range)
            }
            targets[s.id]?.sort { $0.range.location < $1.range.location }
        }
        return out
    }

    private func wordAttrs(_ s: Segment, _ u: Double?, _ unsure: Bool, _ disagree: Bool, _ check: SecondOpinion?) -> [NSAttributedString.Key: Any] {
        var a = baseAttrs
        if !s.final { a[.foregroundColor] = OverlayController.liveColor }
        if s.edited {
            a[.underlineStyle] = NSUnderlineStyle.single.rawValue
            a[.underlineColor] = NSColor.systemGreen.withAlphaComponent(0.6)
        }
        var tips: [String] = []
        if let u { tips.append(String(format: "%.2f bits", u)) }
        if unsure, let u {
            let strength = min(1, 0.35 + u / 4)
            a[.backgroundColor] = NSColor.systemYellow.withAlphaComponent(0.12 + 0.30 * strength)
        }
        if disagree {
            a[.underlineStyle] = NSUnderlineStyle.thick.rawValue | NSUnderlineStyle.patternDot.rawValue
            a[.underlineColor] = NSColor.systemPurple
            let who = check?.model ?? "second opinion"
            if let t = check?.text { tips.append("\(who) heard: “\(t)”") } else { tips.append("\(who) disagrees") }
        }
        if !s.final { tips.append("still changing; editable once it settles") }
        if s.edited { tips.append("corrected") }
        if !tips.isEmpty { a[.toolTip] = tips.joined(separator: "\n") }
        return a
    }

    // MARK: document primitives

    private var storage: NSTextStorage { textView.textStorage! }

    /// Order by position in the audio (ids can change when the engine merges phrases).
    private func sortKey(_ k: RunKind) -> (Double, Int, Int) {
        func start(_ id: Int) -> Double { id < 0 ? -.infinity : (segs[id]?.start ?? Double(id) * 1e6) }
        switch k {
        case .seg(let id): return (start(id), 0, id)
        case .typed(let after): return (start(after), 1, after)   // typed text sits after its phrase, before the next
        case .sep: return (-.infinity, 0, 0)
        }
    }
    private func less(_ a: RunKind, _ b: RunKind) -> Bool {
        let x = sortKey(a), y = sortKey(b)
        return x.0 < y.0 || (x.0 == y.0 && (x.1 < y.1 || (x.1 == y.1 && x.2 < y.2)))
    }

    private func shiftRuns(after i: Int, by d: Int) {
        guard d != 0 else { return }
        for j in max(0, i + 1)..<runs.count { runs[j].range.location += d }
    }

    private func nextItem(from i: Int) -> Int? {
        var j = max(0, i)
        while j < runs.count { if runs[j].kind != .sep { return j }; j += 1 }
        return nil
    }

    /// Replace characters programmatically, keeping the user's selection where it logically was.
    /// `caretStays`: a caret exactly at an insertion point stays before the inserted text.
    private func storageReplace(_ range: NSRange, with attr: NSAttributedString, caretStays: Bool = true) {
        let sels = textView.selectedRanges.map { $0.rangeValue }
        applying = true
        storage.beginEditing()
        storage.replaceCharacters(in: range, with: attr)
        storage.endEditing()
        applying = false
        let newLen = attr.length, delta = newLen - range.length
        func pos(_ p: Int) -> Int {
            if range.length == 0 && p == range.location { return caretStays ? p : p + newLen }
            if p >= NSMaxRange(range) { return p + delta }
            if p > range.location { return range.location + min(p - range.location, newLen) }
            return p
        }
        let adjusted = sels.map { s -> NSValue in
            let a = pos(s.location), b = pos(NSMaxRange(s))
            return NSValue(range: NSRange(location: min(a, storage.length), length: max(0, min(b, storage.length) - min(a, storage.length))))
        }
        textView.selectedRanges = adjusted
        renderStats.replaced += 1
    }

    private func sepString() -> NSAttributedString { NSAttributedString(string: " ", attributes: baseAttrs) }

    /// Inserts an item before the item at run index `before` (nil = at the end). Returns its run index.
    @discardableResult
    private func insertItem(_ kind: RunKind, _ attr: NSAttributedString, before: Int?) -> Int {
        if runs.isEmpty {
            storageReplace(NSRange(location: 0, length: storage.length), with: attr)
            runs = [Run(kind: kind, range: NSRange(location: 0, length: attr.length))]
            return 0
        }
        if let i = before, i == 0 {
            let a = NSMutableAttributedString(attributedString: attr); a.append(sepString())
            storageReplace(NSRange(location: 0, length: 0), with: a, caretStays: false)
            runs.insert(Run(kind: .sep, range: NSRange(location: attr.length, length: 1)), at: 0)
            runs.insert(Run(kind: kind, range: NSRange(location: 0, length: attr.length)), at: 0)
            shiftRuns(after: 1, by: a.length)
            return 0
        }
        // after the previous item: [prev][ new sep][new item][old sep][next]
        let at = before ?? runs.count
        let loc = at < runs.count ? runs[at - 1].range.location : storage.length
        let a = NSMutableAttributedString(attributedString: sepString()); a.append(attr)
        storageReplace(NSRange(location: loc, length: 0), with: a)
        let insertAt = at < runs.count ? at - 1 : runs.count
        runs.insert(Run(kind: .sep, range: NSRange(location: loc, length: 1)), at: insertAt)
        runs.insert(Run(kind: kind, range: NSRange(location: loc + 1, length: attr.length)), at: insertAt + 1)
        shiftRuns(after: insertAt + 1, by: a.length)
        return insertAt + 1
    }

    private func deleteItem(at i: Int) {
        var lo = i, hi = i
        if i > 0 && runs[i - 1].kind == .sep { lo = i - 1 } else if i + 1 < runs.count && runs[i + 1].kind == .sep { hi = i + 1 }
        let range = NSUnionRange(runs[lo].range, runs[hi].range)
        storageReplace(range, with: NSAttributedString())
        runs.removeSubrange(lo...hi)
        shiftRuns(after: lo - 1, by: -range.length)
    }

    private func clearDocument() {
        past.removeAll()
        future.removeAll()
        sendTimers.values.forEach { $0.invalidate() }
        sendTimers.removeAll()
        applying = true
        storage.setAttributedString(NSAttributedString())
        applying = false
        targets.removeAll(); runs = []; owned = []; mergedAway = []; segs = [:]
        textView.typingAttributes = ownedAttrs
    }

    // MARK: engine updates

    /// Apply a new engine state with the smallest possible changes.
    func render(_ state: SessionState?) {
        lastState = state
        guard let state else { clearDocument(); placeholderLabel.isHidden = false; relayout(); return }
        if mouseTracking || textView.hasMarkedText() { deferred = true; return }
        for s in state.segments { segs[s.id] = s }
        let shown = state.segments.filter {
            !mergedAway.contains($0.id) && (owned.contains($0.id) || !$0.text.trimmingCharacters(in: .whitespaces).isEmpty)
        }
        var desired: [RunKind] = shown.map { .seg($0.id) }
        for r in runs { if case .typed = r.kind { desired.append(r.kind) } }
        desired.sort(by: less)

        let before = renderStats.replaced
        let wanted = Set(desired)
        var present = Set(runs.map(\.kind))
        var matched = Set<RunKind>()
        var d = 0
        var ci = nextItem(from: 0)
        while d < desired.count || ci != nil {
            if d < desired.count && matched.contains(desired[d]) { d += 1; continue }
            if let i = ci, d < desired.count, runs[i].kind == desired[d] {
                if case .seg(let id) = desired[d], !owned.contains(id), let s = segs[id] {
                    let attr = renderSegment(s)
                    if !storage.attributedSubstring(from: runs[i].range).isEqual(to: attr) {
                        let old = runs[i].range
                        storageReplace(old, with: attr)
                        runs[i].range.length = attr.length
                        shiftRuns(after: i, by: attr.length - old.length)
                    }
                }
                matched.insert(desired[d])
                d += 1
                ci = nextItem(from: i + 1)
            } else if let i = ci, !wanted.contains(runs[i].kind), case .seg(let id) = runs[i].kind, !owned.contains(id) {
                present.remove(runs[i].kind)
                deleteItem(at: i)                       // e.g. the engine dropped an empty live phrase
                ci = nextItem(from: i - 1)
            } else if d < desired.count, !present.contains(desired[d]) {
                guard case .seg(let id) = desired[d], let s = segs[id] else { d += 1; continue }
                let at = insertItem(.seg(id), renderSegment(s), before: ci)
                present.insert(desired[d]); matched.insert(desired[d])
                ci = nextItem(from: at + 1)
                d += 1
            } else if let i = ci {
                ci = nextItem(from: i + 1)              // out of order or user-owned: never drop the user's text
            } else {
                d += 1
            }
        }
        if renderStats.replaced == before { renderStats.skipped += 1 } else { relayout() }
        placeholderLabel.isHidden = !runs.isEmpty
        updateFooter()
    }

    /// The engine answered a merge with a combined phrase. If it got a new id, re-key our run.
    func mergeResolved(first: Int, state: SessionState) {
        guard !state.segments.contains(where: { $0.id == first }),
              let start = segs[first]?.start,
              let combined = state.segments.first(where: { seg in seg.start == start && !runs.contains(where: { $0.kind == .seg(seg.id) }) }),
              let i = runs.firstIndex(where: { $0.kind == .seg(first) }) else { return }
        runs[i].kind = .seg(combined.id)
        owned.insert(combined.id)
        mergedAway.insert(first)
        render(state)
    }

    // MARK: the user's edits

    private func itemIndex(containing r: NSRange) -> Int? {
        runs.indices.first { i in
            runs[i].kind != .sep && runs[i].range.location <= r.location && NSMaxRange(r) <= NSMaxRange(runs[i].range)
        }
    }

    private func isSettled(_ id: Int) -> Bool { owned.contains(id) || segs[id]?.final == true }

    func textView(_ tv: NSTextView, shouldChangeTextIn r: NSRange, replacementString repl: String?) -> Bool {
        if applying { return true }
        guard let repl else { return true }                     // attribute-only change
        interaction()
        if repl.contains(where: \.isNewline) { return false }   // Enter does nothing: there is nothing to confirm
        let delta = (repl as NSString).length - r.length
        let atEnd = r.length == 0 && r.location == storage.length

        if runs.isEmpty { return startTyped(after: lastState?.segments.last?.id ?? -1, text: repl) }

        if let i = itemIndex(containing: r) {
            let isLast = nextItem(from: i + 1) == nil
            switch runs[i].kind {
            case .seg(let id):
                if !isSettled(id) {
                    // grey text is read-only until it settles (well under a second after a pause);
                    // typing after it at the very end becomes typed text
                    if atEnd && isLast { return startTyped(after: id, text: repl.hasPrefix(" ") ? String(repl.dropFirst()) : repl) }
                    reject(); return false
                }
                if atEnd && isLast && repl.hasPrefix(" ") {
                    // a space at the very end starts new typed text instead of growing the last phrase
                    return startTyped(after: id, text: String(repl.dropFirst()))
                }
                remember(.seg(id))
                runs[i].range.length += delta
                shiftRuns(after: i, by: delta)
                let local = NSRange(location: r.location - runs[i].range.location, length: r.length)
                targets[id] = targets[id]?.compactMap { $0.afterEdit(local, delta: delta) }
                owned.insert(id)
                restyleOnChange = id
                scheduleSend(.seg(id))
                return true
            case .typed:
                remember(runs[i].kind)
                runs[i].range.length += delta
                shiftRuns(after: i, by: delta)
                scheduleSend(runs[i].kind)
                return true
            case .sep:
                break
            }
        }
        // deleting the space before empty typed text at the end removes both
        if repl.isEmpty, let last = runs.last, case .typed = last.kind, last.range.length == 0,
           runs.count >= 2, runs[runs.count - 2].kind == .sep, r == runs[runs.count - 2].range {
            remember(last.kind)
            send(last.kind)
            storageReplace(r, with: NSAttributedString())
            runs.removeLast(2)
            return false
        }
        // across phrase boundaries
        if canMerge, let (lo, hi) = mergeSpan(r) {
            performMerge(lo: lo, hi: hi, range: r, replacement: repl)
            return false
        }
        reject()
        return false
    }

    // Keep edits relative to one stable run. Live insertions can move its absolute range.
    private struct Snapshot {
        let kind: RunKind
        let text: String?
        var items: [ReviewTarget] = []
    }
    private var past = [Snapshot]()
    private var future = [Snapshot]()

    private func snapshot(_ kind: RunKind) -> Snapshot {
        let text = runs.first { $0.kind == kind }.map { storage.attributedSubstring(from: $0.range).string }
        var state = Snapshot(kind: kind, text: text)
        if case .seg(let id) = kind { state.items = targets[id] ?? [] }
        return state
    }

    private func remember(_ kind: RunKind) {
        future.removeAll()
        past.append(snapshot(kind))
        if past.count > 300 { past.removeFirst() }
    }

    func restore(redo: Bool) {
        guard let change = redo ? future.popLast() : past.popLast() else { NSSound.beep(); return }
        let kind = change.kind
        let inverse = snapshot(kind)
        if redo { past.append(inverse) } else { future.append(inverse) }
        let index = runs.firstIndex { $0.kind == kind }
        if let text = change.text {
            let attr: NSMutableAttributedString
            if case .seg(let id) = kind {
                owned.insert(id)
                targets[id] = change.items
                attr = NSMutableAttributedString(string: text, attributes: ownedAttrs)
                for target in change.items { attr.addAttributes(wordAttrsForReview(target), range: target.range) }
            } else { attr = NSMutableAttributedString(string: text, attributes: typedAttrs) }
            let i: Int
            if let index {
                i = index
                let range = runs[i].range
                storageReplace(range, with: attr)
                runs[i].range.length = attr.length
                shiftRuns(after: i, by: attr.length - range.length)
            } else {
                i = insertItem(kind, attr, before: runs.firstIndex { $0.kind != .sep && less(kind, $0.kind) })
            }
            textView.setSelectedRange(NSRange(location: NSMaxRange(runs[i].range), length: 0))
            scheduleSend(kind)
        } else if let index, case .typed(let after) = kind {
            sendTimers.removeValue(forKey: kind)?.invalidate()
            deleteItem(at: index)
            onTypedEdited?(after, "")
        }
        placeholderLabel.isHidden = !runs.isEmpty
        updateFooter()
        relayout()
        onDocumentChanged?()
    }

    func replayWord(at offset: Int) {
        guard let run = runs.first(where: { NSLocationInRange(offset, $0.range) }),
              case .seg(let id) = run.kind, isSettled(id) else { return }
        let text = storage.attributedSubstring(from: run.range).string
        let local = offset - run.range.location
        let words = text.split(whereSeparator: \.isWhitespace)
        if let index = words.firstIndex(where: { NSLocationInRange(local, NSRange($0.startIndex..<$0.endIndex, in: text)) }) {
            onReplay?(id, index)
        }
    }

    private func reject() {
        rejectedEdits += 1
        NSSound.beep()
    }

    /// New typed text at the very end, after `after` (a phrase id, -1 = before everything).
    private func startTyped(after: Int, text: String) -> Bool {
        let kind = RunKind.typed(after)
        if runs.contains(where: { $0.kind == kind }) { reject(); return false }
        remember(kind)
        let attr = NSAttributedString(string: text, attributes: typedAttrs)
        let i = insertItem(kind, attr, before: nil)
        textView.setSelectedRange(NSRange(location: NSMaxRange(runs[i].range), length: 0))
        textView.typingAttributes = typedAttrs
        if !text.isEmpty { scheduleSend(kind) }
        placeholderLabel.isHidden = true
        relayout()
        onDocumentChanged?()
        return false
    }

    /// Run indices (first item, last item) of a contiguous span of settled phrases touched by `r`.
    private func mergeSpan(_ r: NSRange) -> (Int, Int)? {
        var lo: Int?, hi: Int?
        for (i, run) in runs.enumerated() {
            let touches = NSIntersectionRange(run.range, r).length > 0
                || (r.length == 0 && NSLocationInRange(r.location, run.range))
                || (run.kind == .sep && NSEqualRanges(run.range, r))
            if touches { lo = lo ?? i; hi = i }
        }
        guard var a = lo, var b = hi else { return nil }
        if runs[a].kind == .sep { a -= 1 }
        if runs[b].kind == .sep { b += 1 }
        guard a >= 0, b < runs.count, a < b else { return nil }
        for i in a...b where runs[i].kind != .sep {
            guard case .seg(let id) = runs[i].kind, isSettled(id) else { return nil }
        }
        return (a, b)
    }

    private func performMerge(lo: Int, hi: Int, range r: NSRange, replacement: String) {
        let span = NSUnionRange(runs[lo].range, runs[hi].range)
        let old = storage.attributedSubstring(from: span).string as NSString
        let local = NSRange(location: r.location - span.location, length: r.length)
        let text = old.replacingCharacters(in: local, with: replacement)
        let ids = runs[lo...hi].compactMap { run -> Int? in if case .seg(let id) = run.kind { return id }; return nil }
        guard let first = ids.first else { return }
        // The server permanently combines audio spans. Undo restores their wording together.
        past.removeAll { change in
            if case .seg(let id) = change.kind { return ids.contains(id) }
            return false
        }
        future.removeAll()
        past.append(Snapshot(kind: .seg(first), text: old as String))
        let attr = NSAttributedString(string: text, attributes: ownedAttrs)
        storageReplace(span, with: attr)
        runs.replaceSubrange(lo...hi, with: [Run(kind: .seg(first), range: NSRange(location: span.location, length: attr.length))])
        shiftRuns(after: lo, by: attr.length - span.length)
        textView.setSelectedRange(NSRange(location: r.location + (replacement as NSString).length, length: 0))
        targets[first] = []
        owned.insert(first)
        for id in ids.dropFirst() { mergedAway.insert(id); sendTimers.removeValue(forKey: .seg(id))?.invalidate() }
        sendTimers.removeValue(forKey: .seg(first))?.invalidate()
        relayout()
        onMerge?(ids, normalized(text))
        onDocumentChanged?()
    }

    func textDidChange(_ notification: Notification) {
        if let id = restyleOnChange, let i = runs.firstIndex(where: { $0.kind == .seg(id) }) {
            // Keep untouched review spans discoverable even after the first correction.
            applying = true
            storage.setAttributes(ownedAttrs, range: runs[i].range)
            for target in targets[id] ?? [] {
                var range = target.range
                range.location += runs[i].range.location
                storage.addAttributes(wordAttrsForReview(target), range: range)
            }
            applying = false
        }
        restyleOnChange = nil
        updateFooter()
        relayout()
        onDocumentChanged?()
    }

    func textViewDidChangeSelection(_ notification: Notification) {
        if !applying { updateFooter() }
        let p = textView.selectedRange().location
        if let i = itemIndex(containing: NSRange(location: p, length: 0)), case .typed = runs[i].kind {
            textView.typingAttributes = typedAttrs
        } else {
            textView.typingAttributes = ownedAttrs
        }
    }

    func textView(_ textView: NSTextView, doCommandBy sel: Selector) -> Bool {
        switch sel {
        case #selector(NSResponder.insertNewline(_:)), #selector(NSResponder.insertLineBreak(_:)),
             #selector(NSResponder.insertNewlineIgnoringFieldEditor(_:)),
             #selector(NSResponder.insertTab(_:)), #selector(NSResponder.insertBacktab(_:)):
            return true
        case #selector(NSResponder.cancelOperation(_:)):
            return true          // Esc is handled by the panel / the finish keys
        default:
            return false
        }
    }

    // MARK: sending edits (debounced)

    private func scheduleSend(_ kind: RunKind) {
        sendTimers[kind]?.invalidate()
        sendTimers[kind] = Timer.scheduledTimer(withTimeInterval: 0.8, repeats: false) { [weak self] _ in
            Task { @MainActor in self?.send(kind) }
        }
    }

    private func send(_ kind: RunKind) {
        sendTimers.removeValue(forKey: kind)?.invalidate()
        guard let run = runs.first(where: { $0.kind == kind }) else { return }
        let text = normalized(storage.attributedSubstring(from: run.range).string)
        switch kind {
        case .seg(let id): onSegmentEdited?(id, text)
        case .typed(let after): onTypedEdited?(after, text)
        case .sep: break
        }
    }

    func sendInitialNote() {
        if runs.contains(where: { $0.kind == .typed(-1) }) { send(.typed(-1)) }
    }

    func phraseTexts() -> [String] {
        runs.compactMap { run in
            guard case .seg = run.kind else { return nil }
            let text = normalized(storage.attributedSubstring(from: run.range).string)
            return text.isEmpty ? nil : text
        }
    }

    /// Send every pending edit now (on finish).
    func flushPendingEdits() {
        for kind in Array(sendTimers.keys) { send(kind) }
    }

    private func normalized(_ s: String) -> String { s.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ") }

    func clipboardTranscript() -> ClipboardTranscript {
        ClipboardTranscript(parts: runs.compactMap { run in
            guard run.kind != .sep else { return nil }
            let text = normalized(storage.attributedSubstring(from: run.range).string)
            guard !text.isEmpty else { return nil }
            if case .seg = run.kind { return (text, true) }
            return (text, false)
        })
    }

    /// The phrase under the caret (or the one before it), for ⌥R.
    func segmentAtCaret() -> Int? {
        let p = textView.selectedRange().location
        for run in runs.reversed() {
            if case .seg(let id) = run.kind, run.range.location <= p { return id }
        }
        return nil
    }

    // MARK: layout

    private func relayout() {
        guard let lm = textView.layoutManager, let tc = textView.textContainer else { return }
        lm.ensureLayout(for: tc)
        let used = lm.usedRect(for: tc).height + textView.textContainerInset.height * 2
        let h = max(textHeight.constant, max(24, min(300, ceil(used))))    // grows only, never jitters
        let total = h + 76                                                   // header, spacing and footer
        if abs(textHeight.constant - h) > 0.5 || abs(panel.frame.height - total) > 0.5 {
            textHeight.constant = h
            var f = panel.frame
            f.origin.y += f.height - total
            f.size.height = total
            panel.setFrame(f, display: true, animate: false)
        }
        if followTail && !panel.isKeyWindow && (mode == .recording || mode == .finishing) {
            textView.scrollToEndOfDocument(nil)
        }
    }

    @objc private func scrolled() {
        guard let doc = scroll.documentView else { return }
        followTail = scroll.contentView.bounds.maxY >= doc.frame.height - 4
    }

    // MARK: review

    private func wordAttrsForReview(_ target: ReviewTarget) -> [NSAttributedString.Key: Any] {
        if target.personal, let alt = target.replacement {
            return [.underlineStyle: NSUnderlineStyle.single.rawValue, .underlineColor: NSColor.systemTeal,
                    .toolTip: "Your dictionary suggests “" + alt + "” · ⌥↩ to accept"]
        }
        if let alt = target.replacement {
            return [.underlineStyle: NSUnderlineStyle.thick.rawValue | NSUnderlineStyle.patternDot.rawValue,
                    .underlineColor: NSColor.systemPurple, .toolTip: "⌥↩ use “" + alt + "”"]
        }
        return [.backgroundColor: NSColor.systemYellow.withAlphaComponent(0.25)]
    }

    private var reviewItems: [ReviewTarget] {
        runs.flatMap { run -> [ReviewTarget] in
            guard case .seg(let id) = run.kind else { return [] }
            return (targets[id] ?? []).map { item in
                var target = item
                target.range.location += run.range.location
                return target
            }
        }
    }

    private func currentTarget() -> ReviewTarget? {
        let selection = textView.selectedRange()
        return reviewItems.first { selection == $0.range ||
            (selection.length == 0 && NSLocationInRange(selection.location, $0.range)) }
    }

    func review(backward: Bool = false) {
        guard !textView.hasMarkedText() else { return }
        interaction()
        panel.makeKey()
        panel.makeFirstResponder(textView)
        let selection = textView.selectedRange()
        let items = reviewItems
        let item = backward
            ? items.last(where: { $0.range.location < selection.location }) ?? items.last
            : items.first(where: { $0.range.location >= NSMaxRange(selection) }) ?? items.first
        if let item {
            textView.setSelectedRange(item.range)
            textView.scrollRangeToVisible(item.range)
        }
        updateFooter()
    }

    @discardableResult
    private func acceptAlternative() -> Bool {
        guard let item = currentTarget(), let alt = item.replacement else { return false }
        textView.insertText(alt, replacementRange: item.range)
        return true
    }

    func windowDidBecomeKey(_ notification: Notification) { updateFooter() }
    func windowDidResignKey(_ notification: Notification) { updateFooter() }

    // MARK: keys

    private func handleKey(_ e: NSEvent) -> Bool {
        interaction()
        guard !textView.hasMarkedText() else { return false }
        let mods = e.modifierFlags.intersection([.command, .option, .control, .shift])
        if e.keyCode == 6 && (mods == .command || mods == [.command, .shift]) {
            restore(redo: mods.contains(.shift))
            return true
        }
        if e.keyCode == 48 && (mods.isEmpty || mods == .shift) {
            review(backward: mods == .shift)
            return true
        }
        if mods == .option && e.keyCode == 36 {
            if !acceptAlternative() { NSSound.beep() }
            return true
        }
        if mods == .option && e.keyCode == 15 {      // ⌥R
            if let s = segmentAtCaret() { onReplay?(s, nil) }
            return true
        }
        return onKey?(e) ?? false
    }

    // MARK: test hooks

    /// Select `find` (or put the caret at the end for "$END") and type `text` as if from the keyboard.
    @discardableResult
    func typeForTest(find: String, text: String) -> Bool {
        if find == "$ALT" {
            guard let item = reviewItems.first(where: { $0.replacement != nil }) else { return false }
            panel.makeKey()
            panel.makeFirstResponder(textView)
            textView.setSelectedRange(item.range)
            updateFooter()
            return true
        }
        if find == "$NEXT" || find == "$PREV" { review(backward: find == "$PREV"); return currentTarget() != nil }
        if find == "$ACCEPT" { return acceptAlternative() }
        if find == "$END" {
            textView.setSelectedRange(NSRange(location: storage.length, length: 0))
        } else if find == "$BOUNDARY" {
            // from the last character of the first phrase across the space into the second phrase
            guard let sep = runs.first(where: { $0.kind == .sep }) else { return false }
            textView.setSelectedRange(NSRange(location: sep.range.location - 1, length: 3))
        } else {
            let r = (storage.string as NSString).range(of: find)
            guard r.location != NSNotFound else { return false }
            textView.setSelectedRange(r)
        }
        let before = rejectedEdits
        textView.insertText(text, replacementRange: textView.selectedRange())
        return rejectedEdits == before
    }

    func snapshot(to url: URL) {
        guard let v = panel.contentView else { return }
        let bounds = v.bounds
        guard let rep = v.bitmapImageRepForCachingDisplay(in: bounds) else { return }
        v.cacheDisplay(in: bounds, to: rep)
        let img = NSImage(size: bounds.size)
        img.lockFocus()
        NSColor.windowBackgroundColor.setFill()
        NSBezierPath(roundedRect: bounds, xRadius: 14, yRadius: 14).fill()
        rep.draw(in: bounds)
        img.unlockFocus()
        if let tiff = img.tiffRepresentation, let r = NSBitmapImageRep(data: tiff),
           let png = r.representation(using: .png, properties: [:]) {
            try? png.write(to: url)
        }
    }
}
