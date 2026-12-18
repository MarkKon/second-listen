import AVFoundation

/// Captures audio for one take at a time and converts it to 16 kHz mono little-endian int16.
///
/// The audio graph (engine + input tap) is built ONCE and reused for every take: the tap stays
/// installed and only the `capturing` flag and the per-take buffer change. Each tap buffer is converted
/// exactly once and appended to `pending`; `drain()` hands out each sample exactly once.
/// A test source (`.file`) feeds a wav file through the very same `ingest` path in real time.
final class AudioCapture {
    enum Source { case mic, file(URL) }

    let source: Source
    var microphone = ""
    private var selected = ""
    var onLevel: ((Float) -> Void)?          // RMS 0…1, on main
    var onSourceEnded: (() -> Void)?         // test file finished, on main

    private let engine = AVAudioEngine()
    private var tapInstalled = false
    private let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    private let lock = NSLock()
    private var converter: AVAudioConverter?
    private var pending = Data()
    private var capturing = false
    private var takeID = 0
    private(set) var takeSamples = 0

    init(source: Source) {
        self.source = source
        if case .mic = source {
            NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main) { [weak self] _ in
                self?.configurationChanged()
            }
        }
    }

    var isTest: Bool { if case .file = source { return true } else { return false } }

    // MARK: take lifecycle (main thread)

    func beginTake() throws {
        lock.lock()
        pending.removeAll()
        takeSamples = 0
        converter = nil          // fresh resampler state for each take
        capturing = true
        takeID += 1
        let id = takeID
        lock.unlock()
        switch source {
        case .mic:
            do {
                if selected != microphone || !microphone.isEmpty {
                    if tapInstalled { engine.inputNode.removeTap(onBus: 0); tapInstalled = false }
                    try Inputs.select(microphone, on: engine)
                    selected = microphone
                }
                try installTapIfNeeded()
                if !engine.isRunning {
                    engine.prepare()
                    try engine.start()
                }
            } catch {
                lock.lock(); capturing = false; lock.unlock()
                throw error
            }
        case .file(let url):
            startFile(url, take: id)
        }
    }

    /// Stops capturing; afterwards `drain()` returns the rest of the take (including the resampler tail).
    func endTake() {
        if case .mic = source { engine.stop() }   // mic off between takes (tap stays installed)
        lock.lock()
        if capturing {
            capturing = false
            if converter != nil { convertLocked(nil, endOfStream: true) }
        }
        lock.unlock()
    }

    func drain() -> Data {
        lock.lock(); defer { lock.unlock() }
        let d = pending
        pending = Data()
        return d
    }

    // MARK: mic graph

    private func installTapIfNeeded() throws {
        guard !tapInstalled else { return }
        let input = engine.inputNode
        let fmt = input.outputFormat(forBus: 0)
        guard fmt.sampleRate > 0, fmt.channelCount > 0 else {
            throw NSError(domain: "SecondListen", code: 1, userInfo: [NSLocalizedDescriptionKey: "No microphone input available"])
        }
        input.installTap(onBus: 0, bufferSize: 2048, format: fmt) { [weak self] buf, _ in
            self?.ingest(buf)
        }
        tapInstalled = true
    }

    /// The input device changed (e.g. headphones). The engine stops itself; rebuild the tap for the new format.
    private func configurationChanged() {
        lock.lock()
        let wasCapturing = capturing
        if wasCapturing, converter != nil { convertLocked(nil, endOfStream: true) }
        converter = nil
        lock.unlock()
        if tapInstalled {
            engine.inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }
        if wasCapturing {
            do {
                try installTapIfNeeded()
                engine.prepare()
                try engine.start()
            } catch {
                appLog("Second Listen: could not restart audio after device change: \(error)")
            }
        }
    }

    // MARK: test source

    private func startFile(_ url: URL, take: Int) {
        let t = Thread { [weak self] in
            guard let self else { return }
            do {
                let f = try AVAudioFile(forReading: url)
                let fmt = f.processingFormat
                let chunk: AVAudioFrameCount = 1600   // 100 ms at 16 kHz, like a tap buffer
                let t0 = Date()
                var sent: AVAudioFramePosition = 0
                while self.isCurrent(take) && f.framePosition < f.length {
                    guard let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: chunk) else { break }
                    try f.read(into: buf, frameCount: min(chunk, AVAudioFrameCount(f.length - f.framePosition)))
                    if buf.frameLength == 0 { break }
                    sent += AVAudioFramePosition(buf.frameLength)
                    // real time: deliver a buffer when its last sample would have been recorded
                    let due = t0.addingTimeInterval(Double(sent) / fmt.sampleRate)
                    let wait = due.timeIntervalSinceNow
                    if wait > 0 { Thread.sleep(forTimeInterval: wait) }
                    self.ingest(buf)
                }
            } catch {
                appLog("Second Listen: test audio failed: \(error)")
            }
            appLog("Second Listen TEST: test audio source done (take \(take), current \(self.isCurrent(take)))")
            if self.isCurrent(take) { DispatchQueue.main.async { self.onSourceEnded?() } }
        }
        t.name = "SecondListen.testAudio"
        t.start()
    }

    private func isCurrent(_ take: Int) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return capturing && takeID == take
    }

    // MARK: conversion (audio thread)

    func ingest(_ buf: AVAudioPCMBuffer) {
        if let ch = buf.floatChannelData, buf.frameLength > 0 {
            let n = Int(buf.frameLength), p = ch[0]
            var sum: Float = 0
            for i in 0..<n { sum += p[i] * p[i] }
            let rms = (sum / Float(n)).squareRoot()
            DispatchQueue.main.async { [weak self] in self?.onLevel?(rms) }
        }
        lock.lock(); defer { lock.unlock() }
        guard capturing else { return }
        if converter == nil || converter!.inputFormat != buf.format {
            if converter != nil { convertLocked(nil, endOfStream: true) }
            converter = AVAudioConverter(from: buf.format, to: target)
            converter?.downmix = true
        }
        convertLocked(buf, endOfStream: false)
    }

    private func convertLocked(_ input: AVAudioPCMBuffer?, endOfStream: Bool) {
        guard let conv = converter else { return }
        let ratio = target.sampleRate / conv.inputFormat.sampleRate
        let cap = AVAudioFrameCount(Double(input?.frameLength ?? 0) * ratio) + 4096
        var given = false
        while true {
            guard let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: cap) else { return }
            var err: NSError?
            let status = conv.convert(to: out, error: &err) { _, st in
                if let input, !given {
                    given = true
                    st.pointee = .haveData
                    return input
                }
                st.pointee = endOfStream ? .endOfStream : .noDataNow
                return nil
            }
            appendLocked(out)
            if status != .haveData { break }
        }
    }

    private func appendLocked(_ out: AVAudioPCMBuffer) {
        let n = Int(out.frameLength)
        guard n > 0, let p = out.floatChannelData?[0] else { return }
        var s = [Int16](repeating: 0, count: n)
        for i in 0..<n {
            let v = max(-32768, min(32767, (p[i] * 32768).rounded()))   // int16 ↔ float is exact at this scale
            s[i] = Int16(v).littleEndian
        }
        s.withUnsafeBytes { pending.append(contentsOf: $0) }
        takeSamples += n
    }
}
