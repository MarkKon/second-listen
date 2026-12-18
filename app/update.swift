// Run through make update. Stage on the destination volume for an atomic swap.
import AppKit

let files = FileManager.default
let identifier = "dev.kmark.secondlisten"
let installed = URL(fileURLWithPath: "/Applications/Second Listen.app")
let source = URL(fileURLWithPath: CommandLine.arguments[1])

struct UpdateError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

func launch() throws {
    let configuration = NSWorkspace.OpenConfiguration()
    configuration.activates = false
    configuration.arguments = ["--background"]
    var result: Result<Void, Error>?
    NSWorkspace.shared.openApplication(at: installed, configuration: configuration) { app, error in
        if let error { result = .failure(error) }
        else if app?.bundleURL?.standardizedFileURL.path != installed.standardizedFileURL.path {
            result = .failure(UpdateError("Launch Services opened a different copy."))
        } else { result = .success(()) }
    }
    while result == nil { RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.1)) }
    try result?.get()
}

func swap(_ staged: URL) throws {
    if renameatx_np(AT_FDCWD, staged.path, AT_FDCWD, installed.path, UInt32(RENAME_SWAP)) != 0 {
        throw UpdateError("Could not exchange app bundles: " + String(cString: strerror(errno)))
    }
}

func update() throws {
    let replacing = files.fileExists(atPath: installed.path)
    if replacing && (Bundle(url: installed)?.bundleIdentifier != identifier ||
                      (try? installed.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) != false) {
        throw UpdateError("Refusing to replace an unexpected app or symbolic link at \(installed.path).")
    }
    let stage = installed.deletingLastPathComponent().appendingPathComponent(".second-listen-\(UUID())")
    try files.createDirectory(at: stage, withIntermediateDirectories: false)
    var keepBackup = false
    defer { if !keepBackup { try? files.removeItem(at: stage) } }
    let staged = stage.appendingPathComponent(installed.lastPathComponent)
    try files.copyItem(at: source, to: staged)
    let verify = Process()
    verify.executableURL = URL(fileURLWithPath: "/usr/bin/codesign")
    verify.arguments = ["--verify", "--strict", staged.path]
    try verify.run()
    verify.waitUntilExit()
    guard verify.terminationStatus == 0, Bundle(url: staged)?.bundleIdentifier == identifier else {
        throw UpdateError("Staged app failed verification. The running app was left alone.")
    }

    let running = NSRunningApplication.runningApplications(withBundleIdentifier: identifier)
    for app in running { app.terminate() }
    let deadline = Date(timeIntervalSinceNow: 30)
    while running.contains(where: { !$0.isTerminated }) {
        guard Date() < deadline else { throw UpdateError("Quit Second Listen manually and retry. No files replaced.") }
        RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.1))
    }

    if replacing { try swap(staged) }
    else { try files.moveItem(at: staged, to: installed) }
    do { try launch() }
    catch {
        if replacing {
            keepBackup = true
            do { try swap(staged) }
            catch { throw UpdateError("Rollback failed. Previous app preserved at \(staged.path).") }
            keepBackup = false
            if !running.isEmpty { try? launch() }
        }
        throw error
    }
    print("Updated and launched \(installed.path)")
}

do { try update() }
catch {
    fputs("Update failed: \(error.localizedDescription)\n", stderr)
    exit(1)
}
