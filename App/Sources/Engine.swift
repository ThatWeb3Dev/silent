import Foundation

enum Paths {
    static let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("SILENT", isDirectory: true)
    static let models = support.appendingPathComponent("models", isDirectory: true)
    static let data = support.appendingPathComponent("personal", isDirectory: true)
    static let python = support.appendingPathComponent("venv/bin/python3")
    static let database = support.appendingPathComponent("history.sqlite")
    static let log = support.appendingPathComponent("engine.log")
    /// The engine source ships inside the app bundle.
    static var engine: URL {
        let base = Bundle.main.resourceURL ?? Bundle.main.bundleURL
        return base.appendingPathComponent("engine/server.py")
    }
}

/// Runs the Python engine as a child process and moves messages through its pipes.
/// The engine quits by itself when this app does, because its input pipe closes.
final class Engine {
    /// Called on the main queue.
    var onEvent: ((EngineEvent) -> Void)?

    private var process: Process?
    private var input: FileHandle?
    private let writer = DispatchQueue(label: "silent.engine.write", qos: .userInteractive)

    static var missingPiece: String? {
        let fm = FileManager.default
        if !fm.fileExists(atPath: Paths.python.path) { return "The recognition engine is not installed yet." }
        if !fm.fileExists(atPath: Paths.models.appendingPathComponent("vsr/model.pth").path) {
            return "The lip-reading model has not been downloaded yet."
        }
        if !fm.fileExists(atPath: Paths.engine.path) { return "The engine files are missing from the app." }
        return nil
    }

    func start() throws {
        signal(SIGPIPE, SIG_IGN)
        try FileManager.default.createDirectory(at: Paths.data, withIntermediateDirectories: true)
        _ = FileManager.default.createFile(atPath: Paths.log.path, contents: nil)

        let p = Process()
        p.executableURL = Paths.python
        p.arguments = [Paths.engine.path, "--data", Paths.data.path, "--models", Paths.models.path]
        var env = ProcessInfo.processInfo.environment
        env["PYTHONDONTWRITEBYTECODE"] = "1"      // never write into the signed app bundle
        env["PYTHONUNBUFFERED"] = "1"
        env.removeValue(forKey: "PYTHONPATH")
        env.removeValue(forKey: "PYTHONHOME")
        p.environment = env
        p.currentDirectoryURL = Paths.support
        let stdin = Pipe(), stdout = Pipe()
        p.standardInput = stdin
        p.standardOutput = stdout
        p.standardError = try FileHandle(forWritingTo: Paths.log)
        p.terminationHandler = { [weak self] proc in
            let code = proc.terminationStatus
            DispatchQueue.main.async { self?.onEvent?(.exited(code)) }
        }
        try p.run()
        process = p
        input = stdin.fileHandleForWriting

        let output = stdout.fileHandleForReading
        let thread = Thread { [weak self] in self?.readLoop(output) }
        thread.name = "silent.engine.read"
        thread.qualityOfService = .userInteractive
        thread.start()
    }

    func send(_ type: String, _ fields: [String: Any] = [:], payload: Data = Data()) {
        guard let input else { return }
        let message = Wire.encode(fields.merging(["type": type]) { $1 }, payload: payload)
        writer.async { try? input.write(contentsOf: message) }
    }

    func stop() {
        onEvent = nil
        let pipe = input
        input = nil
        writer.async { try? pipe?.close() }
    }

    private func readLoop(_ handle: FileHandle) {
        func exactly(_ n: Int) -> Data? {
            var out = Data(capacity: n)
            while out.count < n {
                guard let chunk = try? handle.read(upToCount: n - out.count), !chunk.isEmpty else { return nil }
                out.append(chunk)
            }
            return out
        }
        while let head = exactly(8) {
            let (n, m) = Wire.lengths([UInt8](head))
            guard let header = exactly(n), let payload = m == 0 ? Data() : exactly(m) else { return }
            do {
                guard let event = try EngineEvent.parse(header, payload) else { continue }
                DispatchQueue.main.async { [weak self] in self?.onEvent?(event) }
            } catch {
                NSLog("SILENT: unreadable engine message: \(error)")
            }
        }
    }
}
