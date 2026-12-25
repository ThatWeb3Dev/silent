import AppKit
import Carbon.HIToolbox
import Combine
import CoreVideo
import QuartzCore
import SwiftUI

enum Tab: String, CaseIterable { case live = "LIVE", history = "HISTORY", calibration = "CALIBRATION", settings = "SETTINGS" }

enum ViewMode: String, CaseIterable, Identifiable {
    case camera = "CAMERA", mesh = "MESH", mono = "MONO", holo = "HOLO"
    var id: String { rawValue }
}

/// One spoken sentence on screen.
struct Line: Identifiable, Equatable {
    var id: Int                 // the engine's segment number
    var row: Int64              // history row
    var words: [WordGuess]
    var end: String
    var raw: String
    var confidence: Double
    var edited = false

    var text: String { words.map(\.w).joined(separator: " ") + (words.isEmpty ? "" : end) }
}

/// Fast-changing tracking data, kept apart so that only the overlays redraw at camera rate.
@MainActor
final class LiveTrack: ObservableObject {
    @Published private(set) var info: TrackMessage?
    private(set) var points: [CGPoint] = []
    private(set) var patch: Data?
    private(set) var frameSize = CGSize(width: 1280, height: 720)
    /// Recent (openness, motion), newest last.
    private(set) var wave: [(open: Double, motion: Double)] = Array(repeating: (0, 0), count: 96)
    private(set) var cameraFPS = 0.0
    private(set) var latency = 0.0
    private var arrivals: [Double] = []

    var hasFace: Bool { info?.face == true }

    func update(_ m: TrackMessage, _ payload: Data, size: CGSize, latency ms: Double) {
        frameSize = size
        latency = latency == 0 ? ms : latency * 0.9 + ms * 0.1
        arrivals.append(m.t)
        arrivals.removeAll { $0 < m.t - 1 || $0 > m.t }
        if let first = arrivals.first, m.t - first > 0.2 { cameraFPS = Double(arrivals.count - 1) / (m.t - first) }
        let n = m.points ?? 0
        if m.face, payload.count >= n * 8 {
            points = payload.withUnsafeBytes { raw in
                (0..<n).map { i in
                    CGPoint(x: CGFloat(raw.loadUnaligned(fromByteOffset: i * 8, as: Float32.self)),
                            y: CGFloat(raw.loadUnaligned(fromByteOffset: i * 8 + 4, as: Float32.self)))
                }
            }
            patch = payload.count >= n * 8 + 9216 ? Data(payload.suffix(9216)) : nil
        } else {
            points = []
            patch = nil
        }
        wave.removeFirst()
        wave.append((m.openness ?? 0, m.motion ?? 0))
        info = m
    }

    func clear() {
        points = []
        patch = nil
        arrivals = []
        cameraFPS = 0
        latency = 0
        wave = Array(repeating: (0, 0), count: 96)
        info = nil
    }
}

struct BootStep: Identifiable {
    enum State { case waiting, running, done, failed }
    let id: String
    let title: String
    var state: State = .waiting
    var detail = ""
}

@MainActor
final class AppModel: ObservableObject {
    // Screen
    @Published var tab: Tab = .live
    @Published var mode: ViewMode = .camera
    @Published var booting = true
    @Published var focus = false
    @Published var hiddenPreview = false
    @Published var diagnostics = false { didSet { sendConfig() } }
    @Published var assistantOpen = false
    @Published var notice: String?

    // Engine and camera
    @Published var steps: [BootStep] = [
        BootStep(id: "engine", title: "Initializing neural engine..."),
        BootStep(id: "model", title: "Loading visual speech model..."),
        BootStep(id: "camera", title: "Establishing camera connection..."),
        BootStep(id: "landmarks", title: "Detecting facial landmarks..."),
        BootStep(id: "lips", title: "Calibrating lip tracking..."),
        BootStep(id: "ready", title: "Awaiting silent speech."),
    ]
    @Published var ready: ReadyMessage?
    @Published var fatal: String?
    @Published var cameraState: Camera.State = .off
    @Published var running = false
    @Published var metrics: MetricsMessage?
    let track = LiveTrack()
    let renderer = FrameRenderer()

    // Transcript
    @Published var lines: [Line] = []
    @Published var partial: [WordGuess] = []
    @Published var speaking = false
    @Published var decoding = false
    @Published var lastFinal: FinalMessage?
    @Published var lastClip = Data()
    @Published var partialMS = 0.0
    @Published var sessionStart: Date?
    @Published var elapsedBefore = 0.0
    var wordCount: Int { lines.reduce(0) { $0 + $1.words.count } }
    var transcript: String { lines.map(\.text).joined(separator: " ") }

    // Personal model
    @Published var clips = 0
    @Published var heldOut = 0
    @Published var profile: LipProfile?
    @Published var report: TrainingReport?
    @Published var calibration = CalibrationState()

    // Assistant
    @Published var turns: [ChatTurn] = []
    @Published var draft = ""
    @Published var thinking = false
    private var chatTask: Task<Void, Never>?

    // Settings
    @AppStorage("cameraID") var cameraID = ""
    @AppStorage("learning") var learning = false
    @AppStorage("vocabulary") var vocabulary = ""
    @AppStorage("userName") var userName = ""
    @AppStorage("pause") var pause = 0.8
    @AppStorage("ollama") var ollama = ""
    @AppStorage("voice") var voiceID = ""
    @AppStorage("provider") var providerName = Provider.claude.rawValue
    @AppStorage("claudeModel") var claudeModel = Provider.claude.defaultModel
    @AppStorage("geminiModel") var geminiModel = Provider.gemini.defaultModel
    @Published var ollamaModels: [String] = []

    var provider: Provider { Provider(rawValue: providerName) ?? .claude }
    var chatModel: String { provider == .claude ? claudeModel : geminiModel }

    let history: HistoryStore?
    let typist = Typist()
    let voice = Voice()
    private let engine = Engine()
    private let camera = Camera()
    private let feed = FrameFeed()
    private var sessionID: Int64?
    private var facesSeen = 0
    private var faceWait: Task<Void, Never>?
    private var noticeTask: Task<Void, Never>?
    private var floating: FloatingPanel?
    @Published var floatingOpen = false

    init() {
        try? FileManager.default.createDirectory(at: Paths.support, withIntermediateDirectories: true)
        history = HistoryStore(path: Paths.database.path)
        engine.onEvent = { [weak self] e in MainActor.assumeIsolated { self?.handle(e) } }
        camera.onState = { [weak self] s in MainActor.assumeIsolated { self?.cameraChanged(s) } }
        let feed = self.feed, engine = self.engine, renderer = self.renderer
        camera.onFrame = { buffer, t in
            guard let id = feed.admit(buffer) else { return }
            guard let packed = Camera.pack(buffer) else { feed.release(id); return }
            if !feed.tracking { renderer.show(buffer) }
            engine.send("frame", ["id": id, "t": t, "w": packed.width, "h": packed.height], payload: packed.data)
        }
        let cmdOpt = cmdKey | optionKey
        HotKeys.shared.add(key: kVK_ANSI_S, modifiers: cmdOpt) { [weak self] in self?.toggle() }
        HotKeys.shared.add(key: kVK_Return, modifiers: cmdOpt) { [weak self] in self?.insertLast() }
    }

    // MARK: start up

    func boot() {
        if let missing = Engine.missingPiece {
            fail(missing + " Run \u{201C}Install SILENT.command\u{201D} once, then open SILENT again.")
            return
        }
        do { try engine.start() } catch { fail("The engine could not start: \(error.localizedDescription)"); return }
        sendConfig()
        start()
    }

    private func step(_ id: String, _ state: BootStep.State, _ detail: String = "") {
        guard let i = steps.firstIndex(where: { $0.id == id }) else { return }
        steps[i].state = state
        if !detail.isEmpty { steps[i].detail = detail }
        guard booting, !steps.contains(where: { $0.id != "ready" && $0.state != .done }) else { return }
        steps[steps.count - 1].state = .done
        Task {
            try? await Task.sleep(nanoseconds: 900_000_000)
            enter()
        }
    }

    func enter() { withAnimation(.easeInOut(duration: 0.9)) { booting = false } }

    private func fail(_ message: String) {
        fatal = message
        for i in steps.indices where steps[i].state == .running { steps[i].state = .failed }
    }

    func say(_ message: String) {
        withAnimation { notice = message }
        noticeTask?.cancel()
        noticeTask = Task {
            try? await Task.sleep(nanoseconds: 4_500_000_000)
            if !Task.isCancelled { withAnimation { notice = nil } }
        }
    }

    // MARK: camera

    func start() {
        guard !running else { return }
        running = true
        step("camera", .running)
        if sessionStart == nil { sessionStart = Date() }
        camera.start(deviceID: cameraID.isEmpty ? nil : cameraID)
    }

    func stop() {
        guard running else { return }
        running = false
        if let s = sessionStart { elapsedBefore += Date().timeIntervalSince(s) }
        sessionStart = nil
        camera.stop()
        engine.send("pause")
        feed.reset()
        renderer.clear()
        track.clear()
        partial = []
        speaking = false
    }

    func toggle() { running ? stop() : start() }

    func switchCamera(_ id: String) {
        cameraID = id
        if running { stop(); start() }
    }

    private func cameraChanged(_ s: Camera.State) {
        if s == .off && running { return }          // a stale report from a restart
        cameraState = s
        switch s {
        case .live:
            step("camera", .done, "1280 × 720")
            if booting { step("lips", .running, "Looking for your face") }
            faceWait?.cancel()
            faceWait = Task {
                try? await Task.sleep(nanoseconds: 9_000_000_000)
                if !Task.isCancelled, booting, facesSeen < 20 { step("lips", .done, "No face yet. Sit facing the camera.") }
            }
        case .denied:
            step("camera", .failed, "Camera access is off")
            running = false
            fatal = "SILENT needs the camera to read your lips. Turn it on in System Settings > Privacy & Security > Camera, then reopen SILENT."
        case .failed(let why):
            step("camera", .failed, why)
            running = false
            say(why)
            if booting { fatal = why }
        default: break
        }
    }

    // MARK: engine events

    func sendConfig() {
        let words = vocabulary.split(whereSeparator: { ",\n".contains($0) })
            .map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        let names = userName.isEmpty ? words : words + [userName]
        engine.send("config", ["learning": learning, "diagnostics": diagnostics, "ollama": ollama,
                               "vocabulary": names, "hangover": pause])
    }

    func findOllama() { engine.send("ollama_list") }

    private func adopt(_ s: StatusMessage) {
        clips = s.clips ?? clips
        heldOut = s.held_out ?? heldOut
        profile = s.profile
        report = s.report
    }

    private func handle(_ e: EngineEvent) {
        switch e {
        case .track(let m, let payload):
            guard let sent = feed.finish(m.id), running else { return }
            renderer.show(sent.buffer)
            let size = CGSize(width: CVPixelBufferGetWidth(sent.buffer), height: CVPixelBufferGetHeight(sent.buffer))
            track.update(m, payload, size: size, latency: (CACurrentMediaTime() - sent.at) * 1000)
            if booting, m.face {
                facesSeen += 1
                if facesSeen == 20 { step("lips", .done, "\(m.points ?? 0) points locked") }
            }
        case .skipped(let id):
            feed.release(id)
        case .stage(let s):
            step(s.name, s.state == "done" ? .done : s.state == "failed" ? .failed : .running,
                 s.ms > 0 ? "\(s.detail)  ·  \(Int(s.ms)) ms" : s.detail)
        case .ready(let r, let status):
            ready = r
            adopt(status)
        case .speech(let s):
            speaking = s.state == "start"
            decoding = s.state == "end"
            if s.state == "drop" { partial = [] }
            if s.state == "drop", s.reason == "model busy" { say("The model is busy, so that sentence was not read.") }
        case .partial(let p):
            partialMS = p.ms
            if speaking { withAnimation(.easeOut(duration: 0.18)) { partial = p.words } }
        case .final(let f, let clip):
            finish(f, clip)
        case .metrics(let m):
            metrics = m
        case .take(let t, let s):
            if t.ok { adopt(s) }
            calibration.took(t)
        case .takeRead(let r):
            calibration.reads.append(r)
        case .rest(let r):
            calibration.rested(r.ok)
        case .training(let t):
            calibration.training = t
        case .trained(let t, let s):
            adopt(s)
            calibration.training = nil
            calibration.outcome = t
        case .corrected(let c, let s):
            adopt(StatusMessage(clips: s.clips, held_out: s.held_out, profile: s.profile ?? profile, report: s.report ?? report))
            if c.saved { say("Correction saved as a training example.") }
        case .forgotten(let s):
            clips = 0; heldOut = 0; profile = nil; report = nil
            adopt(s)
            calibration = CalibrationState()
            say("All calibration and training data has been deleted.")
        case .ollama(let list):
            ollamaModels = list
        case .error(let err):
            if err.fatal == true { fail(err.message) } else { say(err.message) }
        case .exited(let code):
            stop()
            if fatal == nil { fail("The recognition engine stopped (code \(code)). Its log is at \(Paths.log.path).") }
        }
    }

    private func finish(_ f: FinalMessage, _ clip: Data) {
        decoding = false
        lastFinal = f
        if !clip.isEmpty { lastClip = clip }
        withAnimation(.easeOut(duration: 0.3)) {
            partial = []
            // During calibration the user is reading prompts, not talking to the computer.
            guard !f.words.isEmpty, tab != .calibration else { return }
            var line = Line(id: f.seg, row: 0, words: f.words, end: f.end, raw: f.raw, confidence: f.confidence)
            if let history {
                if sessionID == nil { sessionID = history.newSession() }
                line.row = history.add(session: sessionID!, text: line.text, raw: f.raw, confidence: f.confidence)
            }
            lines.append(line)
            if assistantOpen { draft += (draft.isEmpty ? "" : " ") + line.text }
        }
    }

    // MARK: transcript

    func correct(_ line: Line, to text: String) {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let i = lines.firstIndex(where: { $0.id == line.id }), !clean.isEmpty, clean != line.text else { return }
        let end = clean.last.map { ".?!".contains($0) } == true ? String(clean.last!) : ""
        let body = end.isEmpty ? clean : String(clean.dropLast())
        lines[i].words = body.split(separator: " ").map { WordGuess(w: String($0), c: 1, alts: nil) }
        lines[i].end = end
        lines[i].edited = true
        history?.correct(line.row, text: clean)
        engine.send("correction", ["seg": line.id, "text": clean])
    }

    func replace(_ line: Line, word: Int, with alt: String) {
        var words = line.words.map(\.w)
        guard words.indices.contains(word) else { return }
        words[word] = word == 0 ? alt.prefix(1).uppercased() + alt.dropFirst() : alt
        correct(line, to: words.joined(separator: " ") + line.end)
    }

    func copy(_ text: String? = nil) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text ?? transcript, forType: .string)
        say("Copied.")
    }

    /// Clears the screen and starts a new saved session. History keeps what was said.
    func clear() {
        withAnimation { lines = []; partial = [] }
        sessionID = nil
    }

    func save() {
        guard !lines.isEmpty else { return }
        if history == nil { say("History could not be opened. Use Export instead."); return }
        clear()
        say("Session saved to History.")
    }

    func speak() {
        guard !lines.isEmpty else { return }
        voice.speak(transcript, voice: voiceID)
    }

    func export(_ text: String, name: String) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = name + ".txt"
        panel.allowedContentTypes = [.plainText]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try text.write(to: url, atomically: true, encoding: .utf8) } catch { say(error.localizedDescription) }
    }

    func insertLast() {
        guard let line = lines.last else { say("There is nothing to insert yet."); return }
        insert(line.text)
    }

    func insert(_ text: String) {
        Task { if let problem = await typist.insert(text + " ") { say(problem) } }
    }

    func toggleFloating() {
        if floating == nil { floating = FloatingPanel(model: self) }
        floatingOpen.toggle()
        floatingOpen ? floating?.orderFrontRegardless() : floating?.orderOut(nil)
    }

    // MARK: assistant

    func ask() {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !thinking else { return }
        guard let key = Keychain.get(provider.keyName), !key.isEmpty else {
            say("Add your \(provider.rawValue) API key in Settings first.")
            return
        }
        draft = ""
        thinking = true
        turns.append(ChatTurn(role: .user, text: text))
        let sent = turns, provider = self.provider, model = chatModel
        chatTask = Task {
            do {
                try await AssistantAPI.stream(provider, model: model, key: key, turns: sent) { [weak self] piece in
                    guard let self else { return }
                    if self.turns.last?.role == .assistant { self.turns[self.turns.count - 1].text += piece }
                    else { self.turns.append(ChatTurn(role: .assistant, text: piece)) }
                }
            } catch {
                // Take the unanswered question back so that it can be sent again.
                if turns.last?.role == .user { draft = turns.removeLast().text }
                if !Task.isCancelled { say(error.localizedDescription) }
            }
            thinking = false
        }
    }

    func cancelAsk() { chatTask?.cancel() }

    // MARK: calibration

    func beginRest() {
        calibration.resting = true
        engine.send("rest_begin")
        Task {
            try? await Task.sleep(nanoseconds: 3_000_000_000)
            engine.send("rest_end")
        }
    }

    func toggleTake() {
        if calibration.recording {
            calibration.recording = false
            calibration.waiting = true
            engine.send("take_end")
        } else if !calibration.waiting, running {
            calibration.recording = true
            calibration.problem = nil
            engine.send("take_begin", ["text": calibration.prompt(userName)])
        }
    }

    func cancelTake() {
        guard calibration.recording else { return }
        calibration.recording = false
        engine.send("take_cancel")
    }

    func train() {
        calibration.outcome = nil
        calibration.training = TrainingMessage(phase: "baseline", step: 0, total: 1)
        engine.send("train")
    }

    func cancelTraining() { engine.send("train_cancel") }
    func forgetMe() { engine.send("forget") }

    func shutdown() {
        camera.stop()
        engine.stop()
    }
}

struct CalibrationState {
    var stage = 0                       // 0 intro, 1 rest, 2 sentences
    var index = 0
    var resting = false
    var recording = false
    var waiting = false
    var problem: String?
    var reads: [TakeReadMessage] = []
    var training: TrainingMessage?
    var outcome: TrainedMessage?

    func prompt(_ name: String) -> String {
        let all = Prompts.all(name: name)
        return all[index % all.count]
    }

    mutating func rested(_ ok: Bool) {
        resting = false
        problem = ok ? nil : "I could not see your face. Move into the frame and try again."
        if ok { stage = 2 }
    }

    mutating func took(_ t: TakeMessage) {
        waiting = false
        problem = t.ok ? nil : t.problem
        if t.ok { index += 1 }
    }
}

/// Holds the few frames the engine is working on, so that each result is drawn over the exact
/// frame it came from. Also limits how many frames are in flight.
final class FrameFeed: @unchecked Sendable {
    struct Sent { let buffer: CVPixelBuffer; let at: Double }
    private let lock = NSLock()
    private var waiting: [Int: Sent] = [:]
    private var next = 0
    private var results = 0

    /// True once the engine is answering, after which only analysed frames are shown.
    var tracking: Bool { lock.withLock { results > 0 } }

    func admit(_ b: CVPixelBuffer) -> Int? {
        lock.withLock {
            let now = CACurrentMediaTime()
            // While the engine is still starting, forget frames it has not reached.
            waiting = waiting.filter { now - $0.value.at < 2 }
            guard waiting.count < 3 else { return nil }
            next += 1
            waiting[next] = Sent(buffer: b, at: now)
            return next
        }
    }

    func finish(_ id: Int) -> Sent? {
        lock.withLock {
            results += 1
            return waiting.removeValue(forKey: id)
        }
    }

    func release(_ id: Int) { _ = lock.withLock { waiting.removeValue(forKey: id) } }

    func reset() { lock.withLock { waiting = [:]; results = 0 } }
}
