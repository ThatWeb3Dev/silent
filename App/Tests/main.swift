// Core tests that need no Apple framework: wire format, history database, AI request building,
// and the real engine process driven through the app's own Engine class.
import Foundation

var failures = 0
func check(_ ok: Bool, _ what: String) {
    print(ok ? "ok    \(what)" : "FAIL  \(what)")
    if !ok { failures += 1 }
}

// History
let path = NSTemporaryDirectory() + "silent-test-\(UUID().uuidString).sqlite"
do {
    let h = HistoryStore(path: path)!
    let a = h.newSession(), b = h.newSession(), empty = h.newSession()
    let s1 = h.add(session: a, text: "How are you?", raw: "HOW ARE YOU", confidence: 0.8)
    _ = h.add(session: a, text: "It's 100% \"fine\"; DROP TABLE session", raw: "X", confidence: 0.4)
    _ = h.add(session: b, text: "Lunch at noon", raw: "LUNCH AT NOON", confidence: 0.9)
    check(h.sessions().map(\.id).sorted() == [a, b] && !h.sessions().contains { $0.id == empty }, "sessions with sentences are listed")
    check(h.sessions(matching: "lunch").map(\.id) == [b], "search ignores case")
    check(h.sessions(matching: "100%").map(\.id) == [a] && h.sessions(matching: "%zz").isEmpty, "search treats % literally")
    h.correct(s1, text: "Who are you?")
    check(h.sentences(in: a)[0].text == "Who are you?" && h.sentences(in: a)[0].corrected, "correction is stored")
    h.delete(session: a)
    check(h.sentences(in: a).isEmpty && h.sessions().count == 1, "deleting a session deletes its sentences")
    h.deleteAll()
    check(h.sessions().isEmpty, "delete all")
}
try? FileManager.default.removeItem(atPath: path)

// AI requests
let turns = [ChatTurn(role: .user, text: "Hi"), ChatTurn(role: .assistant, text: "Hello"), ChatTurn(role: .user, text: "Q")]
let c = try AssistantAPI.request(.claude, model: "claude-sonnet-5-6", key: "K", turns: turns)
let cb = try JSONSerialization.jsonObject(with: c.httpBody!) as! [String: Any]
check(c.value(forHTTPHeaderField: "x-api-key") == "K" && (cb["messages"] as! [Any]).count == 3 && cb["stream"] as? Bool == true, "Claude request")
let g = try AssistantAPI.request(.gemini, model: "gemini-3.8-flash", key: "K", turns: turns)
let gb = try JSONSerialization.jsonObject(with: g.httpBody!) as! [String: Any]
check(g.url!.absoluteString.hasSuffix("gemini-3.8-flash:streamGenerateContent?alt=sse") && !g.url!.absoluteString.contains("key=")
      && (gb["contents"] as! [[String: Any]])[1]["role"] as? String == "model", "Gemini request, key kept out of the address")
check(try AssistantAPI.delta(.claude, line: #"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Tok"}}"#) == "Tok", "Claude stream")
check(try AssistantAPI.delta(.claude, line: #"data: {"type":"message_stop"}"#) == nil && AssistantAPI.delta(.claude, line: "event: ping") == nil, "Claude stream ignores other events")
check(try AssistantAPI.delta(.gemini, line: #"data: {"candidates":[{"content":{"parts":[{"text":"hm","thought":true},{"text":"yo"}]}}]}"#) == "yo", "Gemini stream skips thoughts")
do { _ = try AssistantAPI.delta(.claude, line: #"data: {"type":"error","error":{"message":"Overloaded"}}"#); check(false, "stream error") }
catch { check(error.localizedDescription == "Overloaded", "stream errors are shown") }
check(AssistantAPI.parseModels(.gemini, Data(#"{"models":[{"name":"models/a","supportedGenerationMethods":["generateContent"]},{"name":"models/b","supportedGenerationMethods":["embedContent"]}]}"#.utf8)) == ["a"], "Gemini model list")
check(Prompts.all(name: "Aryan")[0] == "Hello, my name is Aryan." && Set(Prompts.all(name: "")).count == Prompts.all(name: "").count, "prompts are unique")

// The real engine, if a test installation is present
if CommandLine.arguments.contains("--engine") {
    let engine = Engine()
    var stages: [String] = [], tracks = 0, faces = 0, final: FinalMessage?, ready = false, forgotten = false, errors: [String] = []
    engine.onEvent = { e in
        switch e {
        case .stage(let s) where s.state == "done": stages.append(s.name)
        case .ready(let r, let s): ready = r.parameters > 0 && s.clips == 0
        case .track(let t, let p):
            tracks += 1
            if t.face, p.count == 478 * 8 + 9216 { faces += 1 }
        case .final(let f, _): final = f
        case .forgotten: forgotten = true
        case .error(let x): errors.append(x.message)
        default: break
        }
    }
    func wait(_ s: Double, _ until: () -> Bool) {
        let end = Date().addingTimeInterval(s)
        while !until(), Date() < end { RunLoop.main.run(until: Date().addingTimeInterval(0.02)) }
    }
    try engine.start()
    wait(240) { ready }
    check(ready && stages.contains("landmarks") && stages.contains("model"), "engine starts and reports real stages")
    engine.send("config", ["vocabulary": ["Aryan"], "hangover": 0.6, "learning": false, "diagnostics": false, "ollama": ""])
    let frames = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments.last!))
    let size = 1280 * 720 * 3 / 2, n = frames.count / size
    for i in 0..<n {
        engine.send("frame", ["id": i, "t": Double(i) / 15, "w": 1280, "h": 720], payload: frames.subdata(in: i * size..<(i + 1) * size))
        wait(10) { tracks > i }
    }
    check(tracks == n && faces == n, "\(faces) of \(n) frames tracked through the app's own pipe")
    wait(200) { final != nil }
    check((final?.frames ?? 0) > 20 && errors.isEmpty, "a sentence is segmented and decoded \(errors)")
    engine.send("forget")
    wait(30) { forgotten }
    check(forgotten, "personal data can be deleted")
    engine.stop()
}
print(failures == 0 ? "ALL PASSED" : "\(failures) FAILED")
exit(failures == 0 ? 0 : 1)
