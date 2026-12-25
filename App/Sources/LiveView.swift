import SwiftUI

struct LiveView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        GeometryReader { geo in
            VStack(spacing: 14) {
                HStack(spacing: 14) {
                    Viewport()
                    if model.assistantOpen {
                        AssistantPanel().frame(width: max(300, geo.size.width * 0.30))
                            .transition(.move(edge: .trailing).combined(with: .opacity))
                    } else {
                        IntelligencePanel(track: model.track).frame(width: max(248, geo.size.width * 0.19))
                            .transition(.opacity)
                    }
                }
                .frame(height: geo.size.height * 0.745)
                TranscriptArea()
            }
        }
        .padding(.horizontal, 22).padding(.bottom, 18)
    }
}

struct Viewport: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        ZStack {
            if model.hiddenPreview {
                InvisibleNotice()
            } else {
                CameraView(renderer: model.renderer, mode: model.mode)
                FaceOverlay(track: model.track, mode: model.mode)
            }
            if !model.running { Paused() }
        }
        .clipped()
        .overlay(alignment: .topLeading) {
            HStack(spacing: 8) {
                Circle().fill(model.cameraState == .live ? Color.cyan1 : Color.faint).frame(width: 6, height: 6)
                Tag(model.cameraState == .live ? "CAMERA IN USE" : "CAMERA OFF", .white.opacity(0.8))
            }.padding(12)
        }
        .overlay(alignment: .topTrailing) {
            HStack(spacing: 0) {
                ForEach(ViewMode.allCases) { m in
                    Button { model.mode = m } label: {
                        Tag(m.rawValue, model.mode == m ? .cyan1 : .muted)
                            .padding(.horizontal, 9).padding(.vertical, 6)
                            .background(Color.cyan1.opacity(model.mode == m ? 0.12 : 0))
                            .contentShape(Rectangle())
                    }.buttonStyle(.plain)
                }
            }
            .background(Color.ink.opacity(0.6)).padding(10)
            .opacity(model.hiddenPreview ? 0 : 1)
        }
        .overlay(alignment: .bottomTrailing) {
            if !model.hiddenPreview { LipViewport(track: model.track).padding(12) }
        }
        .overlay(alignment: .bottomLeading) {
            HStack(spacing: 8) {
                Button(model.hiddenPreview ? "Show preview" : "Invisible") { model.hiddenPreview.toggle() }
                Button("Focus") { withAnimation { model.focus = true } }
                Button(model.floatingOpen ? "Close float" : "Float") { model.toggleFloating() }
                Button("Diagnostics") { withAnimation { model.diagnostics.toggle() } }
            }
            .buttonStyle(TechButton()).background(Color.ink.opacity(0.55)).padding(12)
        }
        .glass(model.speaking)
        .animation(.easeOut(duration: 0.25), value: model.speaking)
    }
}

private struct Paused: View {
    @EnvironmentObject var model: AppModel
    var body: some View {
        VStack(spacing: 14) {
            Text("Camera released").font(.light(22)).foregroundStyle(.white)
            Button("Start reading") { model.start() }.buttonStyle(TechButton(primary: true))
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity).background(Color.ink.opacity(0.85))
    }
}

private struct InvisibleNotice: View {
    var body: some View {
        VStack(spacing: 10) {
            Image(systemName: "video.fill").font(.system(size: 20)).foregroundStyle(Color.cyan1)
            Text("Preview hidden. The camera is still on and reading your lips.")
                .font(.inter(14)).foregroundStyle(Color.muted)
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

struct IntelligencePanel: View {
    @EnvironmentObject var model: AppModel
    @ObservedObject var track: LiveTrack

    private struct Row: Identifiable {
        let id: String
        let value: String
        var level: Double?
        var good = true
    }

    private var rows: [Row] {
        let i = track.info
        let face = track.hasFace
        let light = i?.light ?? 0
        let iod = i?.iod ?? 0
        var out: [Row] = []
        out.append(Row(id: "FACE", value: face ? "LOCKED" : model.running ? "SEARCHING" : "OFF", good: face))
        out.append(Row(id: "LIPS", value: !face ? "NONE" : iod < 55 ? "TOO SMALL" : "TRACKING", good: face && iod >= 55))
        out.append(Row(id: "MOVEMENT", value: String(format: "%.3f", i?.motion ?? 0), level: min(1, (i?.motion ?? 0) / 0.035)))
        out.append(Row(id: "SPEECH", value: model.speaking ? "ACTIVE" : model.decoding ? "READING" : "IDLE", good: model.speaking || model.decoding))
        out.append(Row(id: "CONFIDENCE", value: model.lines.last.map { "\(Int($0.confidence * 100))%" } ?? "NO READING YET",
                       level: model.lines.last?.confidence))
        out.append(Row(id: "CAMERA", value: String(format: "%.0f FPS", track.cameraFPS), good: track.cameraFPS >= 19))
        out.append(Row(id: "TRACKING", value: String(format: "%.0f MS", track.latency)))
        out.append(Row(id: "INFERENCE", value: model.lastFinal.map { String(format: "%.0f MS", $0.total_ms) } ?? "NO READING YET"))
        out.append(Row(id: "LIGHT", value: !face ? "NO FACE" : light > 0.7 ? "GOOD" : light > 0.35 ? "FAIR" : "POOR",
                       level: face ? light : nil, good: light > 0.35))
        out.append(Row(id: "HEAD", value: face ? String(format: "Y%+.0f P%+.0f R%+.0f", i?.yaw ?? 0, i?.pitch ?? 0, i?.roll ?? 0) : "NO FACE"))
        out.append(Row(id: "MODEL", value: model.ready == nil ? "LOADING" : model.calibration.training != nil ? "TRAINING"
                       : model.report != nil ? "PERSONAL" : "PRETRAINED", good: model.ready != nil))
        out.append(Row(id: "DEVICE", value: model.ready.map { $0.device == "mps" ? "APPLE GPU" : $0.device.uppercased() } ?? "STARTING"))
        out.append(Row(id: "WORDS", value: "\(model.wordCount)"))
        return out
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Tag("INTELLIGENCE", .cyan1)
                Spacer()
                TimelineView(.periodic(from: .now, by: 1)) { t in
                    Tag(clock(model.elapsedBefore + (model.sessionStart.map { t.date.timeIntervalSince($0) } ?? 0)), .muted)
                }
            }.padding(.bottom, 10)
            MouthWave(track: track).frame(height: 64)
            Tag("MOUTH MOVEMENT").padding(.top, 4).padding(.bottom, 10)
            ForEach(rows) { r in
                VStack(spacing: 0) {
                    Rectangle().fill(Color.hair).frame(height: 0.5)
                    HStack(spacing: 8) {
                        Tag(r.id, .muted)
                        Spacer(minLength: 4)
                        if let l = r.level {
                            ZStack(alignment: .leading) {
                                Rectangle().fill(Color.white.opacity(0.08))
                                Rectangle().fill(Color.cyan1).frame(width: 34 * CGFloat(max(0, min(1, l))))
                            }.frame(width: 34, height: 2)
                        }
                        Text(r.value).font(.mono(11)).foregroundStyle(r.good ? Color.white : Color.warn).lineLimit(1)
                            .minimumScaleFactor(0.7)
                    }.frame(maxHeight: .infinity)
                }.frame(minHeight: 16, maxHeight: 32)
            }
            Spacer(minLength: 0)
        }
        .padding(14)
        .frame(maxHeight: .infinity, alignment: .top)
        .glass()
    }
}

// MARK: transcript

/// Wraps words like text while keeping each one a view.
struct Flow: Layout {
    var spacing: CGFloat = 10
    var line: CGFloat = 8

    private func rows(_ width: CGFloat, _ subviews: Subviews) -> [(range: Range<Int>, height: CGFloat)] {
        var out: [(range: Range<Int>, height: CGFloat)] = []
        var start = 0, x: CGFloat = 0, h: CGFloat = 0
        for i in subviews.indices {
            let s = subviews[i].sizeThatFits(.unspecified)
            if i > start, x + s.width > width {
                out.append((start..<i, h))
                start = i; x = 0; h = 0
            }
            x += s.width + spacing
            h = max(h, s.height)
        }
        if start < subviews.count { out.append((start..<subviews.count, h)) }
        return out
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.width ?? 800
        let r = rows(width, subviews)
        return CGSize(width: width, height: r.reduce(0) { $0 + $1.height } + line * CGFloat(max(0, r.count - 1)))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var y = bounds.minY
        for row in rows(bounds.width, subviews) {
            var x = bounds.minX
            for i in row.range {
                let s = subviews[i].sizeThatFits(.unspecified)
                subviews[i].place(at: CGPoint(x: x, y: y), anchor: .topLeading, proposal: .unspecified)
                x += s.width + spacing
            }
            y += row.height + line
        }
    }
}

struct Cursor: View {
    var height: CGFloat = 26
    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.5)) { t in
            Rectangle().fill(Color.cyan1).frame(width: 2, height: height)
                .opacity(Int(t.date.timeIntervalSinceReferenceDate * 2) % 2 == 0 ? 1 : 0.1)
        }.accessibilityHidden(true)
    }
}

let sureEnough = 0.6

struct LineView: View {
    @EnvironmentObject var model: AppModel
    let line: Line
    var size: CGFloat = 26
    @Local var editing = false
    @Local var text = ""
    @Local var over = false

    var body: some View {
        if editing {
            HStack(spacing: 10) {
                TextField("What you said", text: $text).textFieldStyle(.plain).font(.light(size)).foregroundStyle(.white)
                    .onSubmit(commit)
                Button("Save", action: commit).buttonStyle(TechButton(primary: true))
                Button("Cancel") { editing = false }.buttonStyle(TechButton())
            }
        } else {
            HStack(alignment: .top, spacing: 12) {
                Flow(spacing: size * 0.3) {
                    ForEach(Array(line.words.enumerated()), id: \.offset) { i, w in word(i, w) }
                }
                HStack(spacing: 6) {
                    Button("Fix") { text = line.text; editing = true }
                    Button("Insert") { model.insert(line.text) }
                }
                .buttonStyle(TechButton()).opacity(over ? 1 : 0.25)
            }
            .onHover { over = $0 }
            .accessibilityElement(children: .contain)
        }
    }

    @ViewBuilder
    private func word(_ i: Int, _ w: WordGuess) -> some View {
        let sure = w.c >= sureEnough
        let last = i == line.words.count - 1
        let alts = w.alts ?? []
        let face = VStack(alignment: .leading, spacing: 1) {
            Text(w.w + (last ? line.end : "")).font(.light(size)).foregroundStyle(sure ? Color.white : Color.cyan1)
            if !sure, let first = alts.first {
                Text(alts.prefix(2).joined(separator: " / ")).font(.inter(11)).foregroundStyle(Color.muted)
                    .accessibilityLabel("or \(first)")
            }
        }
        if alts.isEmpty {
            face
        } else {
            Menu {
                ForEach(alts, id: \.self) { a in Button(a) { model.replace(line, word: i, with: a) } }
            } label: { face }
            .menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden).fixedSize()
            .help("Confidence \(Int(w.c * 100))%. Click for other readings.")
        }
    }

    private func commit() {
        model.correct(line, to: text)
        editing = false
    }
}

struct PartialView: View {
    let words: [WordGuess]
    var size: CGFloat = 26
    var body: some View {
        Flow(spacing: size * 0.3) {
            ForEach(Array(words.enumerated()), id: \.offset) { _, w in
                Text(w.w).font(.light(size)).foregroundStyle(Color.cyan1.opacity(0.55 + 0.45 * w.c))
                    .transition(.opacity.combined(with: .offset(y: 6)))
            }
            Cursor(height: size)
        }
    }
}

struct TranscriptArea: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        ForEach(model.lines) { LineView(line: $0).id($0.id) }
                        if model.speaking || !model.partial.isEmpty || model.decoding {
                            PartialView(words: model.partial)
                        } else if model.lines.isEmpty {
                            HStack(spacing: 10) {
                                Text(model.running ? "I'm watching. Start speaking silently." : "Paused. The camera is off.")
                                    .font(.light(26)).foregroundStyle(Color.faint)
                                if model.running { Cursor() }
                            }
                        }
                        Color.clear.frame(height: 1).id("end")
                    }.frame(maxWidth: .infinity, alignment: .leading)
                }
                .onChange(of: model.lines.count) { withAnimation { proxy.scrollTo("end") } }
                .onChange(of: model.partial.count) { proxy.scrollTo("end") }
            }
            HStack(spacing: 8) {
                Button(model.running ? "Pause" : "Start") { model.toggle() }.buttonStyle(TechButton(primary: true))
                Group {
                    Button("Copy") { model.copy() }
                    Button("Clear") { model.clear() }
                    Button("Save") { model.save() }
                    Button("Speak aloud") { model.speak() }
                    Button("Export") { model.export(model.transcript, name: "SILENT transcript") }
                }.buttonStyle(TechButton()).disabled(model.lines.isEmpty)
                Button(model.assistantOpen ? "Close AI" : "Ask AI") { withAnimation { model.assistantOpen.toggle() } }
                    .buttonStyle(TechButton(primary: model.assistantOpen))
                Spacer()
                if let r = model.ready, r.model != "Auto-AVSR LRS3" { Tag(r.model, .warn) }
                Tag(model.report == nil ? "TIP: CALIBRATE FOR FAR BETTER READING" : "READING WITH YOUR LIP PROFILE")
            }
        }
        .padding(16)
        .frame(maxHeight: .infinity)
        .glass(model.speaking)
    }
}

// MARK: assistant

struct AssistantPanel: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Picker("AI", selection: Binding(get: { model.providerName }, set: { model.providerName = $0 })) {
                    ForEach(Provider.allCases) { Text($0.rawValue).tag($0.rawValue) }
                }.pickerStyle(.segmented).labelsHidden().frame(width: 150)
                Spacer()
                if !model.turns.isEmpty { Button("New chat") { model.cancelAsk(); model.turns = [] }.buttonStyle(TechButton()) }
            }
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        if model.turns.isEmpty {
                            Text("Mouth a question. Check the text below, then send it.")
                                .font(.inter(14)).foregroundStyle(Color.muted)
                        }
                        ForEach(model.turns) { t in
                            VStack(alignment: .leading, spacing: 5) {
                                Tag(t.role == .user ? "YOU" : model.provider.rawValue.uppercased(), t.role == .user ? .faint : .cyan1)
                                Text(LocalizedStringKey(t.text)).font(.inter(14)).lineSpacing(4)
                                    .foregroundStyle(t.role == .user ? Color.muted : Color.white).textSelection(.enabled)
                            }
                        }
                        if model.thinking { Cursor(height: 14) }
                        Color.clear.frame(height: 1).id("end")
                    }.frame(maxWidth: .infinity, alignment: .leading)
                }
                .onChange(of: model.turns.last?.text) { proxy.scrollTo("end") }
            }
            TextField("Your question appears here", text: $model.draft, axis: .vertical)
                .textFieldStyle(.plain).font(.inter(15)).foregroundStyle(.white).lineLimit(1...5)
                .padding(10).overlay(Rectangle().strokeBorder(Color.hair))
            HStack {
                Button("Clear") { model.draft = "" }.buttonStyle(TechButton()).disabled(model.draft.isEmpty)
                Spacer()
                if model.thinking {
                    Button("Stop") { model.cancelAsk() }.buttonStyle(TechButton())
                } else {
                    Button("Send to \(model.provider.rawValue)") { model.ask() }
                        .buttonStyle(TechButton(primary: true)).keyboardShortcut(.return, modifiers: .command)
                        .disabled(model.draft.isEmpty)
                }
            }
            Tag("ONLY THIS TEXT LEAVES YOUR MAC")
        }
        .padding(14).frame(maxHeight: .infinity).glass(model.thinking)
    }
}

// MARK: focus, floating, diagnostics

struct FocusView: View {
    @EnvironmentObject var model: AppModel
    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            VStack(spacing: 40) {
                FaceOverlay(track: model.track, mode: .camera, lipsOnly: true).frame(maxHeight: .infinity)
                Group {
                    if !model.partial.isEmpty || model.speaking { PartialView(words: model.partial, size: 34) }
                    else if let l = model.lines.last { LineView(line: l, size: 34) }
                    else { Text("I'm watching. Start speaking silently.").font(.light(30)).foregroundStyle(Color.faint) }
                }.frame(maxWidth: 900, minHeight: 130, alignment: .top)
            }.padding(50)
        }
        .overlay(alignment: .topTrailing) {
            Button("Exit focus") { withAnimation { model.focus = false } }
                .buttonStyle(TechButton()).keyboardShortcut(.cancelAction).padding(20)
        }
        .overlay(alignment: .topLeading) {
            HStack { Circle().fill(model.cameraState == .live ? Color.cyan1 : Color.faint).frame(width: 6, height: 6)
                Tag(model.cameraState == .live ? "CAMERA IN USE" : "CAMERA OFF") }.padding(26)
        }
    }
}

final class FloatingPanel: NSPanel {
    init(model: AppModel) {
        super.init(contentRect: NSRect(x: 0, y: 0, width: 560, height: 132),
                   styleMask: [.nonactivatingPanel, .borderless, .resizable], backing: .buffered, defer: false)
        level = .floating
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        isMovableByWindowBackground = true
        backgroundColor = .clear
        isOpaque = false
        hasShadow = true
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = true
        contentView = NSHostingView(rootView: FloatingView().environmentObject(model).preferredColorScheme(.dark))
        if let screen = NSScreen.main?.visibleFrame {
            setFrameOrigin(NSPoint(x: screen.midX - 280, y: screen.minY + 60))
        }
    }
    override var canBecomeKey: Bool { true }
}

struct FloatingView: View {
    @EnvironmentObject var model: AppModel
    var body: some View {
        HStack(spacing: 14) {
            LipViewport(track: model.track, side: 92)
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Circle().fill(model.cameraState == .live ? Color.cyan1 : Color.faint).frame(width: 6, height: 6)
                    Tag(model.cameraState == .live ? "SILENT · CAMERA IN USE" : "SILENT · CAMERA OFF", .muted)
                    Spacer()
                    Button { model.toggleFloating() } label: { Image(systemName: "xmark").font(.system(size: 10)) }
                        .buttonStyle(.plain).foregroundStyle(Color.muted).accessibilityLabel("Close floating window")
                }
                Group {
                    if !model.partial.isEmpty || model.speaking { PartialView(words: model.partial, size: 18) }
                    else if let l = model.lines.last { Text(l.text).font(.inter(17)).foregroundStyle(.white).lineLimit(2) }
                    else { Text("I'm watching.").font(.inter(17)).foregroundStyle(Color.faint) }
                }.frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                HStack(spacing: 8) {
                    Button("Insert") { model.insertLast() }.buttonStyle(TechButton(primary: true)).disabled(model.lines.isEmpty)
                    Button(model.running ? "Pause" : "Start") { model.toggle() }.buttonStyle(TechButton())
                    Button("Copy") { if let l = model.lines.last { model.copy(l.text) } }.buttonStyle(TechButton())
                        .disabled(model.lines.isEmpty)
                }
            }
        }
        .padding(12).frame(minWidth: 460, minHeight: 124).background(Color.ink.opacity(0.94)).glass(model.speaking)
    }
}

struct DiagnosticsView: View {
    @EnvironmentObject var model: AppModel

    /// Every fifth model input frame, side by side.
    private var sheet: CGImage? {
        let bytes = model.lastClip, side = 96, one = side * side
        let count = bytes.count / one
        guard count > 0 else { return nil }
        let picks = Array(stride(from: 0, to: count, by: max(1, count / 24))).prefix(24)
        let cols = 12, rows = (picks.count + cols - 1) / cols, width = cols * side
        var out = [UInt8](repeating: 0, count: width * rows * side)
        let src = [UInt8](bytes)
        for (k, f) in picks.enumerated() {
            let ox = (k % cols) * side, oy = (k / cols) * side
            for y in 0..<side {
                for x in 0..<side { out[(oy + y) * width + ox + x] = src[f * one + y * side + x] }
            }
        }
        return grayImage(Data(out), width: width, height: rows * side)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    Tag("DIAGNOSTICS", .cyan1)
                    Spacer()
                    Button("Open engine log") { NSWorkspace.shared.open(Paths.log) }.buttonStyle(TechButton())
                    Button("Close") { withAnimation { model.diagnostics = false } }.buttonStyle(TechButton())
                }
                Tag("MODEL INPUT: MOUTH FRAMES FROM THE LAST SENTENCE")
                if let s = sheet { Image(decorative: s, scale: 1).resizable().aspectRatio(contentMode: .fit) }
                else { Text("Mouth a sentence to see what the model sees.").font(.inter(13)).foregroundStyle(Color.muted) }
                if let f = model.lastFinal {
                    Tag("CANDIDATES AND SCORES")
                    ForEach(Array(f.nbest.enumerated()), id: \.offset) { i, n in
                        HStack(alignment: .firstTextBaseline) {
                            Text(String(format: "%8.2f", n.score)).foregroundStyle(Color.muted)
                            Text(n.text).foregroundStyle(i == 0 ? Color.white : Color.muted)
                        }.font(.mono(11)).textSelection(.enabled)
                    }
                    Tag("TIMING")
                    Text(String(format: "%d frames, %.1f s of video   encoder %.0f ms   search %.0f ms   correction %.0f ms   total %.0f ms   live guess %.0f ms",
                                f.frames, f.duration, f.encode_ms, f.search_ms, f.correct_ms, f.total_ms, model.partialMS))
                        .font(.mono(11)).foregroundStyle(.white)
                }
                if let m = model.metrics {
                    Text(String(format: "face tracking %.1f ms   engine peak memory %.0f MB   GPU memory %.0f MB   queue %d",
                                m.vision_ms, m.peak_mb, m.gpu_mb, m.queue)).font(.mono(11)).foregroundStyle(Color.muted)
                }
                if let r = model.ready {
                    Text("\(r.model), \(r.parameters.formatted()) parameters, \(r.device)").font(.mono(11)).foregroundStyle(Color.muted)
                }
            }.padding(18)
        }
        .frame(maxWidth: 860, maxHeight: 620).background(Color.ink.opacity(0.95)).glass(true)
    }
}
