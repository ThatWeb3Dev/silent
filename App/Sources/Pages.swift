import AVFoundation
import SwiftUI

struct HistoryView: View {
    @EnvironmentObject var model: AppModel
    @Local var query = ""
    @Local var sessions: [Session] = []
    @Local var chosen: Session? = nil
    @Local var sentences: [Sentence] = []
    @Local var confirmAll = false

    private var text: String { sentences.map(\.text).joined(separator: "\n") }

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            VStack(alignment: .leading, spacing: 12) {
                TextField("Search what you said", text: $query).textFieldStyle(.plain).font(.inter(14))
                    .padding(9).overlay(Rectangle().strokeBorder(Color.hair))
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        ForEach(sessions) { s in
                            Button { open(s) } label: {
                                VStack(alignment: .leading, spacing: 4) {
                                    Tag(s.started.formatted(date: .abbreviated, time: .shortened), .muted)
                                    Text(s.preview).font(.inter(14)).foregroundStyle(.white).lineLimit(1)
                                    Tag("\(s.sentences) SENTENCES")
                                }
                                .padding(10).frame(maxWidth: .infinity, alignment: .leading)
                                .background(Color.cyan1.opacity(chosen?.id == s.id ? 0.1 : 0)).contentShape(Rectangle())
                            }.buttonStyle(.plain)
                            Rectangle().fill(Color.hair).frame(height: 0.5)
                        }
                    }
                }
                if !sessions.isEmpty {
                    Button("Delete all history") { confirmAll = true }.buttonStyle(TechButton())
                }
            }.padding(14).frame(width: 320).frame(maxHeight: .infinity).glass()

            VStack(alignment: .leading, spacing: 12) {
                if let c = chosen {
                    HStack(spacing: 8) {
                        Tag(c.started.formatted(date: .complete, time: .shortened), .cyan1)
                        Spacer()
                        Button("Copy") { model.copy(text) }
                        Button("Export") { model.export(text, name: "SILENT session") }
                        Button("Speak") { model.voice.speak(text, voice: model.voiceID) }
                        Button("Delete") { model.history?.delete(session: c.id); chosen = nil; load() }
                    }.buttonStyle(TechButton())
                    ScrollView {
                        VStack(alignment: .leading, spacing: 14) {
                            ForEach(sentences) { s in
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(s.text).font(.light(20)).foregroundStyle(.white).textSelection(.enabled)
                                    Tag(s.time.formatted(date: .omitted, time: .standard)
                                        + (s.corrected ? "  CORRECTED BY YOU" : "  \(Int(s.confidence * 100))% CONFIDENCE"))
                                }
                            }
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }
                } else {
                    Text(sessions.isEmpty ? "Nothing saved yet. Sentences you mouth are kept here, on this Mac only."
                                          : "Pick a session.").font(.light(20)).foregroundStyle(Color.faint)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }.padding(16).frame(maxWidth: .infinity, maxHeight: .infinity).glass()
        }
        .padding(.horizontal, 22).padding(.bottom, 18)
        .onAppear(perform: load)
        .onChange(of: query) { load() }
        .confirmationDialog("Delete every saved session?", isPresented: $confirmAll) {
            Button("Delete all", role: .destructive) { model.history?.deleteAll(); model.clear(); chosen = nil; load() }
        } message: { Text("This cannot be undone.") }
    }

    private func load() { sessions = model.history?.sessions(matching: query) ?? [] }
    private func open(_ s: Session) {
        chosen = s
        sentences = model.history?.sentences(in: s.id) ?? []
    }
}

struct CalibrationView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            ZStack {
                CameraView(renderer: model.renderer, mode: .mono)
                FaceOverlay(track: model.track, mode: .camera)
            }
            .clipped()
            .overlay(alignment: .bottomTrailing) { LipViewport(track: model.track, side: 120).padding(10) }
            .glass(model.calibration.recording)
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    switch model.calibration.stage {
                    case 0: intro
                    case 1: rest
                    default: sentencesStage
                    }
                    if let p = model.calibration.problem { Text(p).font(.inter(14)).foregroundStyle(Color.warn) }
                    training
                }.frame(maxWidth: .infinity, alignment: .leading).padding(20)
            }
            .frame(width: 440).glass()
        }
        .padding(.horizontal, 22).padding(.bottom, 18)
        .onDisappear { model.cancelTake() }
    }

    private func para(_ s: String) -> some View {
        Text(s).font(.inter(14)).lineSpacing(4).foregroundStyle(Color.muted).fixedSize(horizontal: false, vertical: true)
    }

    private var intro: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Teach it your lips").font(.light(30)).foregroundStyle(.white)
            para("The model learned from people talking out loud on stage. Silent mouthing looks different, so before calibration it will often be wrong. You will mouth \(Prompts.core) sentences, and the model will train on them here on your Mac.")
            para("More clips help. Around 100 is a good target, and you can add some each day.")
            TextField("Your first name, for the first sentence", text: Binding(get: { model.userName }, set: { model.userName = $0 }))
                .textFieldStyle(.plain).font(.inter(15)).padding(9).overlay(Rectangle().strokeBorder(Color.hair))
            Toggle(isOn: Binding(get: { model.learning }, set: { model.learning = $0; model.sendConfig() })) {
                Text("Keep my mouth clips on this Mac for training").font(.inter(14)).foregroundStyle(.white)
            }.toggleStyle(.switch)
            para("Clips are small grayscale crops of your mouth, never your whole face. They are not uploaded, and you can delete them at any time. Without this, calibration only tunes when speech starts and stops.")
            Button("Begin") {
                model.sendConfig()
                if !model.running { model.start() }
                model.calibration.stage = 1
            }.buttonStyle(TechButton(primary: true)).disabled(model.ready == nil)
            if model.ready == nil { para("The model is still loading.") }
        }
    }

    private var rest: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Rest your lips").font(.light(30)).foregroundStyle(.white)
            para("Look at the camera with your mouth relaxed for three seconds. This measures your lips at rest.")
            Button(model.calibration.resting ? "Hold still..." : "Measure") { model.beginRest() }
                .buttonStyle(TechButton(primary: true)).disabled(model.calibration.resting || !model.track.hasFace)
        }
    }

    private var sentencesStage: some View {
        let c = model.calibration
        return VStack(alignment: .leading, spacing: 14) {
            Tag("SENTENCE \(c.index + 1)" + (c.index < Prompts.core ? " OF \(Prompts.core)" : "  EXTRA PRACTICE"), .cyan1)
            Text(c.prompt(model.userName)).font(.light(28)).foregroundStyle(.white).fixedSize(horizontal: false, vertical: true)
            para(c.recording ? "Mouth the sentence without a sound, then press Space."
                             : "Press Space, mouth the sentence without a sound at your normal pace, then press Space again.")
            HStack(spacing: 8) {
                Button(c.recording ? "Done" : c.waiting ? "Checking..." : "Start") { model.toggleTake() }
                    .buttonStyle(TechButton(primary: true)).keyboardShortcut(.space, modifiers: []).disabled(c.waiting)
                Button("Skip") { model.cancelTake(); model.calibration.index += 1 }.buttonStyle(TechButton()).disabled(c.waiting)
            }
            if let r = c.reads.last {
                Tag("WHAT THE MODEL READ")
                Text(r.read.isEmpty ? "Nothing" : r.read).font(.inter(15)).foregroundStyle(.white)
                let errors = c.reads.reduce(0) { $0 + $1.errors }, words = c.reads.reduce(0) { $0 + $1.words }
                para("\(errors) word errors in \(words) words this session.")
            }
        }
    }

    private func percent(_ x: Double?) -> String { x.map { "\(Int(($0 * 100).rounded()))%" } ?? "not measured" }

    @ViewBuilder
    private var training: some View {
        Rectangle().fill(Color.hair).frame(height: 0.5)
        Tag("YOUR MODEL", .cyan1)
        para("\(model.clips) clips saved, \(model.heldOut) of them held out to test accuracy.")
        if let p = model.profile, let speed = p.words_per_second {
            para(String(format: "You mouth about %.1f words a second. Your mouth opens to %.0f%% of its width at most, %.0f%% on average.",
                        speed, (p.mouth_open_max ?? 0) * 100, (p.mouth_open_mean ?? 0) * 100))
        }
        if let t = model.calibration.training {
            let done = Double(t.step) / Double(max(1, t.total))
            Text(t.phase == "training" ? "Training: \(Int(done * 100))%" : t.phase == "baseline" ? "Measuring accuracy before training"
                 : "Measuring accuracy after training").font(.inter(14)).foregroundStyle(.white)
            ProgressView(value: t.phase == "training" ? done : nil).tint(.cyan1)
            para("Keep the lid open and the charger in. Lip reading pauses until this finishes.")
            Button("Cancel") { model.cancelTraining() }.buttonStyle(TechButton())
        } else {
            Button("Train my lips") { model.train() }.buttonStyle(TechButton(primary: true))
                .disabled(model.clips < 10 || model.ready == nil)
            if model.clips < 10 { para("Needs at least 10 saved clips.") }
        }
        if let o = model.calibration.outcome, !o.ok, let m = o.message {
            Text(m).font(.inter(14)).foregroundStyle(Color.warn)
        }
        if let r = model.calibration.outcome?.result ?? model.report {
            Text(r.kept ? "Your personal model is in use." : "This training did not read the test clips better, so it was discarded. Add more clips and try again.")
                .font(.inter(14)).foregroundStyle(r.kept ? Color.white : Color.warn).fixedSize(horizontal: false, vertical: true)
            para("Words read wrong on \(r.held_out_words) held-out words: \(percent(r.wer_pretrained)) before any training"
                 + (r.wer_previous.map { ", \(percent($0)) with your last model" } ?? "") + ", \(percent(r.wer_new)) now.")
            if r.held_out_words < 100 { para("That is a small test, so treat it as a rough guide.") }
        }
    }
}

struct SettingsView: View {
    @EnvironmentObject var model: AppModel
    @Local var confirmForget = false

    var body: some View {
        ScrollView {
            HStack(alignment: .top, spacing: 14) {
                VStack(spacing: 14) { reading; learning }
                VStack(spacing: 14) { KeySection(provider: .claude); KeySection(provider: .gemini); typing; speech }
            }.padding(.horizontal, 22).padding(.bottom, 18)
        }
        .onAppear { model.findOllama() }
        .onDisappear { model.sendConfig() }
        .confirmationDialog("Delete all calibration and training data?", isPresented: $confirmForget) {
            Button("Delete", role: .destructive) { model.forgetMe() }
        } message: { Text("This removes your mouth clips, lip profile and personal model. It cannot be undone.") }
    }

    private func bind<T>(_ key: ReferenceWritableKeyPath<AppModel, T>) -> Binding<T> {
        Binding(get: { model[keyPath: key] }, set: { model[keyPath: key] = $0 })
    }

    private var reading: some View {
        SettingsSection("READING") {
            Picker("Camera", selection: Binding(get: { model.cameraID }, set: { model.switchCamera($0) })) {
                Text("Built-in camera").tag("")
                ForEach(Camera.devices(), id: \.uniqueID) { Text($0.localizedName).tag($0.uniqueID) }
            }
            VStack(alignment: .leading) {
                Text("End a sentence after \(model.pause, specifier: "%.1f") seconds of still lips")
                Slider(value: bind(\.pause), in: 0.4...1.6, step: 0.1)
            }
            VStack(alignment: .leading) {
                Text("Names and words you use often")
                TextField("Names, places, project words", text: bind(\.vocabulary), axis: .vertical).lineLimit(2...5)
                Note("Separate with commas. The model leans towards these when the lips are unclear.")
            }
            Picker("Local AI correction", selection: bind(\.ollama)) {
                Text("Off").tag("")
                ForEach(model.ollamaModels, id: \.self) { Text($0).tag($0) }
                if !model.ollama.isEmpty, !model.ollamaModels.contains(model.ollama) { Text(model.ollama).tag(model.ollama) }
            }
            Note(model.ollamaModels.isEmpty
                 ? "Optional. Open Ollama with a model installed, then return here."
                 : "Uses Ollama on this Mac to fix look-alike words. Adds time to each sentence.")
        }
    }

    private var learning: some View {
        SettingsSection("LEARNING MODE") {
            Toggle("Save my corrections as training examples", isOn: Binding(
                get: { model.learning }, set: { model.learning = $0; model.sendConfig() })).toggleStyle(.switch)
            Note("Saves only the mouth crop and your corrected text, on this Mac. \(model.clips) clips saved so far.")
            Button("Delete calibration and training data") { confirmForget = true }.buttonStyle(TechButton())
                .disabled(model.ready == nil || model.calibration.training != nil)
        }
    }

    private var typing: some View {
        SettingsSection("SILENT TYPING") {
            Note("Click into any app, mouth a sentence, then press ⌥⌘Return or Insert. SILENT types the text and never presses Send for you.")
            HStack {
                Text(Typist.allowed ? "Accessibility access is on" : "Accessibility access is off")
                Spacer()
                if !Typist.allowed { Button("Allow") { Typist.askPermission() }.buttonStyle(TechButton(primary: true)) }
            }
            Note("⌥⌘S starts or pauses reading from any app.")
        }
    }

    private var speech: some View {
        SettingsSection("VOICE") {
            Picker("Speak with", selection: bind(\.voiceID)) {
                Text("Best installed English voice").tag("")
                ForEach(Voice.voices, id: \.identifier) { v in
                    Text("\(v.name) (\(v.language))\(v.quality == .default ? "" : ", enhanced")").tag(v.identifier)
                }
            }
            Button("Test voice") { model.voice.speak("This is how I will sound.", voice: model.voiceID) }.buttonStyle(TechButton())
            Note("For natural voices, add an Enhanced or Premium one in System Settings > Accessibility > Spoken Content.")
        }
    }
}

struct Note: View {
    let text: String
    init(_ text: String) { self.text = text }
    var body: some View {
        Text(text).font(.inter(12)).foregroundStyle(Color.muted).fixedSize(horizontal: false, vertical: true)
    }
}

struct SettingsSection<Content: View>: View {
    let title: String
    @ViewBuilder let content: () -> Content
    init(_ title: String, @ViewBuilder content: @escaping () -> Content) {
        self.title = title
        self.content = content
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Tag(title, .cyan1)
            content()
        }
        .font(.inter(14)).foregroundStyle(.white).tint(.cyan1)
        .padding(18).frame(maxWidth: .infinity, alignment: .leading).glass()
    }
}

struct KeySection: View {
    @EnvironmentObject var model: AppModel
    let provider: Provider
    @Local var entry = ""
    @Local var saved = false
    @Local var models: [String] = []
    @Local var status = ""

    private var chosen: Binding<String> {
        Binding(get: { provider == .claude ? model.claudeModel : model.geminiModel },
                set: { if provider == .claude { model.claudeModel = $0 } else { model.geminiModel = $0 } })
    }

    var body: some View {
        SettingsSection(provider.rawValue.uppercased()) {
            HStack {
                SecureField(saved ? "Key saved in Keychain" : "Paste your API key", text: $entry).textFieldStyle(.plain)
                    .padding(8).overlay(Rectangle().strokeBorder(Color.hair))
                Button("Save") {
                    let key = entry.trimmingCharacters(in: .whitespacesAndNewlines)
                    saved = Keychain.set(provider.keyName, key)
                    status = saved ? "" : "Keychain refused the key."
                    entry = ""
                    if saved { check() }
                }.buttonStyle(TechButton(primary: true)).disabled(entry.isEmpty)
                if saved {
                    Button("Remove") { Keychain.set(provider.keyName, ""); saved = false; models = []; status = "" }
                        .buttonStyle(TechButton())
                }
            }
            if saved {
                Picker("Model", selection: chosen) {
                    if !models.contains(chosen.wrappedValue) { Text(chosen.wrappedValue).tag(chosen.wrappedValue) }
                    ForEach(models, id: \.self) { Text($0).tag($0) }
                }
            }
            HStack {
                Link("Get a key", destination: provider.keyPage).font(.inter(12))
                Spacer()
                if !status.isEmpty { Note(status) }
            }
        }
        .onAppear {
            saved = Keychain.get(provider.keyName) != nil
            if saved { check() }
        }
    }

    private func check() {
        guard let key = Keychain.get(provider.keyName) else { return }
        status = "Checking key..."
        Task {
            do {
                models = try await AssistantAPI.models(provider, key: key)
                status = "Key works."
            } catch { status = error.localizedDescription }
        }
    }
}
