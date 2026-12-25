import SwiftUI

@main
struct SilentApp: App {
    @NSApplicationDelegateAdaptor(Delegate.self) private var delegate
    @StateObject private var model = AppModel()

    init() { Font.registerBundled() }

    var body: some Scene {
        Window("SILENT", id: "main") {
            RootView().environmentObject(model)
                .frame(minWidth: 1080, minHeight: 700)
                .preferredColorScheme(.dark)
                .onAppear {
                    delegate.model = model
                    model.boot()
                }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1440, height: 900)
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandMenu("Reading") {
                Button(model.running ? "Pause" : "Start") { model.toggle() }.keyboardShortcut("p")
                Button("Copy Transcript") { model.copy() }.keyboardShortcut("c", modifiers: [.command, .shift])
                Button("Speak Transcript") { model.speak() }.keyboardShortcut("s", modifiers: [.command, .shift])
                Divider()
                Button("Focus Mode") { model.focus.toggle() }.keyboardShortcut("f", modifiers: [.command, .shift])
                Button("Invisible Mode") { model.hiddenPreview.toggle() }.keyboardShortcut("i", modifiers: [.command, .shift])
                Button("Floating Window") { model.toggleFloating() }.keyboardShortcut("l", modifiers: [.command, .shift])
                Button("Diagnostics") { model.diagnostics.toggle() }.keyboardShortcut("d", modifiers: [.command, .shift])
            }
        }
    }
}

@MainActor
final class Delegate: NSObject, NSApplicationDelegate {
    var model: AppModel?

    func applicationDidFinishLaunching(_ n: Notification) {
        NSApp.activate()
        DispatchQueue.main.async {
            guard let w = NSApp.windows.first(where: { !($0 is NSPanel) }) else { return }
            w.backgroundColor = NSColor(red: 3 / 255, green: 4 / 255, blue: 5 / 255, alpha: 1)
            if !w.styleMask.contains(.fullScreen) { w.toggleFullScreen(nil) }
        }
    }

    /// Closing the window quits, so the camera can never be left on unseen.
    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { model?.floatingOpen != true }
    func applicationWillTerminate(_ n: Notification) { model?.shutdown() }
}

struct RootView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        ZStack {
            Backdrop()
            if model.booting {
                BootView().transition(.opacity.combined(with: .scale(scale: 1.04)))
            } else {
                VStack(spacing: 14) {
                    TopBar()
                    switch model.tab {
                    case .live: LiveView()
                    case .history: HistoryView()
                    case .calibration: CalibrationView()
                    case .settings: SettingsView()
                    }
                }
                .transition(.opacity)
                if model.diagnostics { DiagnosticsView().padding(40).transition(.opacity) }
                if model.focus { FocusView().transition(.opacity) }
            }
            if let n = model.notice {
                Text(n).font(.inter(14)).foregroundStyle(.white).padding(.horizontal, 18).padding(.vertical, 11)
                    .background(Color.ink.opacity(0.95)).glass(true)
                    .frame(maxHeight: .infinity, alignment: .top).padding(.top, 74)
                    .transition(.move(edge: .top).combined(with: .opacity))
            }
            if let f = model.fatal, !model.booting { FatalView(message: f) }
        }
        .animation(.easeInOut(duration: 0.25), value: model.tab)
    }
}

struct FatalView: View {
    @EnvironmentObject var model: AppModel
    let message: String
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Tag("STOPPED", .warn)
            Text(message).font(.inter(15)).foregroundStyle(.white).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            HStack {
                Button("Camera settings") {
                    NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera")!)
                }
                Button("Close") { model.fatal = nil }
            }.buttonStyle(TechButton())
        }.padding(22).frame(width: 460).background(Color.ink.opacity(0.97)).glass(true)
    }
}

struct TopBar: View {
    @EnvironmentObject var model: AppModel
    private var online: Bool { model.ready != nil && model.fatal == nil }

    var body: some View {
        ZStack {
            HStack(spacing: 30) {
                ForEach(Tab.allCases, id: \.self) { t in
                    Button { model.tab = t } label: {
                        VStack(spacing: 6) {
                            Text(t.rawValue).font(.mono(11)).tracking(2)
                                .foregroundStyle(model.tab == t ? Color.white : Color.muted)
                            Rectangle().fill(model.tab == t ? Color.cyan1 : .clear).frame(width: 18, height: 1)
                        }.padding(.vertical, 6).contentShape(Rectangle())
                    }.buttonStyle(.plain)
                }
            }
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("SILENT.").font(.system(size: 19, weight: .semibold)).tracking(3).foregroundStyle(.white)
                    Text("Visual Speech Intelligence").font(.inter(11)).foregroundStyle(Color.muted)
                }
                Spacer()
                VStack(alignment: .trailing, spacing: 3) {
                    HStack(spacing: 8) {
                        Circle().fill(online ? Color.cyan1 : Color.warn).frame(width: 7, height: 7)
                            .shadow(color: online ? .cyan1 : .warn, radius: 6)
                        Tag(online ? "SYSTEM ONLINE" : model.fatal == nil ? "MODEL LOADING" : "SYSTEM STOPPED", .white)
                    }
                    Tag(model.cameraState == .live ? "CAMERA LIVE  ·  PROCESSED ON THIS MAC" : "CAMERA OFF  ·  PROCESSED ON THIS MAC")
                }
            }
        }
        .padding(.horizontal, 22).padding(.top, 34)
    }
}

/// Launch sequence. Each line advances only when the engine or camera reports that event.
struct BootView: View {
    @EnvironmentObject var model: AppModel
    @Local var spread = false
    private var done: Double { Double(model.steps.filter { $0.state == .done }.count) / Double(model.steps.count) }

    var body: some View {
        VStack(spacing: 0) {
            Spacer()
            HStack(spacing: spread ? 34 : 8) {
                ForEach(Array("SILENT".enumerated()), id: \.offset) { _, c in
                    Text(String(c)).font(.custom("Inter-Thin", fixedSize: 78)).foregroundStyle(.white)
                }
            }
            .opacity(spread ? 1 : 0).blur(radius: spread ? 0 : 12)
            .accessibilityElement(children: .ignore).accessibilityLabel("SILENT")
            Text("VISUAL SPEECH INTELLIGENCE").font(.mono(12)).tracking(6).foregroundStyle(Color.cyan1.opacity(0.85))
                .padding(.top, 14).opacity(spread ? 1 : 0)
            Text("Speak without making a sound.").font(.inter(14)).foregroundStyle(Color.muted).padding(.top, 10)
                .opacity(spread ? 1 : 0)
            VStack(alignment: .leading, spacing: 9) {
                ForEach(model.steps.filter { $0.state != .waiting }) { s in
                    HStack(spacing: 12) {
                        Rectangle().fill(s.state == .done ? Color.cyan1 : s.state == .failed ? Color.warn : Color.faint)
                            .frame(width: 5, height: 5)
                        Text(s.title).foregroundStyle(s.state == .done ? Color.white : Color.muted)
                        Spacer()
                        Text(s.detail).foregroundStyle(s.state == .failed ? Color.warn : Color.faint).lineLimit(1)
                    }.font(.mono(12)).transition(.opacity.combined(with: .offset(y: 8)))
                }
            }
            .frame(width: 620, height: 150, alignment: .top).padding(.top, 58)
            .animation(.easeOut(duration: 0.35), value: model.steps.map(\.state))
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    Rectangle().fill(Color.white.opacity(0.08))
                    Rectangle().fill(Color.cyan1).frame(width: g.size.width * done).shadow(color: .cyan1, radius: 6)
                }
            }
            .frame(width: 620, height: 1).padding(.top, 14).animation(.easeInOut(duration: 0.5), value: done)
            Spacer()
            if let f = model.fatal {
                VStack(spacing: 12) {
                    Text(f).font(.inter(14)).foregroundStyle(Color.warn).multilineTextAlignment(.center)
                        .frame(maxWidth: 620).textSelection(.enabled)
                    Button("Quit") { NSApp.terminate(nil) }.buttonStyle(TechButton())
                }.padding(.bottom, 50)
            } else {
                Button("Skip") { model.enter() }.buttonStyle(TechButton()).padding(.bottom, 50)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .onAppear { withAnimation(.easeOut(duration: 1.6)) { spread = true } }
    }
}
