import AppKit
import AVFoundation
import Carbon.HIToolbox
import Security

/// API keys live in the macOS Keychain, readable only on this Mac while it is unlocked.
enum Keychain {
    private static func query(_ name: String) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: "com.silent.app",
         kSecAttrAccount as String: name]
    }

    static func get(_ name: String) -> String? {
        var q = query(name)
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var out: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let d = out as? Data else { return nil }
        return String(data: d, encoding: .utf8)
    }

    @discardableResult
    static func set(_ name: String, _ value: String) -> Bool {
        SecItemDelete(query(name) as CFDictionary)
        if value.isEmpty { return true }
        var q = query(name)
        q[kSecValueData as String] = Data(value.utf8)
        q[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        return SecItemAdd(q as CFDictionary, nil) == errSecSuccess
    }
}

/// Types confirmed text into whichever app the user was last in.
@MainActor
final class Typist {
    private(set) var target: NSRunningApplication?

    init() {
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: .main) { [weak self] note in
                let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication
                MainActor.assumeIsolated {
                    if let app, app.processIdentifier != ProcessInfo.processInfo.processIdentifier { self?.target = app }
                }
        }
    }

    static var allowed: Bool { AXIsProcessTrusted() }

    static func askPermission() {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        _ = AXIsProcessTrustedWithOptions([key: true] as CFDictionary)
    }

    /// Returns a message if the text could not be typed.
    func insert(_ text: String) async -> String? {
        guard Self.allowed else {
            Self.askPermission()
            return "Allow SILENT under Privacy & Security > Accessibility, then try again."
        }
        guard let app = target, !app.isTerminated else {
            return "Click into the app you want to type in first, then come back."
        }
        if IsSecureEventInputEnabled() { return "macOS is blocking typing because a password field is active." }
        if !app.isActive {
            app.activate()
            try? await Task.sleep(nanoseconds: 300_000_000)
        }
        guard NSWorkspace.shared.frontmostApplication?.processIdentifier == app.processIdentifier else {
            return "\(app.localizedName ?? "That app") did not come to the front, so nothing was typed."
        }
        let source = CGEventSource(stateID: .combinedSessionState)
        // Whole characters, in short bursts: some apps drop long synthetic strings.
        var rest = Substring(text)
        while !rest.isEmpty {
            let piece = rest.prefix(12)
            rest = rest.dropFirst(12)
            let units = Array(piece.utf16)
            for down in [true, false] {
                guard let e = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: down) else { continue }
                e.flags = []
                e.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
                e.post(tap: .cghidEventTap)
            }
            try? await Task.sleep(nanoseconds: 12_000_000)
        }
        return nil
    }
}

/// System-wide shortcuts. These need no special permission.
@MainActor
final class HotKeys {
    static let shared = HotKeys()
    private var actions: [UInt32: () -> Void] = [:]
    private var installed = false

    func add(key: Int, modifiers: Int, _ action: @escaping () -> Void) {
        if !installed {
            installed = true
            var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
            InstallEventHandler(GetApplicationEventTarget(), { _, event, _ in
                var id = EventHotKeyID()
                GetEventParameter(event, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID),
                                  nil, MemoryLayout<EventHotKeyID>.size, nil, &id)
                let n = id.id
                DispatchQueue.main.async { HotKeys.shared.fire(n) }
                return noErr
            }, 1, &spec, nil, nil)
        }
        let n = UInt32(actions.count + 1)
        actions[n] = action
        var ref: EventHotKeyRef?
        RegisterEventHotKey(UInt32(key), UInt32(modifiers), EventHotKeyID(signature: 0x534C_4E54, id: n),
                            GetApplicationEventTarget(), 0, &ref)
    }

    private func fire(_ n: UInt32) { actions[n]?() }
}

/// macOS text to speech, for output only.
@MainActor
final class Voice {
    private let synth = AVSpeechSynthesizer()

    static var voices: [AVSpeechSynthesisVoice] {
        AVSpeechSynthesisVoice.speechVoices().filter { $0.language.hasPrefix("en") }
            .sorted { ($0.quality.rawValue, $1.name) > ($1.quality.rawValue, $0.name) }
    }

    func speak(_ text: String, voice: String) {
        synth.stopSpeaking(at: .immediate)
        let u = AVSpeechUtterance(string: text)
        u.voice = AVSpeechSynthesisVoice(identifier: voice) ?? Self.voices.first
        synth.speak(u)
    }
}
