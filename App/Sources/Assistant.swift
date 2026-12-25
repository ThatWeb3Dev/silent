import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

enum Provider: String, CaseIterable, Identifiable {
    case claude = "Claude"
    case gemini = "Gemini"
    var id: String { rawValue }
    var keyName: String { self == .claude ? "anthropic-api-key" : "gemini-api-key" }
    var defaultModel: String { self == .claude ? "claude-sonnet-5-6" : "gemini-3.8-flash" }
    var keyPage: URL {
        URL(string: self == .claude ? "https://platform.claude.com/settings/keys"
                                    : "https://aistudio.google.com/apikey")!
    }
}

struct ChatTurn: Identifiable, Equatable {
    enum Role { case user, assistant }
    let id = UUID()
    var role: Role
    var text: String
}

struct AssistantError: LocalizedError {
    let text: String
    var errorDescription: String? { text }
}

/// Sends confirmed text, and nothing else, to the provider the user picked.
enum AssistantAPI {
    static let system = """
        The user writes by silent lip reading, so a word may be wrong where another word looks the same on the \
        lips. If a message seems odd, answer the most likely meaning and say in a few words how you read it. \
        Answer directly and keep it short unless asked for more.
        """

    static func request(_ provider: Provider, model: String, key: String, turns: [ChatTurn]) throws -> URLRequest {
        var r: URLRequest
        let body: [String: Any]
        switch provider {
        case .claude:
            r = URLRequest(url: URL(string: "https://api.anthropic.com/v1/messages")!)
            r.setValue(key, forHTTPHeaderField: "x-api-key")
            r.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
            body = ["model": model, "max_tokens": 2048, "stream": true, "system": system,
                    "messages": turns.map { ["role": $0.role == .user ? "user" : "assistant", "content": $0.text] }]
        case .gemini:
            let name = model.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? model
            guard let url = URL(string:
                "https://generativelanguage.googleapis.com/v1beta/models/\(name):streamGenerateContent?alt=sse")
            else { throw AssistantError(text: "That model name is not valid.") }
            r = URLRequest(url: url)
            r.setValue(key, forHTTPHeaderField: "x-goog-api-key")
            let contents: [[String: Any]] = turns.map {
                ["role": $0.role == .user ? "user" : "model", "parts": [["text": $0.text]]]
            }
            body = ["system_instruction": ["parts": [["text": system]]], "contents": contents]
        }
        r.httpMethod = "POST"
        r.timeoutInterval = 60
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        r.httpBody = try JSONSerialization.data(withJSONObject: body)
        return r
    }

    /// The new text in one server-sent event line, if it has any.
    static func delta(_ provider: Provider, line: String) throws -> String? {
        guard line.hasPrefix("data:") else { return nil }
        let raw = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
        guard let json = try? JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: Any] else { return nil }
        if let e = json["error"] as? [String: Any] {
            throw AssistantError(text: e["message"] as? String ?? "The AI service reported an error.")
        }
        switch provider {
        case .claude:
            return (json["delta"] as? [String: Any])?["text"] as? String
        case .gemini:
            let first = (json["candidates"] as? [[String: Any]])?.first
            let parts = (first?["content"] as? [String: Any])?["parts"] as? [[String: Any]]
            let text = (parts ?? []).filter { ($0["thought"] as? Bool) != true }
                .compactMap { $0["text"] as? String }.joined()
            return text.isEmpty ? nil : text
        }
    }

    static func explain(status: Int, body: String, provider: Provider) -> String {
        let json = try? JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any]
        let detail = (json?["error"] as? [String: Any])?["message"] as? String ?? ""
        switch status {
        case 401, 403: return "\(provider.rawValue) did not accept the API key. Check it in Settings. \(detail)"
        case 404: return "\(provider.rawValue) does not have that model. Pick another in Settings. \(detail)"
        case 429: return "\(provider.rawValue) says you have reached a usage limit. \(detail)"
        default: return "\(provider.rawValue) returned an error (\(status)). \(detail)"
        }
    }

    /// Model names the key can use, so the list never goes stale.
    static func models(_ provider: Provider, key: String) async throws -> [String] {
        var r: URLRequest
        if provider == .claude {
            r = URLRequest(url: URL(string: "https://api.anthropic.com/v1/models?limit=100")!)
            r.setValue(key, forHTTPHeaderField: "x-api-key")
            r.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
        } else {
            r = URLRequest(url: URL(string: "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200")!)
            r.setValue(key, forHTTPHeaderField: "x-goog-api-key")
        }
        let (data, response) = try await URLSession.shared.data(for: r)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 200 else {
            throw AssistantError(text: explain(status: status, body: String(decoding: data, as: UTF8.self), provider: provider))
        }
        return parseModels(provider, data)
    }

    static func parseModels(_ provider: Provider, _ data: Data) -> [String] {
        let json = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        if provider == .claude {
            return (json["data"] as? [[String: Any]] ?? []).compactMap { $0["id"] as? String }
        }
        return (json["models"] as? [[String: Any]] ?? []).compactMap { m -> String? in
            let methods = m["supportedGenerationMethods"] as? [String] ?? []
            guard methods.contains("generateContent"), let name = m["name"] as? String else { return nil }
            return name.replacingOccurrences(of: "models/", with: "")
        }
    }

    #if !canImport(FoundationNetworking)
    static func stream(_ provider: Provider, model: String, key: String, turns: [ChatTurn],
                       onText: @escaping @MainActor (String) -> Void) async throws {
        let r = try request(provider, model: model, key: key, turns: turns)
        let (bytes, response) = try await URLSession.shared.bytes(for: r)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        if status != 200 {
            var body = ""
            for try await line in bytes.lines { body += line + "\n" }
            throw AssistantError(text: explain(status: status, body: body, provider: provider))
        }
        for try await line in bytes.lines {
            if let text = try delta(provider, line: line) { await onText(text) }
        }
    }
    #endif
}
