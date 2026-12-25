import Foundation

/// Messages exchanged with the local Python engine over a private pipe.
/// Layout: UInt32 header length, UInt32 payload length (little endian), JSON header, raw payload.
enum Wire {
    static func encode(_ header: [String: Any], payload: Data = Data()) -> Data {
        let body = (try? JSONSerialization.data(withJSONObject: header)) ?? Data("{}".utf8)
        var out = Data(capacity: 8 + body.count + payload.count)
        for n in [body.count, payload.count] {
            var v = UInt32(n).littleEndian
            withUnsafeBytes(of: &v) { out.append(contentsOf: $0) }
        }
        out.append(body)
        out.append(payload)
        return out
    }

    static func lengths(_ head: [UInt8]) -> (header: Int, payload: Int) {
        func u32(_ i: Int) -> Int {
            Int(head[i]) | Int(head[i + 1]) << 8 | Int(head[i + 2]) << 16 | Int(head[i + 3]) << 24
        }
        return (u32(0), u32(4))
    }
}

struct TrackMessage: Decodable {
    var id: Int
    var t: Double
    var face: Bool
    var ms: Double
    var points: Int?
    var openness: Double?
    var width: Double?
    var jaw: Double?
    var motion: Double?
    var threshold: Double?
    var speaking: Bool?
    var yaw: Double?
    var pitch: Double?
    var roll: Double?
    var light: Double?
    var luma: Double?
    var iod: Double?
}

struct StageMessage: Decodable {
    var name: String
    var state: String
    var detail: String
    var ms: Double
}

struct WordGuess: Decodable, Equatable {
    var w: String
    var c: Double
    var alts: [String]?
}

struct PartialMessage: Decodable {
    var seg: Int
    var ms: Double
    var words: [WordGuess]
}

struct NBest: Decodable, Equatable {
    var text: String
    var score: Double
}

struct FinalMessage: Decodable {
    var seg: Int
    var raw: String
    var end: String
    var corrected: Bool
    var confidence: Double
    var frames: Int
    var duration: Double
    var encode_ms: Double
    var search_ms: Double
    var correct_ms: Double
    var total_ms: Double
    var words: [WordGuess]
    var nbest: [NBest]
}

struct SpeechMessage: Decodable {
    var seg: Int
    var state: String
    var reason: String?
}

struct MetricsMessage: Decodable {
    var vision_ms: Double
    var peak_mb: Double
    var gpu_mb: Double
    var queue: Int
}

struct LipProfile: Decodable {
    var words_per_second: Double?
    var mouth_open_mean: Double?
    var mouth_open_max: Double?
    var mouth_width: Double?
    var speaking_motion: Double?
    var rest_motion: Double?
    var threshold: Double?
}

struct TrainingReport: Decodable {
    var kept: Bool
    var train_clips: Int
    var held_out_clips: Int
    var held_out_words: Int
    var wer_pretrained: Double
    var wer_previous: Double?
    var wer_new: Double?
    var epochs: Int
    var seconds: Double
}

/// Fields shared by every message that reports the state of the personal model.
struct StatusMessage: Decodable {
    var clips: Int?
    var held_out: Int?
    var profile: LipProfile?
    var report: TrainingReport?
}

struct ReadyMessage: Decodable {
    var device: String
    var model: String
    var parameters: Int
    var personal: Bool
}

struct TakeMessage: Decodable {
    var ok: Bool
    var problem: String?
    var light: Double?
}

struct TakeReadMessage: Decodable {
    var text: String
    var read: String
    var errors: Int
    var words: Int
}

struct RestMessage: Decodable {
    var ok: Bool
}

struct TrainingMessage: Decodable {
    var phase: String
    var step: Int
    var total: Int
}

struct TrainedMessage: Decodable {
    var ok: Bool
    var message: String?
    var result: TrainingReport?
}

struct CorrectedMessage: Decodable {
    var seg: Int
    var saved: Bool
}

struct OllamaMessage: Decodable {
    var models: [String]
}

struct ErrorMessage: Decodable {
    var message: String
    var fatal: Bool?
}

struct SkippedMessage: Decodable {
    var id: Int
}

enum EngineEvent {
    case track(TrackMessage, Data)
    case skipped(Int)
    case stage(StageMessage)
    case ready(ReadyMessage, StatusMessage)
    case speech(SpeechMessage)
    case partial(PartialMessage)
    case final(FinalMessage, Data)
    case metrics(MetricsMessage)
    case take(TakeMessage, StatusMessage)
    case takeRead(TakeReadMessage)
    case rest(RestMessage)
    case training(TrainingMessage)
    case trained(TrainedMessage, StatusMessage)
    case corrected(CorrectedMessage, StatusMessage)
    case forgotten(StatusMessage)
    case ollama([String])
    case error(ErrorMessage)
    case exited(Int32)

    private struct Kind: Decodable { var type: String }

    static func parse(_ header: Data, _ payload: Data) throws -> EngineEvent? {
        let d = JSONDecoder()
        func get<T: Decodable>(_ type: T.Type) throws -> T { try d.decode(type, from: header) }
        switch try get(Kind.self).type {
        case "track": return .track(try get(TrackMessage.self), payload)
        case "skipped": return .skipped(try get(SkippedMessage.self).id)
        case "stage": return .stage(try get(StageMessage.self))
        case "ready": return .ready(try get(ReadyMessage.self), try get(StatusMessage.self))
        case "speech": return .speech(try get(SpeechMessage.self))
        case "partial": return .partial(try get(PartialMessage.self))
        case "final": return .final(try get(FinalMessage.self), payload)
        case "metrics": return .metrics(try get(MetricsMessage.self))
        case "take": return .take(try get(TakeMessage.self), try get(StatusMessage.self))
        case "take_read": return .takeRead(try get(TakeReadMessage.self))
        case "rest": return .rest(try get(RestMessage.self))
        case "training": return .training(try get(TrainingMessage.self))
        case "trained": return .trained(try get(TrainedMessage.self), try get(StatusMessage.self))
        case "corrected": return .corrected(try get(CorrectedMessage.self), try get(StatusMessage.self))
        case "forgotten": return .forgotten(try get(StatusMessage.self))
        case "ollama": return .ollama(try get(OllamaMessage.self).models)
        case "error": return .error(try get(ErrorMessage.self))
        default: return nil
        }
    }
}
