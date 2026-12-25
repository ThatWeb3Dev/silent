import Foundation
#if canImport(SQLite3)
import SQLite3
#else
import CSQLite
#endif

struct Session: Identifiable, Equatable {
    var id: Int64
    var started: Date
    var sentences: Int
    var preview: String
}

struct Sentence: Identifiable, Equatable {
    var id: Int64
    var time: Date
    var text: String
    var raw: String
    var confidence: Double
    var corrected: Bool
}

/// Local transcript history in SQLite. Text only: no video and no mouth clips.
final class HistoryStore {
    private var db: OpaquePointer?
    private let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    init?(path: String) {
        guard sqlite3_open(path, &db) == SQLITE_OK else {
            sqlite3_close(db)
            return nil
        }
        run("PRAGMA foreign_keys = ON")
        run("PRAGMA secure_delete = ON")
        run("CREATE TABLE IF NOT EXISTS session (id INTEGER PRIMARY KEY, started REAL NOT NULL)")
        run("""
            CREATE TABLE IF NOT EXISTS sentence (
              id INTEGER PRIMARY KEY, session INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
              time REAL NOT NULL, text TEXT NOT NULL, raw TEXT NOT NULL,
              confidence REAL NOT NULL, corrected INTEGER NOT NULL DEFAULT 0)
            """)
        run("CREATE INDEX IF NOT EXISTS sentence_session ON sentence(session)")
    }

    deinit { sqlite3_close(db) }

    @discardableResult
    private func run(_ sql: String, _ args: [Any] = [], row: ((OpaquePointer) -> Void)? = nil) -> Bool {
        var st: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &st, nil) == SQLITE_OK, let st else { return false }
        defer { sqlite3_finalize(st) }
        for (i, a) in args.enumerated() {
            let n = Int32(i + 1)
            switch a {
            case let v as Int64: sqlite3_bind_int64(st, n, v)
            case let v as Int: sqlite3_bind_int64(st, n, Int64(v))
            case let v as Double: sqlite3_bind_double(st, n, v)
            case let v as String: sqlite3_bind_text(st, n, v, -1, transient)
            default: sqlite3_bind_null(st, n)
            }
        }
        while true {
            switch sqlite3_step(st) {
            case SQLITE_ROW: row?(st)
            case SQLITE_DONE: return true
            default: return false
            }
        }
    }

    private static func text(_ st: OpaquePointer, _ i: Int32) -> String {
        sqlite3_column_text(st, i).map { String(cString: $0) } ?? ""
    }

    func newSession() -> Int64 {
        run("INSERT INTO session(started) VALUES (?)", [Date().timeIntervalSince1970])
        return sqlite3_last_insert_rowid(db)
    }

    func add(session: Int64, text: String, raw: String, confidence: Double) -> Int64 {
        run("INSERT INTO sentence(session, time, text, raw, confidence) VALUES (?,?,?,?,?)",
            [session, Date().timeIntervalSince1970, text, raw, confidence])
        return sqlite3_last_insert_rowid(db)
    }

    func correct(_ id: Int64, text: String) {
        run("UPDATE sentence SET text = ?, corrected = 1 WHERE id = ?", [text, id])
    }

    /// Sessions with at least one sentence, newest first. An empty query matches everything.
    func sessions(matching query: String = "") -> [Session] {
        let escaped = query.replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "%", with: "\\%").replacingOccurrences(of: "_", with: "\\_")
        var out: [Session] = []
        run("""
            SELECT s.id, s.started, COUNT(t.id),
                   (SELECT text FROM sentence WHERE session = s.id ORDER BY id LIMIT 1)
            FROM session s JOIN sentence t ON t.session = s.id
            WHERE s.id IN (SELECT session FROM sentence WHERE text LIKE ? ESCAPE '\\')
            GROUP BY s.id ORDER BY s.started DESC
            """, ["%\(escaped)%"]) { st in
            out.append(Session(id: sqlite3_column_int64(st, 0),
                               started: Date(timeIntervalSince1970: sqlite3_column_double(st, 1)),
                               sentences: Int(sqlite3_column_int64(st, 2)), preview: Self.text(st, 3)))
        }
        return out
    }

    func sentences(in session: Int64) -> [Sentence] {
        var out: [Sentence] = []
        run("SELECT id, time, text, raw, confidence, corrected FROM sentence WHERE session = ? ORDER BY id",
            [session]) { st in
            out.append(Sentence(id: sqlite3_column_int64(st, 0),
                                time: Date(timeIntervalSince1970: sqlite3_column_double(st, 1)),
                                text: Self.text(st, 2), raw: Self.text(st, 3),
                                confidence: sqlite3_column_double(st, 4), corrected: sqlite3_column_int64(st, 5) != 0))
        }
        return out
    }

    func delete(session: Int64) { run("DELETE FROM session WHERE id = ?", [session]) }

    func deleteAll() {
        run("DELETE FROM session")
        run("VACUUM")
    }
}
