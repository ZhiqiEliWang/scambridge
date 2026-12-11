// Minimal RFC 4180 CSV: write rows (quoting as needed) and read a file back to find finished message ids.
import Foundation

enum CSV {
    static func field(_ s: String, forceQuote: Bool = false) -> String {
        if forceQuote || s.contains(",") || s.contains("\"") || s.contains("\n") || s.contains("\r") {
            return "\"" + s.replacingOccurrences(of: "\"", with: "\"\"") + "\""
        }
        return s
    }

    static func parse(_ text: String) -> [[String]] {
        var rows: [[String]] = []
        var row: [String] = []
        var cur = ""
        var inQuotes = false
        var it = Array(text.unicodeScalars)[...]
        while let c = it.popFirst() {
            if inQuotes {
                if c == "\"" {
                    if it.first == "\"" { cur.unicodeScalars.append("\""); it = it.dropFirst() } else { inQuotes = false }
                } else {
                    cur.unicodeScalars.append(c)
                }
            } else if c == "\"" {
                inQuotes = true
            } else if c == "," {
                row.append(cur); cur = ""
            } else if c == "\n" || c == "\r" {
                if c == "\r", it.first == "\n" { it = it.dropFirst() }
                row.append(cur); cur = ""
                rows.append(row); row = []
            } else {
                cur.unicodeScalars.append(c)
            }
        }
        if !cur.isEmpty || !row.isEmpty { row.append(cur); rows.append(row) }
        return rows
    }

    /// Rows of an existing CSV as [column: value] dictionaries (empty if the file does not exist).
    static func readDicts(_ url: URL) -> [[String: String]] {
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return [] }
        let rows = parse(text)
        guard let header = rows.first else { return [] }
        return rows.dropFirst().filter { $0.count == header.count }.map { Dictionary(uniqueKeysWithValues: zip(header, $0)) }
    }
}

/// Appends rows and flushes after each one, so a crash or jetsam kill loses at most the message in flight.
final class CSVAppender {
    private let handle: FileHandle
    let url: URL

    init(url: URL, header: [String]) throws {
        self.url = url
        let fm = FileManager.default
        let line = header.joined(separator: ",")
        if !fm.fileExists(atPath: url.path) {
            try (line + "\n").write(to: url, atomically: true, encoding: .utf8)
        } else if let text = try? String(contentsOf: url, encoding: .utf8),
                  let first = text.split(separator: "\n", maxSplits: 1).first, String(first) != line {
            // Never append rows with a different column layout to an existing file.
            throw BenchError.badInput("\(url.lastPathComponent) has a different header; use a new run tag")
        }
        handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
    }

    func append(_ fields: [String]) throws {
        try handle.write(contentsOf: Data((fields.joined(separator: ",") + "\n").utf8))
        try handle.synchronize()
    }

    deinit { try? handle.close() }
}
