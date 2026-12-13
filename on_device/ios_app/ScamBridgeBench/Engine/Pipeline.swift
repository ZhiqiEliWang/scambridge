// ScamBridge pipeline: detector (thinking trace + JSON answer under a lazy grammar), then explainer.
// Prompts, templates and sampling come from the bundle's prompts.json (on_device/bundle/prompts.json).
import Foundation
import llama

struct BenchPrompts: Codable {
    var detector_system: String
    var explainer_system: String
    var detector_template: String
    var explainer_template: String
    var sampling: Sampling
}

struct BenchMessage {
    var id: String        // the id exactly as written in messages_729.jsonl (e.g. "1176.0"), = Python str(float)
    var label: Int
    var message: String
    var expectedDetectorPromptTokens: Int
}

enum BundleIO {
    static func loadPrompts(_ url: URL) throws -> BenchPrompts {
        try JSONDecoder().decode(BenchPrompts.self, from: Data(contentsOf: url))
    }

    static func loadMessages(_ url: URL) throws -> [BenchMessage] {
        let text = try String(contentsOf: url, encoding: .utf8)
        // Keep the id's literal JSON text so it matches summarize_device.py's str(json id).
        let idRe = try NSRegularExpression(pattern: #""id"\s*:\s*([^,}\s]+)"#)
        var out: [BenchMessage] = []
        for line in text.split(separator: "\n", omittingEmptySubsequences: true) {
            let s = String(line)
            guard let obj = try JSONSerialization.jsonObject(with: Data(s.utf8)) as? [String: Any],
                  let m = idRe.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)),
                  let r = Range(m.range(at: 1), in: s) else { throw BenchError.badInput("messages line: \(s.prefix(80))") }
            var id = String(s[r])
            if id.hasPrefix("\"") { id = String(id.dropFirst().dropLast()) }
            out.append(BenchMessage(id: id, label: (obj["label"] as? NSNumber)?.intValue ?? -1,
                                    message: obj["message"] as? String ?? "",
                                    expectedDetectorPromptTokens: (obj["expected_detector_prompt_tokens"] as? NSNumber)?.intValue ?? -1))
        }
        return out
    }

    /// The committed grammar describes only the JSON answer. The lazy sampler feeds the grammar from the trigger token
    /// (`</think>`) on, so the root here is `</think>`, optional whitespace, then that JSON.
    static func detectorGrammar(_ url: URL) throws -> String {
        let raw = try String(contentsOf: url, encoding: .utf8)
        var lines: [String] = []
        for line in raw.split(separator: "\n", omittingEmptySubsequences: false) {
            if line.hasPrefix("root ::=") {
                lines.append("detector-answer ::=" + line.dropFirst("root ::=".count))
            } else {
                lines.append(String(line))
            }
        }
        lines.append(#"root ::= "</think>" space detector-answer"#)
        return lines.joined(separator: "\n") + "\n"
    }
}

/// Single-pass `{key}` substitution (substituted text is never rescanned, so a message containing `{NAME}` is safe).
func fillTemplate(_ template: String, _ values: [String: String]) -> String {
    var out = ""
    var i = template.startIndex
    while i < template.endIndex {
        if template[i] == "{", let close = template[i...].firstIndex(of: "}") {
            let key = String(template[template.index(after: i)..<close])
            if let v = values[key] {
                out += v
                i = template.index(after: close)
                continue
            }
        }
        out.append(template[i])
        i = template.index(after: i)
    }
    return out
}

struct DetectorResult: Codable {
    var promptTokens = 0
    var ttft = 0.0              // first attempt
    var outputTokens = 0        // summed over attempts
    var decodeTime = 0.0        // summed over attempts
    var decodeSteps = 0
    var total = 0.0             // wall clock, all attempts, incl. prompt building, tokenization, parsing
    var prediction = 0
    var parseOK = false
    var attempts = 0
    var raw = ""                // last attempt's full output: <think>...</think> + JSON
    var thinking = ""
    var answerJSON = ""
    var stops: [String] = []
    var grammarResamples = 0
    var grammarTriggered = false
    // Optional so detector results saved by an earlier build (the _pending.jsonl file) still decode.
    var decodeTokens: Int? = nil      // summed over attempts; nil = decodeSteps (no drafting)
    var promptReused: Int? = nil      // first attempt
    var drafted: Int? = nil
    var draftAccepted: Int? = nil

    var decodeTps: Double { decodeTime > 0 ? Double(decodeTokens ?? decodeSteps) / decodeTime : 0 }
}

struct ExplainerResult {
    var promptTokens = 0
    var ttft = 0.0
    var outputTokens = 0
    var decodeTime = 0.0
    var decodeSteps = 0
    var total = 0.0
    var text = ""
    var stop = ""
    var traceTrimmedChars = 0   // only if the explainer prompt had to be shortened to leave room for 512 new tokens
    var decodeTokens = 0
    var promptReused = 0
    var drafted = 0
    var draftAccepted = 0

    var decodeTps: Double { decodeTime > 0 ? Double(decodeTokens) / decodeTime : 0 }
}

enum ScamBridge {
    static let maxAttempts = 5   // the paper's evaluator: retry a parse failure up to 5 times, then default to benign

    static func detectorPrompt(_ p: BenchPrompts, _ message: String) -> String {
        fillTemplate(p.detector_template, ["system": p.detector_system, "message": message])
    }

    /// Split "<think>trace</think>answer" the way the server did (thinking and content, whitespace-trimmed).
    static func split(_ raw: String) -> (thinking: String, answer: String)? {
        guard let close = raw.range(of: "</think>") else { return nil }
        var head = raw[..<close.lowerBound]
        if let open = head.range(of: "<think>") { head = head[open.upperBound...] }
        let answer = raw[close.upperBound...]
        return (head.trimmingCharacters(in: .whitespacesAndNewlines), answer.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    static func parseAnswer(_ answer: String) -> Int? {
        guard let obj = try? JSONSerialization.jsonObject(with: Data(answer.utf8)) as? [String: Any],
              obj["features"] is [String: Any],
              let scam = obj["scam"] as? NSNumber else { return nil }
        let v = scam.intValue
        return (v == 0 || v == 1) && scam.doubleValue == Double(v) ? v : nil
    }

    static func runDetector(_ r: LlamaRunner, prompts: BenchPrompts, grammar: LazyGrammar?, message: String,
                            seed: UInt32) throws -> DetectorResult {
        var res = DetectorResult()
        let t0 = monoNow()
        let toks = r.tokenize(detectorPrompt(prompts, message))
        res.promptTokens = toks.count
        for attempt in 0..<maxAttempts {
            res.attempts = attempt + 1
            let g = try r.generate(prompt: toks, maxNew: prompts.sampling.max_new_tokens_detector,
                                   sampling: prompts.sampling, seed: seed &+ UInt32(attempt) &* 1_000_003, grammar: grammar)
            if attempt == 0 { res.ttft = g.ttft; res.promptReused = g.promptReused }
            res.outputTokens += g.outputTokens
            res.decodeTime += g.decodeTime
            res.decodeSteps += g.decodeSteps
            res.decodeTokens = (res.decodeTokens ?? 0) + g.decodeTokens
            res.drafted = (res.drafted ?? 0) + g.drafted
            res.draftAccepted = (res.draftAccepted ?? 0) + g.draftAccepted
            res.stops.append(g.stop)
            res.grammarResamples += g.grammarResamples
            res.grammarTriggered = g.grammarTriggered
            res.raw = g.text
            if let parts = split(g.text), let pred = parseAnswer(parts.answer) {
                res.thinking = parts.thinking
                res.answerJSON = parts.answer
                res.prediction = pred
                res.parseOK = true
                break
            }
        }
        if !res.parseOK {
            res.prediction = 0   // benign after 5 failed parses, as in the paper's evaluator
            if let parts = split(res.raw) {
                res.thinking = parts.thinking
                res.answerJSON = parts.answer
            } else {
                res.thinking = res.raw.replacingOccurrences(of: "<think>", with: "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        res.total = monoNow() - t0
        return res
    }

    static func runExplainer(_ r: LlamaRunner, prompts: BenchPrompts, detector d: DetectorResult,
                             seed: UInt32) throws -> ExplainerResult {
        var res = ExplainerResult()
        let t0 = monoNow()
        let maxNew = prompts.sampling.max_new_tokens_explainer
        var thinking = d.thinking
        var toks = r.tokenize(fillTemplate(prompts.explainer_template, [
            "system": prompts.explainer_system, "detector_thinking": thinking, "detector_json": d.answerJSON]))
        // A very long trace can leave less than 512 tokens of room in the 4,096 context; keep the trace's end.
        while toks.count > r.nCtx - maxNew && !thinking.isEmpty {
            let drop = max(64, (toks.count - (r.nCtx - maxNew)) * 4)
            res.traceTrimmedChars += min(drop, thinking.count)
            thinking = String(thinking.dropFirst(drop))
            toks = r.tokenize(fillTemplate(prompts.explainer_template, [
                "system": prompts.explainer_system, "detector_thinking": thinking, "detector_json": d.answerJSON]))
        }
        res.promptTokens = toks.count
        let g = try r.generate(prompt: toks, maxNew: maxNew, sampling: prompts.sampling, seed: seed)
        res.ttft = g.ttft
        res.outputTokens = g.outputTokens
        res.decodeTime = g.decodeTime
        res.decodeSteps = g.decodeSteps
        res.decodeTokens = g.decodeTokens
        res.promptReused = g.promptReused
        res.drafted = g.drafted
        res.draftAccepted = g.draftAccepted
        res.text = g.text.trimmingCharacters(in: .whitespacesAndNewlines)
        res.stop = g.stop
        res.total = monoNow() - t0
        return res
    }
}
