// The benchmark loop: 3 warm-up messages, then every message not yet in the CSV, one at a time.
// Writes runs/<device>_<size>.csv (README.md section 4 schema), a side CSV with extra per-message fields,
// a meta JSON per launch (device, llama.cpp build, Metal/offload log lines, load times, mode), and the llama.cpp log.
import Foundation
import llama

struct BenchConfig {
    var bundleDir: URL
    var runsDir: URL
    var detectorSize = "0.6b"       // "0.6b" | "1.7b"
    var weights = "bf16"            // "bf16" (the paper's checkpoints) | "q8_0" (llama-quantize of the same files)
    var mode = "auto"               // "auto" | "together" | "sequential"
    var limit = 0                   // measured messages this launch, 0 = all remaining
    var first = 0                   // run only the first N messages of the set (across relaunches), 0 = all 729
    var warmup = 3
    var threads = 0                 // 0 = performance cores
    var deviceTag = DeviceInfo.deviceTag()
    var seedBase: UInt32 = 1
    var nBatch = 512
    var nGpuLayers: Int32 = 99
    var allowTokenMismatch = false
    var minBattery = 0.0            // stop between groups when unplugged and the battery is below this (0 = never)
    // Speed-ups (all off by default; each one that is on is named in the CSV file name):
    var prefixCache = false         // keep the common prompt prefix's K/V between calls, as Ollama does ("pc")
    var nOutputsMax = 0             // context n_outputs_max, e.g. 8 (0 = llama.cpp default); same outputs, less memory ("oN")
    var draftK = 0                  // prompt-lookup speculative decoding with up to K draft tokens, e.g. 4 ("ngK")

    /// "" for the plain configuration, else e.g. "+pc+o8+ng4".
    var speedupTag: String {
        var t: [String] = []
        if prefixCache { t.append("pc") }
        if nOutputsMax > 0 { t.append("o\(nOutputsMax)") }
        if draftK > 0 { t.append("ng\(draftK)") }
        return t.isEmpty ? "" : "+" + t.joined(separator: "+")
    }
}

struct BenchProgress {
    var line: String
    var done = 0          // measured rows in the CSV
    var total = 0         // messages in the set
}

enum BenchRunner {
    static let llamaBuild = "llama.cpp b12189 (80d2c0c2c56e4a1bbf74be98f64b99927bf230bc), prebuilt xcframework"
    static let header = ["model", "message_id", "label", "phase", "det_prompt_tokens", "det_ttft_s", "det_output_tokens",
                         "det_decode_tps", "det_total_s", "det_prediction", "det_parse_ok", "det_attempts", "det_raw_output",
                         "exp_prompt_tokens", "exp_ttft_s", "exp_output_tokens", "exp_total_s", "exp_text", "total_s",
                         "phys_footprint_mb", "available_memory_mb", "thermal_state", "battery_level", "timestamp"]
    static let extraHeader = ["message_id", "phase", "run_id", "mode", "load_group", "load_group_size",
                              "det_prompt_token_delta", "det_stops",
                              "det_grammar_triggered", "det_grammar_resamples", "det_decode_s", "det_decode_steps",
                              "exp_decode_s", "exp_decode_tps", "exp_stop", "exp_trace_trimmed_chars", "det_load_s",
                              "exp_load_s", "det_settle_s", "exp_settle_s", "det_from_earlier_launch",
                              "sys_wired_mb", "sys_reclaimable_mb", "peak_footprint_mb", "battery_state",
                              "low_power_mode", "det_prompt_reused", "det_decode_tokens", "det_drafted",
                              "det_draft_accepted", "exp_prompt_reused", "exp_decode_tokens", "exp_drafted",
                              "exp_draft_accepted", "timestamp"]

    static func f(_ x: Double, _ digits: Int = 4) -> String { String(format: "%.\(digits)f", x) }

    static func isoNow() -> String {
        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return fmt.string(from: Date())
    }

    static func run(_ cfg: BenchConfig, progress: @escaping (BenchProgress) -> Void,
                    shouldStop: @escaping () -> Bool) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: cfg.runsDir, withIntermediateDirectories: true)
        let runId = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        let variant = (cfg.weights == "bf16" ? cfg.detectorSize : "\(cfg.detectorSize)-\(cfg.weights)") + cfg.speedupTag
        let stem = "\(cfg.deviceTag)_\(variant)"
        LlamaLog.install()
        LlamaLog.shared.open(cfg.runsDir.appendingPathComponent("\(stem)_llama_\(runId).log"))
        llama_backend_init()

        func say(_ s: String) {
            print(s)
            fflush(stdout)
            progress(BenchProgress(line: s))
        }

        // Inputs
        let prompts = try BundleIO.loadPrompts(cfg.bundleDir.appendingPathComponent("prompts.json"))
        let messages = try BundleIO.loadMessages(cfg.bundleDir.appendingPathComponent("messages_729.jsonl"))
        let gbnf = try BundleIO.detectorGrammar(cfg.bundleDir.appendingPathComponent("detector_answer.gbnf"))
        let detPath = cfg.bundleDir.appendingPathComponent("models/scambridge-detector-\(cfg.detectorSize)-\(cfg.weights).gguf").path
        let expPath = cfg.bundleDir.appendingPathComponent("models/scambridge-explainer-0.6b-\(cfg.weights).gguf").path
        for p in [detPath, expPath] where !fm.fileExists(atPath: p) { throw BenchError.badInput("missing \(p)") }
        let fileMB = { (p: String) -> Double in
            Double((((try? fm.attributesOfItem(atPath: p))?[.size]) as? NSNumber)?.int64Value ?? 0) / 1_048_576
        }
        let threads = cfg.threads > 0 ? cfg.threads : DeviceInfo.performanceCores()
        let nCtx = prompts.sampling.n_ctx

        var meta: [String: Any] = [
            "run_id": runId, "device_tag": cfg.deviceTag, "machine": DeviceInfo.machine(), "os": DeviceInfo.osVersion(),
            "physical_memory_mb": DeviceInfo.physicalMemoryMB(), "performance_cores": DeviceInfo.performanceCores(),
            "llama_cpp": BenchRunner.llamaBuild, "llama_system_info": String(cString: llama_print_system_info()),
            "weights": cfg.weights, "detector_model": (detPath as NSString).lastPathComponent, "explainer_model": (expPath as NSString).lastPathComponent,
            "detector_file_mb": fileMB(detPath), "explainer_file_mb": fileMB(expPath),
            "n_ctx": nCtx, "n_batch": cfg.nBatch, "n_ubatch": cfg.nBatch, "n_threads": threads,
            "n_gpu_layers": Int(cfg.nGpuLayers), "load_mode": "mmap", "kv_cache_type": "f16 (default)",
            "flash_attn": "auto (default)", "sampling": ["top_k": Int(prompts.sampling.top_k), "top_p": prompts.sampling.top_p,
                                                          "temperature": prompts.sampling.temperature,
                                                          "order": "top_k > top_p > temp > dist"],
            "max_new_tokens": ["detector": prompts.sampling.max_new_tokens_detector,
                               "explainer": prompts.sampling.max_new_tokens_explainer],
            "seed_base": Int(cfg.seedBase),
            "prefix_cache": cfg.prefixCache ? "on: K/V of the common prefix with the previous call is kept (lost when a " +
                "model is reloaded)" : "off: KV cache cleared before every call",
            "n_outputs_max": cfg.nOutputsMax > 0 ? max(cfg.nOutputsMax, 1 + cfg.draftK) : 0,
            "speculative": cfg.draftK > 0 ? "prompt lookup: up to \(cfg.draftK) draft tokens from the last earlier " +
                "occurrence of the current 4/3/2-gram in prompt + output, verified by sample-and-compare with the " +
                "same sampler chain" : "off",
            "detector_grammar": "lazy grammar (llama_sampler_init_grammar_lazy_patterns), triggered by the </think> token; " +
                "root = \"</think>\" space <detector_answer.gbnf root>; on a parse failure retry up to 5 attempts, then benign",
            "available_memory_mb_at_launch": DeviceInfo.availableMemoryMB(),
            "footprint_mb_at_launch": DeviceInfo.footprintMB().current,
            "low_power_mode": DeviceInfo.lowPowerMode(), "battery_level_at_launch": DeviceInfo.batteryLevel(),
            "battery_state_at_launch": DeviceInfo.batteryState(), "thermal_state_at_launch": DeviceInfo.thermalState(),
            "started": isoNow(), "warmup": cfg.warmup, "limit": cfg.limit, "first": cfg.first, "min_battery": cfg.minBattery,
        ]
        let metaURL = cfg.runsDir.appendingPathComponent("\(stem)_meta_\(runId).json")
        func writeMeta() {
            meta["llama_log_lines"] = LlamaLog.shared.captured.split(separator: "\n").map(String.init).filter { l in
                ["GPU name", "GPU family", "has bfloat", "has tensor", "simdgroup", "unified memory", "offloaded",
                 "model buffer size", "KV buffer size", "compute buffer size", "flash_attn", "cannot be used",
                 "recommendedMaxWorkingSetSize", "using device", "graph splits", "failed", "error", "not supported"]
                    .contains { l.contains($0) } && !l.contains("compiling pipeline") && !l.contains("loaded kernel")
            }
            if let d = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
                try? d.write(to: metaURL)
            }
        }

        let fpLaunch = DeviceInfo.footprintMB().current
        let wiredAtLaunch = DeviceInfo.systemMemoryMB().wired
        say("[\(cfg.deviceTag)] \(DeviceInfo.machine()) \(DeviceInfo.osVersion()), RAM \(Int(DeviceInfo.physicalMemoryMB())) MB, " +
            "available to the app \(Int(DeviceInfo.availableMemoryMB())) MB, threads \(threads)")

        func load(_ path: String, _ name: String) throws -> LlamaRunner {
            try LlamaRunner(path: path, name: name, nCtx: nCtx, nBatch: cfg.nBatch, nThreads: threads, nGpuLayers: cfg.nGpuLayers,
                            reusePrefix: cfg.prefixCache, draftK: cfg.draftK, nOutputsMax: cfg.nOutputsMax)
        }

        // Tokenizer check over all messages before anything is timed (detector vocab only).
        var detector: LlamaRunner? = try load(detPath, "detector")
        meta["detector_load_s"] = detector!.loadSeconds
        meta["detector_context_s"] = detector!.contextSeconds
        meta["detector_desc"] = detector!.modelDescription
        meta["footprint_mb_after_detector_load"] = DeviceInfo.footprintMB().current
        meta["available_mb_after_detector_load"] = DeviceInfo.availableMemoryMB()
        say("detector loaded in \(f(detector!.loadSeconds, 2)) s + context \(f(detector!.contextSeconds, 2)) s: " +
            "\(detector!.modelDescription), footprint \(Int(DeviceInfo.footprintMB().current)) MB")
        let thinkClose = detector!.tokenize("</think>")
        let imStart = detector!.tokenize("<|im_start|>")
        guard thinkClose.count == 1, imStart.count == 1 else {
            throw BenchError.badInput("special tokens not single: </think> -> \(thinkClose), <|im_start|> -> \(imStart)")
        }
        let grammar = LazyGrammar(gbnf: gbnf, root: "root", triggerTokens: thinkClose)
        var mismatches: [[String: Any]] = []
        var maxDelta = 0
        for m in messages {
            let n = detector!.tokenize(ScamBridge.detectorPrompt(prompts, m.message)).count
            let d = n - m.expectedDetectorPromptTokens
            maxDelta = max(maxDelta, abs(d))
            if abs(d) > 2 { mismatches.append(["id": m.id, "got": n, "expected": m.expectedDetectorPromptTokens]) }
        }
        meta["think_close_token"] = Int(thinkClose[0])
        meta["prompt_token_check"] = ["messages": messages.count, "over_2_off": mismatches.count, "max_abs_delta": maxDelta,
                                      "first_mismatches": Array(mismatches.prefix(20))]
        say("prompt token check: \(messages.count) messages, \(mismatches.count) more than 2 tokens off, max |delta| \(maxDelta)")
        if !mismatches.isEmpty && !cfg.allowTokenMismatch {
            writeMeta()
            throw BenchError.badInput("\(mismatches.count) detector prompts differ from the server's token counts; see meta")
        }

        // Memory plan ("auto"): run one decode so the weights are touched, measure what the detector costs, and keep
        // both models loaded only if the explainer fits in what is left. The mmap'd weights Metal wires for the GPU are
        // not in phys_footprint, but they do take physical memory (on the 4 GB iPhone SE, loading the second model
        // wired ~3 GB and jetsam killed the app for vm-pageshortage), so the explainer's file size is added.
        _ = try detector!.generate(prompt: detector!.tokenize("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"),
                                   maxNew: 1, sampling: prompts.sampling, seed: 0)
        let detCost = DeviceInfo.footprintMB().current - fpLaunch
        let availAfterDet = DeviceInfo.availableMemoryMB()
        let wiredWithDetector = DeviceInfo.systemMemoryMB().wired
        // Two limits: the app's own (os_proc_available_memory) and the phone's physical memory, since the weights,
        // KV cache and compute buffers are wired for the GPU. The explainer's wired cost is the detector's, scaled by
        // file size + ~760 MB of KV cache and compute buffers (same for both Qwen3 sizes at n_ctx 4096).
        let detWired = max(0, wiredWithDetector - wiredAtLaunch)
        let expWired = detWired * (fileMB(expPath) + 760) / (fileMB(detPath) + 760)
        let projectedWired = wiredWithDetector + expWired
        let expNeed = detCost + fileMB(expPath) + 500
        var mode = cfg.mode
        if mode == "auto" {
            let fitsApp = availAfterDet > expNeed
            let fitsPhone = projectedWired < DeviceInfo.physicalMemoryMB() - 1500
            mode = (availAfterDet < 0 || (fitsApp && fitsPhone)) ? "together" : "sequential"
        }
        meta["explainer_estimated_need_mb"] = expNeed
        meta["sys_wired_mb_with_detector_loaded"] = wiredWithDetector
        meta["projected_sys_wired_mb_together"] = projectedWired
        meta["mode"] = mode
        meta["detector_footprint_cost_mb"] = detCost
        meta["available_mb_after_detector_touch"] = availAfterDet
        say("detector: footprint +\(Int(detCost)) MB (\(Int(availAfterDet)) MB left to the app), system wired " +
            "+\(Int(detWired)) MB; both models would wire ~\(Int(projectedWired)) of \(Int(DeviceInfo.physicalMemoryMB())) MB " +
            "-> mode \(mode)")

        var explainer: LlamaRunner? = nil
        if mode == "together" {
            explainer = try load(expPath, "explainer")
            meta["explainer_load_s"] = explainer!.loadSeconds
            meta["explainer_context_s"] = explainer!.contextSeconds
            say("explainer loaded in \(f(explainer!.loadSeconds, 2)) s + context \(f(explainer!.contextSeconds, 2)) s, " +
                "footprint \(Int(DeviceInfo.footprintMB().current)) MB, available \(Int(DeviceInfo.availableMemoryMB())) MB")
        } else {
            detector = nil   // sequential: each model is loaded for its step and freed after it
        }
        meta["footprint_mb_after_load"] = DeviceInfo.footprintMB().current
        meta["available_mb_after_load"] = DeviceInfo.availableMemoryMB()
        writeMeta()

        // Resume
        let csvURL = cfg.runsDir.appendingPathComponent("\(stem).csv")
        let extraURL = cfg.runsDir.appendingPathComponent("\(stem)_extra.csv")
        let doneIds = Set(CSV.readDicts(csvURL).filter { $0["phase"] == "measured" }.compactMap { $0["message_id"] })
        let csv = try CSVAppender(url: csvURL, header: header)
        let extra = try CSVAppender(url: extraURL, header: extraHeader)
        let target = cfg.first > 0 ? min(cfg.first, messages.count) : messages.count   // the set this run covers
        let todo = messages.prefix(target).enumerated().filter { !doneIds.contains($0.element.id) }
        let toRun = cfg.limit > 0 ? Array(todo.prefix(cfg.limit)) : todo
        meta["resumed_with_measured_rows"] = doneIds.count
        say("\(doneIds.count) of \(target) already measured; this launch: \(cfg.warmup) warm-up + \(toRun.count) measured")
        let modelLabel = "\(cfg.deviceTag)_\(variant)"

        // One message at a time, as a phone would check an incoming message: detector, then explainer, and the next
        // message starts only after both are done. "together": both models stay loaded. "sequential": the detector is
        // loaded for the message and freed, then the explainer likewise (2 model loads per message, timed separately in
        // the side CSV; the per-message latency columns do not include them).
        struct Pending: Codable {
            var id: String; var idx: Int; var d: DetectorResult; var fp: Double; var avail: Double; var detLoad: Double
            var detSettle: Double; var runId: String
        }
        // Detector results of the current group are saved as they finish, so a jetsam kill between the detector and
        // the explainer loses at most the message in flight; the next launch runs only the explainer for those.
        let pendingURL = cfg.runsDir.appendingPathComponent("\(stem)_pending.jsonl")
        var carried: [String: Pending] = [:]
        if let txt = try? String(contentsOf: pendingURL, encoding: .utf8) {
            for line in txt.split(separator: "\n") {
                if let p = try? JSONDecoder().decode(Pending.self, from: Data(line.utf8)), !doneIds.contains(p.id) {
                    carried[p.id] = p
                }
            }
        }
        meta["detector_results_carried_over"] = carried.count
        func savePending(_ p: Pending) {
            guard let d = try? JSONEncoder().encode(p) else { return }
            if !fm.fileExists(atPath: pendingURL.path) { fm.createFile(atPath: pendingURL.path, contents: nil) }
            if let h = try? FileHandle(forWritingTo: pendingURL) {
                _ = try? h.seekToEnd()
                try? h.write(contentsOf: d + Data("\n".utf8))
                try? h.synchronize()
                try? h.close()
            }
        }
        // After a model is freed, Metal releases its wired pages asynchronously; loading the next 1.1 GB model before
        // that happens is what got the app killed (vm-pageshortage) on the 4 GB iPhone SE. Wait (not timed) until at
        // least 60% of what the freed model added to the system's wired memory is released, at most 20 s.
        meta["sys_wired_mb_at_launch"] = wiredAtLaunch
        func settle(wiredBeforeFree: Double) -> Double {
            let t0 = monoNow()
            let target = wiredBeforeFree - 0.6 * max(0, wiredBeforeFree - wiredAtLaunch)
            while monoNow() - t0 < 20 {
                if DeviceInfo.systemMemoryMB().wired <= target { break }
                usleep(200_000)
            }
            return monoNow() - t0
        }
        var wiredBeforeLastFree = wiredWithDetector   // the tokenizer-check detector was freed last
        var groupCounter = 0
        func processMessage(_ item: (Int, BenchMessage), phase: String,
                            onRow: (BenchMessage, DetectorResult, ExplainerResult, Double) -> Void) throws {
            let items = [item]
            groupCounter += 1
            let groupId = "\(runId)#\(groupCounter)"
            var detLoad = 0.0, expLoad = 0.0, detSettle = 0.0, expSettle = 0.0
            let needDetector = items.contains { phase != "measured" || carried[$0.1.id] == nil }
            if mode == "sequential" && needDetector {
                detSettle = settle(wiredBeforeFree: wiredBeforeLastFree)
                let r = try load(detPath, "detector")
                detLoad = r.loadSeconds + r.contextSeconds
                detector = r
            }
            var pending: [(m: BenchMessage, p: Pending, earlier: Bool)] = []
            for (idx, m) in items {
                if phase == "measured", let c = carried[m.id] {
                    pending.append((m, c, true))
                    continue
                }
                let d = try ScamBridge.runDetector(detector!, prompts: prompts, grammar: grammar, message: m.message,
                                                   seed: cfg.seedBase &+ UInt32(idx) &* 7919)
                // phys_footprint_mb = the larger of the readings after each step, taken while that step's model is
                // loaded (in "sequential" mode the models are freed afterwards, so a reading then would be ~empty).
                let p = Pending(id: m.id, idx: idx, d: d, fp: DeviceInfo.footprintMB().current,
                                avail: DeviceInfo.availableMemoryMB(), detLoad: detLoad, detSettle: detSettle, runId: runId)
                if phase == "measured" { savePending(p) }
                pending.append((m, p, false))
            }
            if mode == "sequential" {
                wiredBeforeLastFree = DeviceInfo.systemMemoryMB().wired
                detector = nil
                expSettle = settle(wiredBeforeFree: wiredBeforeLastFree)
                let r = try load(expPath, "explainer")
                expLoad = r.loadSeconds + r.contextSeconds
                explainer = r
            }
            for (m, p, earlier) in pending {
                let d = p.d
                let e = try ScamBridge.runExplainer(explainer!, prompts: prompts, detector: d,
                                                    seed: cfg.seedBase &+ 500_000 &+ UInt32(p.idx) &* 7919)
                let (fpAfterExp, peak) = DeviceInfo.footprintMB()
                let fp = max(p.fp, fpAfterExp)   // (for a carried-over result, p.fp is from the earlier launch)
                let avail = min(p.avail, DeviceInfo.availableMemoryMB())
                let ts = isoNow()
                try csv.append([
                    modelLabel, m.id, String(m.label), phase, String(d.promptTokens), f(d.ttft), String(d.outputTokens),
                    f(d.decodeTps, 3), f(d.total), String(d.prediction), d.parseOK ? "1" : "0", String(d.attempts),
                    CSV.field(d.raw, forceQuote: true), String(e.promptTokens), f(e.ttft), String(e.outputTokens),
                    f(e.total), CSV.field(e.text, forceQuote: true), f(d.total + e.total), f(fp, 1), f(avail, 1),
                    DeviceInfo.thermalState(), f(DeviceInfo.batteryLevel(), 2), ts,
                ])
                try extra.append([
                    m.id, phase, runId, mode, groupId, String(items.count),
                    String(d.promptTokens - m.expectedDetectorPromptTokens),
                    d.stops.joined(separator: "|"), d.grammarTriggered ? "1" : "0", String(d.grammarResamples),
                    f(d.decodeTime), String(d.decodeSteps), f(e.decodeTime), f(e.decodeTps, 3), e.stop,
                    String(e.traceTrimmedChars), f(earlier ? p.detLoad : detLoad), f(expLoad),
                    f(earlier ? p.detSettle : detSettle), f(expSettle), earlier ? "1" : "0",
                    f(DeviceInfo.systemMemoryMB().wired, 1), f(DeviceInfo.systemMemoryMB().reclaimable, 1), f(peak, 1),
                    DeviceInfo.batteryState(), DeviceInfo.lowPowerMode() ? "1" : "0",
                    String(d.promptReused ?? 0), String(d.decodeTokens ?? d.decodeSteps), String(d.drafted ?? 0),
                    String(d.draftAccepted ?? 0), String(e.promptReused), String(e.decodeTokens), String(e.drafted),
                    String(e.draftAccepted), ts,
                ])
                onRow(m, d, e, fp)
            }
            if mode == "sequential" {
                wiredBeforeLastFree = DeviceInfo.systemMemoryMB().wired
                explainer = nil
            }
            if phase == "measured" {
                try? Data().write(to: pendingURL)   // every result of this group is in the CSV now
                carried = [:]
            }
        }

        func batteryLow() -> Bool {
            let level = DeviceInfo.batteryLevel()
            return cfg.minBattery > 0 && level >= 0 && level < cfg.minBattery && DeviceInfo.batteryState() == "unplugged"
        }

        meta["order"] = "one message at a time: detector then explainer, next message after both finish"
        var measured = doneIds.count
        var sumTotal = 0.0
        var n = 0
        var w = 0
        for item in messages.prefix(cfg.warmup).enumerated() where !shouldStop() {
            try processMessage((item.offset, item.element), phase: "warmup") { m, d, e, _ in
                w += 1
                say("warmup \(w)/\(cfg.warmup) id=\(m.id) det \(f(d.total, 1)) s (\(d.outputTokens) tok, " +
                    "\(f(d.decodeTps, 1)) tok/s) exp \(f(e.total, 1)) s | \(DeviceInfo.thermalState())")
            }
        }
        meta["peak_footprint_mb_after_warmup"] = DeviceInfo.footprintMB().peak
        writeMeta()
        var stopReason = "completed"
        for item in toRun {
            if shouldStop() { stopReason = "stopped by user"; break }
            if batteryLow() { stopReason = "battery below \(cfg.minBattery) while unplugged"; break }
            try processMessage(item, phase: "measured") { m, d, e, fp in
                measured += 1
                n += 1
                sumTotal += d.total + e.total
                let peak = DeviceInfo.footprintMB().peak
                let eta = Double(toRun.count - n) * sumTotal / Double(n) / 3600
                let line = "[\(measured)/\(target)] id=\(m.id) label=\(m.label) pred=\(d.prediction)" +
                    (d.parseOK ? "" : " PARSE-FAIL") + " det \(f(d.total, 1)) s (ttft \(f(d.ttft, 2)) s, " +
                    "\(d.outputTokens) tok, \(f(d.decodeTps, 1)) tok/s, \(d.stops.joined(separator: "|"))) exp " +
                    "\(f(e.total, 1)) s (\(e.outputTokens) tok) total \(f(d.total + e.total, 1)) s | mem \(Int(fp)) MB " +
                    "peak \(Int(peak)) MB avail \(Int(DeviceInfo.availableMemoryMB())) MB | \(DeviceInfo.thermalState()) | " +
                    "batt \(f(DeviceInfo.batteryLevel(), 2)) \(DeviceInfo.batteryState()) | ETA \(f(eta, 1)) h"
                print(line)
                fflush(stdout)
                progress(BenchProgress(line: line, done: measured, total: target))
            }
            meta["peak_footprint_mb"] = DeviceInfo.footprintMB().peak
            writeMeta()
        }
        meta["stop_reason"] = stopReason
        meta["finished"] = isoNow()
        meta["measured_this_launch"] = n
        meta["peak_footprint_mb"] = DeviceInfo.footprintMB().peak
        meta["thermal_state_at_end"] = DeviceInfo.thermalState()
        meta["battery_level_at_end"] = DeviceInfo.batteryLevel()
        writeMeta()
        say("BENCH_DONE (\(stopReason)) measured \(measured)/\(target) (\(n) this launch), csv \(csvURL.lastPathComponent)")
    }
}
