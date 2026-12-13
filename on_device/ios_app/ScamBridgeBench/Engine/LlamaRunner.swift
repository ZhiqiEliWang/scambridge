// Thin wrapper over the llama.cpp C API: load one GGUF, tokenize, and generate with the paper's sampler.
// Shared by the iOS app and the macOS correctness check (mac_check/), so no UIKit here.
import Foundation
import llama

enum BenchError: Error, CustomStringConvertible {
    case loadFailed(String)
    case contextFailed(String)
    case decodeFailed(Int32)
    case grammarFailed
    case promptTooLong(Int, Int)
    case badInput(String)

    var description: String {
        switch self {
        case .loadFailed(let p): return "model load failed: \(p)"
        case .contextFailed(let p): return "context init failed: \(p)"
        case .decodeFailed(let rc): return "llama_decode failed: \(rc)"
        case .grammarFailed: return "grammar sampler init failed (grammar did not parse)"
        case .promptTooLong(let n, let ctx): return "prompt of \(n) tokens does not fit n_ctx \(ctx)"
        case .badInput(let s): return "bad input: \(s)"
        }
    }
}

@inline(__always) func monoNow() -> Double {
    Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e9
}

/// Everything llama.cpp logs (Metal device info, layer offload, buffer sizes) goes to a file next to the CSV.
final class LlamaLog {
    static let shared = LlamaLog()
    private let lock = NSLock()
    private var handle: FileHandle?
    private(set) var captured = ""   // full text, scanned for the Metal/offload lines that go into the meta file

    func open(_ url: URL) {
        lock.lock(); defer { lock.unlock() }
        try? handle?.close()
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try? FileHandle(forWritingTo: url)
        captured = ""
    }

    func write(_ s: String) {
        lock.lock(); defer { lock.unlock() }
        captured += s
        if captured.count > 2_000_000 { captured = String(captured.suffix(1_000_000)) }
        if let d = s.data(using: .utf8) { try? handle?.write(contentsOf: d) }
    }

    /// INFO and above only: llama.cpp logs a DEBUG line per sampled token while a lazy grammar waits for its trigger.
    fileprivate var lastLevel = GGML_LOG_LEVEL_INFO

    static func install() {
        llama_log_set({ level, text, _ in
            guard let text = text else { return }
            let log = LlamaLog.shared
            let effective = level == GGML_LOG_LEVEL_CONT ? log.lastLevel : level
            log.lastLevel = effective
            if effective == GGML_LOG_LEVEL_DEBUG { return }
            log.write(String(cString: text))
        }, nil)
    }
}

struct Sampling: Codable {
    var temperature: Float
    var top_p: Float
    var top_k: Int32
    var n_ctx: Int
    var stop: [String]
    var max_new_tokens_detector: Int
    var max_new_tokens_explainer: Int
}

/// Lazy grammar: inactive until the trigger token is sampled; from then on the grammar constrains every token.
struct LazyGrammar {
    var gbnf: String
    var root: String
    var triggerTokens: [llama_token]
}

struct GenOutput {
    var text: String
    var promptTokens: Int
    var outputTokens: Int      // generated tokens, excluding the end-of-generation token
    var ttft: Double           // first llama_decode of the prompt -> first token sampled
    var decodeTime: Double     // first token sampled -> generation stopped
    var decodeSteps: Int       // llama_decode calls after the prompt (one token each unless drafting)
    var decodeTokens: Int      // tokens sampled after the first one, incl. the end token (= decodeSteps without drafting)
    var stop: String           // "eog" | "max_tokens" | "ctx_full"
    var grammarResamples: Int  // tokens the grammar rejected, resampled from the constrained distribution
    var grammarTriggered: Bool
    var promptReused: Int      // prompt tokens whose K/V were kept from the previous call (prefix cache), not decoded
    var drafted: Int           // prompt-lookup draft tokens verified
    var draftAccepted: Int     // ... of which the sampler drew the same token

    var decodeTps: Double { decodeTime > 0 ? Double(decodeTokens) / decodeTime : 0 }
}

final class LlamaRunner {
    let name: String
    let path: String
    let model: OpaquePointer
    let ctx: OpaquePointer
    let vocab: OpaquePointer
    let nVocab: Int
    let nCtx: Int
    let nBatch: Int
    let loadSeconds: Double        // model file -> weights ready
    let contextSeconds: Double     // context + KV cache + compute buffers
    /// Keep the K/V of the longest common prefix of the previous call's tokens and the new prompt, and decode only the
    /// rest (what Ollama's runner does between requests). Off: the cache is cleared before every call.
    let reusePrefix: Bool
    /// Prompt-lookup speculative decoding: up to draftK tokens copied from the last earlier occurrence of the current
    /// n-gram (n = ngramMax down to ngramMin) in the prompt + output, verified in one batch by sampling each row with
    /// the same sampler chain and keeping the draft while it matches (llama.cpp's sample-and-compare). 0 = off.
    let draftK: Int
    let ngramMin = 2
    let ngramMax = 4
    let nOutputsMax: Int           // context's n_outputs_max (0 = llama.cpp default, n_batch)
    private var cand: [llama_token_data]
    private var batch: llama_batch
    private var kv: [llama_token] = []   // the tokens whose K/V are in the cache, positions 0..<kv.count of seq 0
    /// Leading positions of kv computed in prefill chunks of at least exactRows tokens. Metal uses its matrix-matrix
    /// kernels for those, and their per-row results do not depend on the chunk: on the A15's kernels the logits after
    /// a reused prefix are then bit-identical to a full prefill. Smaller batches (decode steps, a short last chunk, the
    /// 9-token warm-up prompt) take the mat-vec kernels, which round differently (max |logit diff| 0.06 to 0.16).
    private var kvExact = 0
    static let exactRows = 32

    init(path: String, name: String, nCtx: Int, nBatch: Int, nThreads: Int, nGpuLayers: Int32,
         reusePrefix: Bool = false, draftK: Int = 0, nOutputsMax: Int = 0) throws {
        self.name = name
        self.path = path
        let t0 = monoNow()
        var mp = llama_model_default_params()
        mp.n_gpu_layers = nGpuLayers
        mp.load_mode = LLAMA_LOAD_MODE_MMAP
        guard let m = llama_model_load_from_file(path, mp) else { throw BenchError.loadFailed(path) }
        let t1 = monoNow()
        var cp = llama_context_default_params()
        cp.n_ctx = UInt32(nCtx)
        cp.n_batch = UInt32(nBatch)
        cp.n_ubatch = UInt32(nBatch)
        cp.n_seq_max = 1
        cp.n_threads = Int32(nThreads)
        cp.n_threads_batch = Int32(nThreads)
        cp.no_perf = false
        // Only the last prompt token's logits are used, or 1 + draftK rows while drafting; the default reserves
        // logits and the output matmul for all n_batch rows (308 MiB of compute buffer at n_batch 512 vs 52 MiB at 8).
        let nOut = nOutputsMax > 0 ? max(nOutputsMax, 1 + draftK) : 0
        cp.n_outputs_max = UInt32(nOut)
        guard let c = llama_init_from_model(m, cp) else {
            llama_model_free(m)
            throw BenchError.contextFailed(path)
        }
        let t2 = monoNow()
        model = m
        ctx = c
        vocab = llama_model_get_vocab(m)
        nVocab = Int(llama_vocab_n_tokens(vocab))
        self.nCtx = Int(llama_n_ctx(c))
        self.nBatch = nBatch
        loadSeconds = t1 - t0
        contextSeconds = t2 - t1
        self.reusePrefix = reusePrefix
        self.draftK = max(0, draftK)
        self.nOutputsMax = nOut
        cand = [llama_token_data](repeating: llama_token_data(id: 0, logit: 0, p: 0), count: nVocab)
        batch = llama_batch_init(Int32(max(nBatch, 1 + max(0, draftK))), 0, 1)
    }

    deinit {
        llama_batch_free(batch)
        llama_free(ctx)
        llama_model_free(model)
    }

    var modelDescription: String {
        var buf = [CChar](repeating: 0, count: 256)
        llama_model_desc(model, &buf, buf.count)
        return String(cString: buf)
    }

    var modelBytes: UInt64 { llama_model_size(model) }

    /// add_special = false, parse_special = true: `<|im_start|>` etc. become single special tokens, as on the server.
    func tokenize(_ text: String) -> [llama_token] {
        let bytes = Array(text.utf8)
        var cap = bytes.count + 8
        while true {
            var toks = [llama_token](repeating: 0, count: cap)
            let n = bytes.withUnsafeBufferPointer { b -> Int32 in
                b.baseAddress!.withMemoryRebound(to: CChar.self, capacity: bytes.count) { p in
                    llama_tokenize(vocab, p, Int32(bytes.count), &toks, Int32(cap), false, true)
                }
            }
            if n >= 0 { return Array(toks[0..<Int(n)]) }
            cap = Int(-n)
        }
    }

    func pieceBytes(_ t: llama_token) -> [UInt8] {
        var buf = [CChar](repeating: 0, count: 64)
        var n = llama_token_to_piece(vocab, t, &buf, Int32(buf.count), 0, true)
        if n < 0 {
            buf = [CChar](repeating: 0, count: Int(-n))
            n = llama_token_to_piece(vocab, t, &buf, Int32(buf.count), 0, true)
        }
        return buf[0..<Int(max(n, 0))].map { UInt8(bitPattern: $0) }
    }

    func isEOG(_ t: llama_token) -> Bool { llama_vocab_is_eog(vocab, t) }

    private func makeChain(_ s: Sampling, seed: UInt32) -> UnsafeMutablePointer<llama_sampler> {
        var sp = llama_sampler_chain_default_params()
        sp.no_perf = true
        let chain = llama_sampler_chain_init(sp)!
        // Order from README.md: top_k > top_p > temp > dist.
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(s.top_k))
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(s.top_p, 1))
        llama_sampler_chain_add(chain, llama_sampler_init_temp(s.temperature))
        llama_sampler_chain_add(chain, llama_sampler_init_dist(seed))
        return chain
    }

    /// Sample with the chain; if a grammar is active and rejects the token, resample from the grammar-constrained
    /// distribution (the same check-then-resample scheme as llama.cpp's common_sampler and Ollama).
    private func sample(_ chain: UnsafeMutablePointer<llama_sampler>, _ g: UnsafeMutablePointer<llama_sampler>?,
                        idx: Int32, resamples: inout Int) -> llama_token {
        let t = llama_sampler_sample(chain, ctx, idx)
        guard let g = g else { return t }
        var single = llama_token_data(id: t, logit: 1, p: 0)
        let accepted: Bool = withUnsafeMutablePointer(to: &single) { p in
            var arr = llama_token_data_array(data: p, size: 1, selected: -1, sorted: false)
            llama_sampler_apply(g, &arr)
            return p.pointee.logit.isFinite
        }
        var chosen = t
        if !accepted {
            resamples += 1
            let logits = llama_get_logits_ith(ctx, idx)!
            for i in 0..<nVocab { cand[i] = llama_token_data(id: llama_token(i), logit: logits[i], p: 0) }
            chosen = cand.withUnsafeMutableBufferPointer { b -> llama_token in
                var arr = llama_token_data_array(data: b.baseAddress, size: b.count, selected: -1, sorted: false)
                llama_sampler_apply(g, &arr)
                llama_sampler_apply(chain, &arr)
                return arr.data[Int(arr.selected)].id
            }
        }
        if !isEOG(chosen) { llama_sampler_accept(g, chosen) }
        return chosen
    }

    /// Decode toks at positions pos..., logits for every row or only the last one.
    private func decodeRows(_ toks: ArraySlice<llama_token>, at pos: Int, allLogits: Bool) throws {
        batch.n_tokens = Int32(toks.count)
        for (j, t) in toks.enumerated() {
            batch.token[j] = t
            batch.pos[j] = Int32(pos + j)
            batch.n_seq_id[j] = 1
            batch.seq_id[j]![0] = 0
            batch.logits[j] = (allLogits || j == toks.count - 1) ? 1 : 0
        }
        let rc = llama_decode(ctx, batch)
        if rc != 0 { throw BenchError.decodeFailed(rc) }
    }

    /// Up to k tokens that followed the most recent earlier occurrence of the history's last n tokens.
    private func ngramDraft(_ h: [llama_token], k: Int) -> [llama_token] {
        let L = h.count
        guard k > 0 else { return [] }
        var n = min(ngramMax, L - 1)
        while n >= ngramMin {
            var j = L - n - 1
            while j >= 0 {
                var match = true
                for q in 0..<n where h[j + q] != h[L - n + q] { match = false; break }
                if match { return Array(h[(j + n)..<min(j + n + k, L)]) }
                j -= 1
            }
            n -= 1
        }
        return []
    }

    func generate(prompt: [llama_token], maxNew: Int, sampling: Sampling, seed: UInt32,
                  grammar: LazyGrammar? = nil) throws -> GenOutput {
        guard prompt.count < nCtx else { throw BenchError.promptTooLong(prompt.count, nCtx) }
        let mem = llama_get_memory(ctx)
        // Prefix cache: keep the K/V of the common prefix, but only positions a plain run would compute the same way
        // (see kvExact), and decode the rest in chunks a plain run would also give the matrix-matrix kernels: the
        // first chunk ends where a plain run's chunk ends (a multiple of n_batch, or the prompt's end) and has at least
        // exactRows tokens, unless it starts at a multiple of n_batch (then it is the plain run's own chunk).
        var reuse = 0
        if reusePrefix {
            let n = min(kv.count, kvExact, prompt.count - 1)
            while reuse < n && kv[reuse] == prompt[reuse] { reuse += 1 }
            while reuse > 0 && reuse % nBatch != 0
                    && min((reuse / nBatch + 1) * nBatch, prompt.count) - reuse < Self.exactRows {
                reuse -= 1
            }
        }
        if reuse > 0 && llama_memory_seq_rm(mem, 0, Int32(reuse), -1) {
            kv.removeSubrange(reuse...)
            kvExact = reuse
        } else {
            reuse = 0
            llama_memory_clear(mem, true)
            kv.removeAll(keepingCapacity: true)
            kvExact = 0
        }
        let chain = makeChain(sampling, seed: seed)
        defer { llama_sampler_free(chain) }
        var g: UnsafeMutablePointer<llama_sampler>? = nil
        if let gr = grammar {
            g = gr.gbnf.withCString { gp in
                gr.root.withCString { rp in
                    gr.triggerTokens.withUnsafeBufferPointer { tb in
                        llama_sampler_init_grammar_lazy_patterns(vocab, gp, rp, nil, 0, tb.baseAddress, tb.count)
                    }
                }
            }
            if g == nil { throw BenchError.grammarFailed }
        }
        defer { if let g = g { llama_sampler_free(g) } }
        let budget = min(maxNew, nCtx - prompt.count)
        var resamples = 0

        let t0 = monoNow()
        var pos = reuse
        while pos < prompt.count {
            let end = min((pos / nBatch + 1) * nBatch, prompt.count)   // chunk boundaries at multiples of n_batch
            try decodeRows(prompt[pos..<end], at: pos, allLogits: false)
            if kvExact == pos && end - pos >= Self.exactRows { kvExact = end }
            pos = end
        }
        kv = prompt
        var tok = sample(chain, g, idx: -1, resamples: &resamples)
        let tFirst = monoNow()

        var hist = draftK > 0 ? prompt : []   // prompt + output, for the n-gram lookup
        var bytes: [UInt8] = []
        var nOut = 0
        var steps = 0
        var sampled = 0
        var drafted = 0
        var accepted = 0
        var stop = "max_tokens"
        var triggered = false
        let trigger = Set(grammar?.triggerTokens ?? [])
        // Emit one sampled token; false when generation ends (end token, or the budget is used up).
        func emit(_ t: llama_token) -> Bool {
            if isEOG(t) { stop = "eog"; return false }
            if trigger.contains(t) { triggered = true }
            bytes += pieceBytes(t)
            nOut += 1
            if draftK > 0 { hist.append(t) }
            if nOut >= budget { stop = budget < maxNew ? "ctx_full" : "max_tokens"; return false }
            return true
        }
        generation: while emit(tok) {
            let draft = draftK > 0 ? ngramDraft(hist, k: min(draftK, budget - nOut)) : []
            let base = kv.count
            let rows = [tok] + draft
            try decodeRows(rows[...], at: base, allLogits: !draft.isEmpty)
            kv += rows
            steps += 1
            drafted += draft.count
            // Row i holds the distribution after rows[0...i]; sample it, and keep going while it equals draft[i].
            var i = 0
            while true {
                let x = sample(chain, g, idx: Int32(i), resamples: &resamples)
                sampled += 1
                if i < draft.count && x == draft[i] {
                    accepted += 1
                    i += 1
                    if !emit(x) { break generation }
                    continue
                }
                tok = x
                break
            }
            if i < draft.count {   // drop the K/V of the rejected draft tokens
                _ = llama_memory_seq_rm(mem, 0, Int32(base + 1 + i), -1)
                kv.removeSubrange((base + 1 + i)...)
            }
        }
        let tEnd = monoNow()
        return GenOutput(text: String(decoding: bytes, as: UTF8.self), promptTokens: prompt.count, outputTokens: nOut,
                         ttft: tFirst - t0, decodeTime: tEnd - tFirst, decodeSteps: steps, decodeTokens: sampled,
                         stop: stop, grammarResamples: resamples, grammarTriggered: triggered, promptReused: reuse,
                         drafted: drafted, draftAccepted: accepted)
    }
}
