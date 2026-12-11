// One screen: detector size, memory mode, Run/Stop, progress and a log.
// Launch arguments (for `xcrun devicectl device process launch ... -- -autorun YES -detector 0.6b`):
//   -autorun YES   start immediately          -detector 0.6b|1.7b   -mode auto|together|sequential
//   -weights bf16|q8_0   (default bf16, the paper's checkpoints)
//   -limit N       measured messages this launch (0 = all remaining)   -warmup N (default 3)
//   -threads N     (0 = performance cores)    -runTag NAME   write to Documents/runs/NAME/ (e.g. smoke)
//   -exitWhenDone YES   quit when the run ends (for scripted runs)
//   -minBattery F  stop between groups when unplugged and battery < F (e.g. 0.2; default 0 = never)
import SwiftUI
import UIKit

final class StopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var v = false
    var value: Bool {
        get { lock.lock(); defer { lock.unlock() }; return v }
        set { lock.lock(); v = newValue; lock.unlock() }
    }
}

@MainActor
final class BenchController: ObservableObject {
    @Published var detector = UserDefaults.standard.string(forKey: "detector") ?? "0.6b"
    @Published var mode = UserDefaults.standard.string(forKey: "mode") ?? "auto"
    @Published var weights = UserDefaults.standard.string(forKey: "weights") ?? "bf16"
    @Published var running = false
    @Published var status = "idle"
    @Published var done = 0
    @Published var total = 729
    @Published var log: [String] = []
    private let stop = StopFlag()

    static var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    func append(_ s: String) {
        log.append(s)
        if log.count > 200 { log.removeFirst(log.count - 200) }
    }

    func start() {
        guard !running else { return }
        let d = UserDefaults.standard
        let docs = Self.documents
        var runs = docs.appendingPathComponent("runs")
        if let tag = d.string(forKey: "runTag"), !tag.isEmpty { runs = runs.appendingPathComponent(tag) }
        var cfg = BenchConfig(bundleDir: docs.appendingPathComponent("bundle"), runsDir: runs)
        cfg.detectorSize = detector
        cfg.mode = mode
        cfg.weights = weights
        cfg.limit = d.integer(forKey: "limit")
        cfg.first = d.integer(forKey: "first")               // -first 100: only the first 100 messages
        cfg.warmup = d.object(forKey: "warmup") == nil ? 3 : d.integer(forKey: "warmup")
        cfg.threads = d.integer(forKey: "threads")
        cfg.minBattery = d.double(forKey: "minBattery")
        cfg.prefixCache = d.bool(forKey: "prefixCache")      // -prefixCache YES
        cfg.nOutputsMax = d.integer(forKey: "nOutputsMax")   // -nOutputsMax 8
        cfg.draftK = d.integer(forKey: "draftK")             // -draftK 4
        running = true
        stop.value = false
        status = "running \(cfg.detectorSize) \(cfg.weights) (\(cfg.mode))"
        UIApplication.shared.isIdleTimerDisabled = true
        let stopFlag = stop
        // Own thread with a large stack (grammar code recurses); the main thread only updates the UI.
        let t = Thread {
            var err: String? = nil
            do {
                try BenchRunner.run(cfg, progress: { p in
                    DispatchQueue.main.async {
                        self.append(p.line)
                        if p.total > 0 { self.done = p.done; self.total = p.total }
                    }
                }, shouldStop: { stopFlag.value })
            } catch {
                err = "\(error)"
                print("BENCH_ERROR \(error)")
                fflush(stdout)
            }
            if UserDefaults.standard.bool(forKey: "exitWhenDone") {
                print(err == nil ? "BENCH_EXIT ok" : "BENCH_EXIT error")
                fflush(stdout)
                exit(err == nil ? 0 : 1)   // scripted runs only (-exitWhenDone YES), so `device.sh console` returns
            }
            DispatchQueue.main.async {
                self.running = false
                self.status = err.map { "error: \($0)" } ?? "finished"
                if let e = err { self.append("ERROR: \(e)") }
                UIApplication.shared.isIdleTimerDisabled = false
            }
        }
        t.stackSize = 64 << 20
        t.qualityOfService = .userInteractive
        t.start()
    }

    func requestStop() {
        stop.value = true
        status = "stopping after the current message"
    }
}

struct ContentView: View {
    @StateObject private var c = BenchController()

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("ScamBridge on-device").font(.headline)
            Picker("Detector", selection: $c.detector) {
                Text("Detector 0.6B").tag("0.6b")
                Text("Detector 1.7B").tag("1.7b")
            }.pickerStyle(.segmented).disabled(c.running)
            Picker("Weights", selection: $c.weights) {
                Text("bf16 (paper)").tag("bf16")
                Text("Q8_0").tag("q8_0")
            }.pickerStyle(.segmented).disabled(c.running)
            Picker("Memory", selection: $c.mode) {
                Text("Auto").tag("auto")
                Text("Both loaded").tag("together")
                Text("One at a time").tag("sequential")
            }.pickerStyle(.segmented).disabled(c.running)
            HStack {
                Button(c.running ? "Stop" : "Run") { c.running ? c.requestStop() : c.start() }
                    .buttonStyle(.borderedProminent)
                Text("\(c.done)/\(c.total)").monospacedDigit()
                Spacer()
            }
            ProgressView(value: Double(c.done), total: Double(max(c.total, 1)))
            Text(c.status).font(.footnote).foregroundStyle(.secondary)
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 4) {
                        ForEach(Array(c.log.enumerated()), id: \.offset) { i, line in
                            Text(line).font(.system(size: 10, design: .monospaced)).id(i)
                        }
                    }
                }
                .onChange(of: c.log.count) { _, n in proxy.scrollTo(n - 1, anchor: .bottom) }
            }
        }
        .padding()
        .onAppear {
            if UserDefaults.standard.bool(forKey: "autorun") { c.start() }
        }
    }
}
