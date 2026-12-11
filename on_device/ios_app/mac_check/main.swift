// Correctness check on the Mac (NOT a measurement: Mac timings say nothing about the phone).
// Runs the same engine code as the app against the macOS slice of the xcframework: prompt token counts for all
// 729 messages, then the full detector -> explainer pipeline on a few messages, writing the same CSV files.
//   ./mac_check/build.sh && ./build/mac_check --bundle ~/scambridge_ios_bundle --out /tmp/x --limit 3 --warmup 0
import Foundation

var cfg = BenchConfig(bundleDir: URL(fileURLWithPath: NSHomeDirectory() + "/scambridge_ios_bundle"),
                      runsDir: URL(fileURLWithPath: FileManager.default.currentDirectoryPath + "/mac_check_runs"))
cfg.deviceTag = "maccheck"
cfg.limit = 3
cfg.warmup = 0
cfg.mode = "together"
var args = CommandLine.arguments.dropFirst()
while let a = args.popFirst() {
    let v = args.popFirst() ?? ""
    switch a {
    case "--bundle": cfg.bundleDir = URL(fileURLWithPath: (v as NSString).expandingTildeInPath)
    case "--out": cfg.runsDir = URL(fileURLWithPath: (v as NSString).expandingTildeInPath)
    case "--detector": cfg.detectorSize = v
    case "--limit": cfg.limit = Int(v) ?? 3
    case "--first": cfg.first = Int(v) ?? 0
    case "--warmup": cfg.warmup = Int(v) ?? 0
    case "--mode": cfg.mode = v
    case "--threads": cfg.threads = Int(v) ?? 0
    case "--weights": cfg.weights = v
    case "--prefix-cache": cfg.prefixCache = v == "1"
    case "--n-outputs-max": cfg.nOutputsMax = Int(v) ?? 0
    case "--draft-k": cfg.draftK = Int(v) ?? 0
    default: print("unknown argument \(a)"); exit(2)
    }
}
do {
    try BenchRunner.run(cfg, progress: { _ in }, shouldStop: { false })
} catch {
    print("ERROR: \(error)")
    exit(1)
}
