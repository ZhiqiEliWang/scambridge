"""Summarize the iPhone run CSV(s) written by the on-device app (schema in on_device/README.md, "CSV schema").

    python on_device/summarize_device.py runs/iphone18pro_0.6b.csv runs/iphone18pro_1.7b.csv \
        --messages ios_bundle/messages_729.jsonl

Reports per model: latency (detector, explainer, total; mean / median / p90), time to first token, decode speed,
peak memory, accuracy and F1 against the gold labels, prompt-format check against the expected token counts,
and a heat check (first 50 vs last 50 measured messages). Standard library only, so it runs on a stock Mac.
"""
import argparse
import csv
import json
import statistics


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def fmt(xs):
    return f"{statistics.mean(xs):.2f} / {statistics.median(xs):.2f} / {q(xs, 0.9):.2f}" if xs else "n/a"


def f1(rows):
    tp = sum(r["label"] == 1 and r["pred"] == 1 for r in rows)
    fp = sum(r["label"] == 0 and r["pred"] == 1 for r in rows)
    fn = sum(r["label"] == 1 and r["pred"] == 0 for r in rows)
    acc = sum(r["label"] == r["pred"] for r in rows) / len(rows)
    return (2 * tp / (2 * tp + fp + fn) if tp else 0.0), acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--messages", required=True)
    a = ap.parse_args()
    with open(a.messages) as messages:
        expected = {str(row["id"]): row for row in map(json.loads, messages)}
    print("| Model | n | Detector s | Explainer s | Total s | Detector TTFT s | Decode tok/s | Peak RAM MB | F1 | Acc | Prompt-token mismatches | First 50 / last 50 total s |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for path in a.csvs:
        raw = [r for r in csv.DictReader(open(path)) if r["phase"] == "measured"]
        rows = []
        for r in raw:
            rows.append({"det": float(r["det_total_s"]), "exp": float(r["exp_total_s"]), "tot": float(r["total_s"]),
                         "ttft": float(r["det_ttft_s"]), "tps": float(r["det_decode_tps"]), "mem": float(r["phys_footprint_mb"]),
                         "label": int(r["label"]), "pred": int(r["det_prediction"]),
                         "pt": int(r["det_prompt_tokens"]), "exp_pt": expected[r["message_id"]]["expected_detector_prompt_tokens"]})
        score, acc = f1(rows)
        mism = sum(abs(r["pt"] - r["exp_pt"]) > 2 for r in rows)
        heat = f"{statistics.mean(r['tot'] for r in rows[:50]):.1f} / {statistics.mean(r['tot'] for r in rows[-50:]):.1f}"
        model = raw[0]["model"] if raw else path
        print(f"| {model} | {len(rows)} | {fmt([r['det'] for r in rows])} | {fmt([r['exp'] for r in rows])} | "
              f"{fmt([r['tot'] for r in rows])} | {fmt([r['ttft'] for r in rows])} | {statistics.mean(r['tps'] for r in rows):.1f} | "
              f"{max(r['mem'] for r in rows):.0f} | {score:.3f} | {acc:.3f} | {mism} | {heat} |")
    print("\nSeconds: mean / median / p90. A prompt-token mismatch (> 2 tokens off the expected count) means the app's "
          "prompt formatting differs from the server's; fix it before trusting the numbers.")


if __name__ == "__main__":
    main()
