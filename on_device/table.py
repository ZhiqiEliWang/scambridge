"""Appendix table "On-device deployment" (app:tab:on-device): the 0.6B ScamBridge detector and explainer on two
iPhones, and Haiku-4.5 through its API, on the first 100 PsyScam test messages.

    python -m on_device.table

Reads the saved iPhone runs in on_device/runs/ (CSV schema in on_device/README.md) and the saved Haiku-4.5 run
(on_device/api_baseline.py). Per row:
  Latency  mean wall-clock seconds per message for the detector followed by the explainer. The iPhone SE loads and
           frees each model for every message (both 8-bit models do not fit its GPU memory together), so its latency
           includes those two loads (det_load_s + exp_load_s in the run's _extra.csv).
  Memory   the app's peak physical footprint over the measured messages, in MiB (the app's "MB").
  F1       the detector's F1 on the same 100 messages (on_device/summarize_device.py).
Warm-up messages are excluded. on_device/summarize_device.py gives the full per-run breakdown.
"""
import csv
import statistics
from pathlib import Path

from eval_detector.model_outputs import dec
from on_device.api_baseline import haiku_row
from on_device.summarize_device import f1

RUNS = Path(__file__).parent / "runs"
# (device, weights, run file prefix: <prefix>.csv per message, <prefix>_extra.csv side columns)
PHONES = [("iPhone SE (4GB)", "8-bit", "iphonese3_lat100/iphonese3_0.6b-q8_0+pc+o8"),
          ("iPhone 18 Pro (12GB)", "8-bit", "iphone18pro_lat100/iphone18pro_0.6b-q8_0+pc+o8"),
          ("iPhone 18 Pro (12GB)", "16-bit", "iphone18pro_lat100/iphone18pro_0.6b+pc+o8")]


def measured(path):
    return [r for r in csv.DictReader(open(path)) if r["phase"] == "measured"]


def phone_row(prefix):
    """message ids, mean latency with model loads (s), peak footprint (MB), F1"""
    rows, extra = measured(RUNS / f"{prefix}.csv"), measured(RUNS / f"{prefix}_extra.csv")
    assert [r["message_id"] for r in rows] == [e["message_id"] for e in extra], f"{prefix}: CSVs out of step"
    latency = statistics.mean(float(r["total_s"]) + float(e["det_load_s"]) + float(e["exp_load_s"])
                              for r, e in zip(rows, extra))
    memory = max(float(e["peak_footprint_mb"]) for e in extra)
    score, _ = f1([{"label": int(r["label"]), "pred": int(r["det_prediction"])} for r in rows])
    return [int(float(r["message_id"])) for r in rows], latency, memory, score


def main():
    api_ids, api_latency, api_f1 = haiku_row()
    print(f"{'Device':<22}{'Weights':<9}{'Latency (s)':<13}{'Memory (MB)':<13}{'F1':<6}n")
    for device, weights, prefix in PHONES:
        ids, latency, memory, score = phone_row(prefix)
        assert sorted(ids) == sorted(api_ids), f"{prefix} ran other messages than the first {len(api_ids)}"
        print(f"{device:<22}{weights:<9}{latency:<13.2f}{memory:<13,.0f}{dec(score):<6}{len(ids)}")
    print(f"{'Haiku-4.5 (API)':<22}{'--':<9}{api_latency:<13.2f}{'--':<13}{dec(api_f1):<6}{len(api_ids)}")


if __name__ == "__main__":
    main()
