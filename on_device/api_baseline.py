"""On-device table, API row: Claude Haiku 4.5 (reasoning, PT prompt) on the 100 PsyScam test messages the iPhones ran.

The phones ran the first 100 messages of data/eval_datasets/psyscam_hybrid_1458/test.jsonl, and the saved API run
keeps that order. Latency is the saved per-call wall clock, sequential calls.

    python -m on_device.api_baseline
"""
import json

from eval_detector.metrics import scores

RUN = "results/evals/proprietory_models/psyscam_1458/claude-haiku-4.5-reasoning-pt.jsonl"
TEST = "data/eval_datasets/psyscam_hybrid_1458/test.jsonl"
N = 100


def haiku_row(n=N):
    """ids of the first n test messages, mean latency (s/message) and F1 of the saved Haiku-4.5 run on them"""
    rows = [json.loads(line) for line in open(RUN)][:n]
    first = [json.loads(line)["message"] for line in open(TEST)][:n]
    assert [r["message"] for r in rows] == first, "saved run is not in test-split order"
    f1 = scores([r["ground_truth"] for r in rows], [r["prediction"] for r in rows])["f1"]
    return [int(r["sample_idx"]) for r in rows], sum(r["latency"] for r in rows) / n, f1


def main():
    _, latency, f1 = haiku_row()
    print(f"Claude Haiku 4.5, reasoning, PT prompt, first {N} PsyScam test messages: "
          f"{latency:.2f} s/msg, F1 {f1:.3f}")


if __name__ == "__main__":
    main()
