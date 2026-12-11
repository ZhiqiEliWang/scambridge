# On-device runs

The 0.6B detector and the 0.6B explainer run on real iPhones, one message at a time: detector, then explainer, and the next message starts only after both finish. The messages are the first 100 of the PsyScam test set (`messages_729.jsonl`). The weights are the paper's bf16 checkpoints and their Q8_0 quantization (llama-quantize). Every run uses the prefix cache and an 8-row logits buffer, and none uses speculative decoding. Each folder's `summary.md` has the details.

| Device | Weights | Memory mode | Total per message, s (mean / median / p90) | Detector TTFT, s (median) | Decode tok/s | Thermal state |
| --- | --- | --- | --- | --- | --- | --- |
| iPhone 18 Pro | Q8_0 | both models loaded | **7.32 / 7.04 / 9.30** | 0.05 | 100.5 | nominal |
| iPhone 18 Pro | bf16 | both models loaded | **10.57 / 10.31 / 13.63** | 0.05 | 68.9 | fair from message 12, serious from 39 |
| iPhone SE (3rd gen) | Q8_0 | one model at a time | **24.93 / 24.41 / 32.28** | 0.82 | 30.5 | nominal |

- **SE Q8 model loads:** the SE's Q8 run loads each model for every message, because both Q8 models would exceed the A15's Metal working set. Those loads take 1.4 s per message on average and are not in the totals above; with them, the total is 26.29 / 25.79 / 33.51 s.
- **Accuracy:** it comes from the server's 729-message eval of the same GGUFs, not from these 100 messages. The detector's F1 there is 0.799 with Q8_0 and 0.803 with bf16.

| Folder | Device | Date |
| --- | --- | --- |
| `iphonese3_lat100/` | iPhone SE (3rd gen), A15, 4 GB, iOS 27.2 | 2026-11-07 |
| `iphone18pro_lat100/` | iPhone 18 Pro, A20 Pro, 12 GB, iOS 27.2 | 2026-11-07 (Q8_0), 2026-11-08 (bf16) |
