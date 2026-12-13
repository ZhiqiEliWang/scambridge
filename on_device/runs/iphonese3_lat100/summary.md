# iPhone SE (3rd gen): 100-message latency run, 0.6B detector + 0.6B explainer (Q8_0)

## Setup

- **Device and software:** iPhone SE (3rd gen) (iPhone14,6, A15, 4 GB), iOS 27.2 (24B119). Release build of `on_device/ios_app`. llama.cpp b12189, Metal, all layers on the GPU.
- **Run date and power:** 2026-11-07. The phone was on the Mac's USB cable throughout, with Auto-Lock off.
- **Messages:** the first 100 of `messages_729.jsonl` (`-first 100`). They are 47% scam with a median detector prompt of 735 tokens; the full set is 52% scam with a median of 739.
- **Order:** one message at a time. The detector runs, then the explainer, and the next message starts only after both finish. Each launch first runs 3 warm-up messages, which are not counted.
- **Sampling:** as on the server: top_k 20, top_p 0.95, temp 0.6. Max new tokens are 3,072 (detector) and 512 (explainer). The detector's JSON grammar is triggered by `</think>`.
- **Speed-ups:** the prefix cache (`pc`) and an 8-row logits buffer (`o8`); no speculative decoding.
- **Weights:** the paper's fine-tuned checkpoints, quantized on the server. On the server's 729-message eval, the 0.6B detector's F1 is 0.799 with Q8_0, against 0.803 for bf16.

| Run | Weights | Memory mode | Command |
| --- | --- | --- | --- |
| Q8 | Q8_0 | `sequential`: the detector is loaded, run and freed, then the same for the explainer, for every message | `./device.sh watch <dev> log -autorun YES -detector 0.6b -prefixCache YES -nOutputsMax 8 -runTag lat100 -first 100 -weights q8_0 -mode sequential` |

Q8 runs `sequential` because, with both Q8 models loaded, wired memory reaches ~2.9 GB. That is above the A15's Metal working set (2,863 MB), and in the smoke test it made decoding 30% slower.

## Latency, per message (seconds: mean / median / p90)

From `python on_device/summarize_device.py <csv> --messages messages_729.jsonl`:

| Run | n | Detector | Explainer | **Total** | Detector TTFT | Decode tok/s | Peak footprint MB | First 50 / last 50 total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q8_0, sequential | 100 | 21.31 / 20.56 / 28.38 | 3.61 / 3.64 / 4.31 | **24.93 / 24.41 / 32.28** | 0.90 / 0.82 / 1.14 | 30.5 | 550 | 25.1 / 24.7 |

"Total" is detector plus explainer, wall clock. In `sequential` mode it leaves out the two model loads per message, which are in the next table. Counting them, Q8's total is **26.29 / 25.79 / 33.51 s**.

The run had a prompt-token mismatch on 0 of 100 messages. All 100 detector runs parsed on the first attempt, and every generation ended at end-of-turn.

## Loads, memory, heat and power

| | Q8_0, sequential |
| --- | --- |
| Model load per message, detector + explainer (mean) | 0.54 + 0.83 s (p90 0.72 + 1.80 s) |
| Prompt tokens reused from the prefix cache (median) | 0 (a reload empties the cache) |
| System wired memory (mean / max) | 1,726 / 2,011 MB |
| Lowest `os_proc_available_memory` | 1,798 MB |
| App killed by iOS (jetsam) | 0 |
| Thermal state | nominal on all 100 |
| Battery | full throughout |
| Wall clock for the run | 71 min (see the settle note below) |

## Notes

- **Prefix cache.** All 729 detector prompts share their first 604 tokens, but each `sequential` reload empties the cache, so the detector's time to first token is 0.82 s. On the A15 the cache is exact: the reused tokens give the same outputs as a run without it, as the smoke tests showed.
- **Settle waits (Q8 only).** After freeing a model, `sequential` mode waits, without timing it, until most of the model's wired memory is released, for at most 20 s. Loading straight after a free got the app killed with bf16 on this phone.
  - With Q8, the wait before loading the explainer usually ran the full 20 s (mean 14.5 s). The release target was not reached in time, and the load that followed did not get the app killed.
  - The wait is left out of every latency number above. It only explains the longer wall clock.
  - A real app would keep both models loaded where they fit, or tune this wait.
- **Accuracy.** F1 on 100 messages is noisy: 0.745 for Q8, with accuracy 0.720, sampling at temperature 0.6. Accuracy on the full test set comes from the server's 729-message eval of the same GGUFs. These runs measure latency.

## Files

- `iphonese3_0.6b-<weights>+pc+o8.csv`: one row per message, README.md section 4 schema (3 warm-up rows + 100 measured)
- `..._extra.csv`: side columns per message: loads, settle waits, wired memory, prefix reuse, decode steps
- `..._meta_<run>.json`: device, iOS build, llama.cpp build, settings, Metal and offload log lines, memory at each stage
