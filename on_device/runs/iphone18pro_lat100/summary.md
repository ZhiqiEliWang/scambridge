# iPhone 18 Pro: 100-message latency runs, 0.6B detector + 0.6B explainer (Q8_0, bf16)

## Setup

- **Device:** iPhone 18 Pro (iPhone19,2, A20 Pro GPU). The app sees 11,630 MB of RAM, 6,088 MB of it available to the app. The Metal working-set limit is 8,590 MB.
- **Software:** iOS 27.2 (24B119). Release build of `on_device/ios_app`, identical to the build used on the SE. llama.cpp b12189, Metal, all layers on the GPU.
- **Run date and power:** Q8_0 on 2026-11-07, 23:13–23:25, with the phone on a charger. bf16 on 2026-11-08, 11:18–11:36, with the phone unplugged. The phone was linked to the Mac over Wi-Fi, with Auto-Lock off. After the first smoke test it was moved to a cooler spot.
- **Messages:** the same first 100 messages as `../iphonese3_lat100` (`-first 100`), in the same order.
- **Order:** one message at a time. The detector runs, then the explainer, and the next message starts only after both finish. Each launch first runs 3 warm-up messages, which are not counted. The sampling, token limits and grammar are the same as on the server.
- **Both runs:** both models stay loaded (`together`), with the prefix cache (`pc`) and an 8-row logits buffer (`o8`). None uses speculative decoding.
- **Order of the runs:** Q8_0 started after a 10-minute cool-down from an earlier run on the same phone. bf16 ran the next morning, after the app had been deleted and reinstalled, starting from a cool phone.
- **Units:** memory figures from the app are in MiB (2^20 bytes), written "MB" here as in the app's output.

| Run | Weights | Command |
| --- | --- | --- |
| Q8 | Q8_0 | `./device.sh watch <dev> log -autorun YES -detector 0.6b -mode together -prefixCache YES -nOutputsMax 8 -runTag lat100 -first 100 -weights q8_0` |
| bf16 | bf16, the paper's checkpoints as shipped | same, with `-weights bf16` |

## Latency, per message (seconds: mean / median / p90)

From `python on_device/summarize_device.py <csv> --messages messages_729.jsonl`:

| Run | n | Detector | Explainer | **Total** | Detector TTFT | Decode tok/s | Peak footprint MB | First 50 / last 50 total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q8_0, together | 100 | 6.19 / 5.95 / 8.12 | 1.13 / 1.09 / 1.45 | **7.32 / 7.04 / 9.30** | 0.06 / 0.05 / 0.08 | 100.5 | 1,095 | 6.9 / 7.7 |
| bf16, together | 100 | 9.03 / 8.75 / 12.06 | 1.53 / 1.55 / 1.77 | **10.57 / 10.31 / 13.63** | 0.06 / 0.05 / 0.10 | 68.9 | 1,099 | 10.3 / 10.9 |

- **Total:** detector plus explainer, wall clock.
- **Model loads:** none per message. Each model loads once per launch, in 0.06–0.79 s.
- **Correctness checks:** both runs had a prompt-token mismatch on 0 of 100 messages. All 200 detector runs parsed on the first attempt, every generation ended at end-of-turn, and no explainer trace had to be shortened.

## Memory, heat and power

| | Q8_0 | bf16 |
| --- | --- | --- |
| Weights, mapped from the GGUF (per model, from the llama.cpp log) | 604 MB | 1,137 MB |
| App footprint, mean / peak (KV cache 448 MB + compute buffers 64 MB per model) | 1,073 / 1,095 MB | 1,079 / 1,100 MB |
| System wired memory (mean / max) | 4,545 / 5,818 MB | 5,427 / 6,863 MB |
| Lowest `os_proc_available_memory` | 5,049 MB | 5,045 MB |
| App killed by iOS (jetsam) | 0 | 0 |
| Thermal state | nominal on all 100 | nominal for 1–11, fair from 12, serious on 62 of 100 |
| Detector decode tok/s, median | 108 on messages 1–25, 81 on 76–100 | 76 on messages 1–25, 65 on 76–100 |
| Battery | charging, 80% → 85% | unplugged, 90% → 75% (0.15% per message) |
| Wall clock for the run | 12.1 min | 17.5 min |

## Notes

- **The phone slows down under sustained load.** The 100 messages run back to back, as on the SE and the server, and the 18 Pro is fast enough to heat up doing so.
  - Q8 stayed "nominal" throughout, but its decode speed still fell from 108 to 81 tok/s by the last 25 messages.
  - Mean total per message rose from 6.55 to 8.16 s (Q8), first 25 against last 25.
  - A phone checking one message as it arrives would stay near the early, faster numbers. The 100-message means above include the slowdown.
  - The phone was charging during the Q8 run, which adds heat.
- **Prefix cache.** The A20 Pro's GPU uses Metal's tensor kernels (`has tensor = true`).
  - On this GPU, any change in how the prompt is chunked shifts the logits by about 0.02. So the prefix cache matches a run without it only to rounding, not bit for bit as on the SE's A15.
  - It reuses the same 604 detector-prompt tokens per message as on the SE (127 for the explainer), and the detector's median time to first token is 0.04 s.
- **Trace length.** bf16's detector traces are as long as Q8's (+10 ± 18 tokens, SE), so the latency gap comes from decode speed, not from longer outputs.
- **bf16 ran unplugged, and it ran hotter.** Without charging it still reached "serious" from message 39 on. Each token reads about twice as much weight data as with Q8, so the GPU works harder per token. Its battery use, 15% for 100 messages in 17.5 minutes, is the only battery measurement on this phone.
- **Accuracy.** F1 on 100 messages is noisy: 0.743 for Q8 and 0.727 for bf16, with accuracy 0.710 and 0.700. Accuracy on the full test set comes from the server's 729-message eval of the same GGUFs.

## Files

- `iphone18pro_0.6b-<weights>+pc+o8.csv`: one row per message, README.md section 4 schema (3 warm-up rows + 100 measured)
- `..._extra.csv`: side columns per message: wired memory, prefix reuse, decode steps, battery state
- `..._meta_<run>.json`: device, iOS build, llama.cpp build, settings, Metal and offload log lines, memory at each stage
