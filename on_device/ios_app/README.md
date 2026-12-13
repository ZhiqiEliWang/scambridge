# ScamBridge Bench (on-device app)

A SwiftUI app that runs the paper's ScamBridge pipeline (detector, then explainer) on an iPhone with llama.cpp + Metal. It runs the 729 PsyScam test messages one at a time and writes the CSV that `on_device/summarize_device.py` reads. The benchmark protocol is in `on_device/README.md`.

## Layout

| Path | What it is |
| --- | --- |
| `ScamBridgeBench/Engine/LlamaRunner.swift` | llama.cpp C API: load a GGUF (mmap, all layers on Metal), tokenize, generate with top_k 20 > top_p 0.95 > temp 0.6 > dist |
| `ScamBridgeBench/Engine/Pipeline.swift` | prompts from `prompts.json`, the detector's lazy JSON grammar, retry/parse rule, explainer prompt |
| `ScamBridgeBench/Engine/BenchRunner.swift` | warm-up, resumable loop, CSV + side CSV + meta JSON + llama.cpp log |
| `ScamBridgeBench/Engine/DeviceInfo.swift`, `CSV.swift` | memory, thermal, battery; CSV read/write |
| `ScamBridgeBench/App/` | the one-screen UI and launch-argument handling |
| `mac_check/` | runs the same engine on the Mac for correctness only (token counts, grammar, parsing); never for timing |
| `device.sh` | build / install / push bundle / launch / pull results |
| `fetch_llama.sh` | downloads the llama.cpp xcframework used here (b12189); not committed |

## Run it

Prepare the [model bundle](../README.md#1-the-bundle) on the Mac and sign in to Xcode. Run the following commands in Bash from the repository root. Enter the team ID from Xcode and the identifier of the connected iPhone. The first test runs five messages.

```bash
cd on_device/ios_app
./fetch_llama.sh
xcrun devicectl list devices
printf 'Apple development team ID: '
read -r TEAM
printf 'iPhone identifier: '
read -r device
TEAM="$TEAM" ./device.sh build
./device.sh install "${device:?Enter the iPhone identifier}"
./device.sh push "$device" 0.6b
./device.sh console "$device" -autorun YES -detector 0.6b -limit 5 -runTag smoke -exitWhenDone YES
```

In the same shell, run the 100-message bf16 benchmark. The `watch` command resumes after an app termination. Use `launch` for a single launch.

```bash
./device.sh watch "$device" run.log -autorun YES -detector 0.6b -first 100 -prefixCache YES -nOutputsMax 8
./device.sh pull "$device" ./pulled
```

Launch arguments: `-autorun YES`, `-detector 0.6b|1.7b`, `-mode auto|together|sequential`, `-limit N` (measured messages this launch, 0 = all remaining), `-warmup N` (default 3), `-threads N` (0 = performance cores), `-runTag NAME` (write under `Documents/runs/NAME/`), `-exitWhenDone YES` (quit when the run ends, so `console` returns), `-first N` (run only the first N messages of the set, across relaunches; e.g. 100 for a latency run), `-minBattery F` (stop between messages once the phone is unplugged and below F, e.g. `0.2`; default 0 = never), `-weights bf16|q8_0` (default bf16).

Speed-ups, all off by default. Each one that is on is added to the CSV file name (`<device>_<size>+pc+o8+ng4.csv`), so runs with different settings never share a file:

- `-prefixCache YES` (`pc`): keep the K/V of the prompt prefix shared with the previous call (all 729 detector prompts share their first 604 tokens, the explainer prompts about 130) and decode only the rest, as Ollama does between requests on the server. Only positions prefilled in chunks of at least 32 tokens are reused, and the rest is decoded in chunks of at least 32 with the plain run's chunk boundaries: Metal then uses the same matrix-matrix kernels as a full prefill, and on the A15's kernels the outputs are bit-identical to a run without the cache. On GPUs that use Metal's tensor kernels (the Mac's M5), any change in chunking shifts logits by about 0.02, so outputs match only to rounding. A model reload (sequential mode) empties the cache: the first message of each group pays the full prefill. `det_prompt_reused` and `exp_prompt_reused` in the side CSV give the reused tokens per message.
- `-nOutputsMax 8` (`o8`): the context reserves logits for 8 rows instead of 512, since only the last prompt token's logits are used. The compute buffer drops from 309 to 52 MiB per context; outputs are unchanged.
- `-draftK 4` (`ng4`): prompt-lookup speculative decoding. Up to K draft tokens are copied from the most recent earlier occurrence of the current 4-, 3- or 2-gram in the prompt and output; the K+1 rows are decoded in one batch and each row is sampled with the same sampler chain (and grammar), keeping drafts while they equal the sampled token (llama.cpp's sample-and-compare). The sampled sequence has the same distribution as plain decoding, and the random draws are consumed in the same order. Batches of 2 to 5 rows use different Metal kernels than one row, so traces can still diverge by rounding. Side CSV: `det_drafted`, `det_draft_accepted`, `det_decode_tokens` (and `exp_` ones).

## What the app does, exactly

- **Model load.** `llama_model_load_from_file` with mmap and `n_gpu_layers = 99`; context `n_ctx = 4096`, `n_batch = n_ubatch = 512`, f16 KV cache, flash attention left on auto. The GGUFs are the bf16 files as shipped; nothing is converted. The llama.cpp log (saved per launch, and the key lines copied into the meta JSON) shows whether the Metal device has bfloat support and how many layers were offloaded. The token-embedding lookup stays on the CPU in llama.cpp (as on every backend); every transformer layer and the output layer run on Metal.
- **Prompts.** The templates and system prompts in `prompts.json`, filled in one pass, tokenized with `add_special = false, parse_special = true`. At start-up the app tokenizes all 729 detector prompts and refuses to run if any is more than 2 tokens off `expected_detector_prompt_tokens` (they all match exactly).
- **Detector.** One pass: the `<think>` trace is generated freely; the `</think>` token (id 151668) triggers a lazy grammar (`llama_sampler_init_grammar_lazy_patterns`) whose root is `"</think>" space <JSON answer>`, the JSON part being `detector_answer.gbnf`. A token is sampled with the chain and checked against the grammar; if rejected it is resampled from the grammar-constrained distribution (llama.cpp's common sampler and Ollama do the same). If the answer still does not parse (only possible when the trace runs out of tokens before `</think>`), the detector is rerun with a new seed, up to 5 attempts, then the message counts as benign, as in the paper's evaluator. Max new tokens 3,072, capped by what is left of the 4,096 context.
- **Explainer.** `<think>{trace}</think>{json} /no_think` with the empty think block, max 512 new tokens.
- **One message at a time.** Every message, warm-ups included, runs detector then explainer, and the next message starts only after both finish, as a phone would check a message when it arrives. One sequence per context (`n_seq_max = 1`); messages are never batched together. (Within one message, the prompt is prefilled in chunks of up to 512 tokens, as Ollama did on the server, and `-draftK` verifies its draft tokens in one decode call.)
- **Memory modes.** `together` keeps both models loaded (as the server did). `sequential` loads the detector for the message, frees it, then loads the explainer and frees it: 2 model loads per message, timed in the side CSV (`det_load_s`, `exp_load_s`) and not included in the per-message latency columns. `auto` loads the detector, runs one decode, measures its footprint cost and keeps both loaded only if that cost plus the explainer's file size (+500 MB) fits in what is left. The weights Metal wires for the GPU are not counted in `phys_footprint` but do take physical memory: on the 4 GB iPhone SE (3rd gen), loading the second 0.6B model wired ~3 GB and iOS killed the app (jetsam, `vm-pageshortage`), so the SE runs `sequential`.

- **Surviving iOS memory kills (4 GB iPhone SE).** A loaded 0.6B model wires about 1.8 GB of system memory (weights, KV cache, compute buffers). After a model is freed, the app waits (untimed, at most 20 s; `det_settle_s`, `exp_settle_s`) until most of that is released before loading the next model; loading straight after a free got the app killed. Each detector result is also written to `<device>_<size>_pending.jsonl` as soon as it finishes, so if iOS kills the app before the explainer runs, the next launch runs only the explainer for it (`det_from_earlier_launch = 1`). `device.sh watch` relaunches the app after a kill; the CSV makes the run resume.

## Output (in `Documents/runs/[runTag/]`)

- `<device>_<size>.csv`: one row per message, the README.md section 4 schema. `phase` is `warmup` for the 3 warm-up messages run at each launch and `measured` otherwise; resuming skips ids already `measured`. Field notes: `det_ttft_s` is from the first `llama_decode` of the prompt to the first sampled token; `det_decode_tps` = tokens sampled after the first one / time from first token to stop (the same as decode steps per second without `-draftK`); `det_total_s` and `exp_total_s` are wall clock including prompt building, tokenization, sampling and parsing (all attempts for the detector); `phys_footprint_mb` is the larger of the readings after the detector and after the explainer, taken while that model is still loaded; `available_memory_mb` is `os_proc_available_memory()`, the smaller of the two readings.
- `<device>_<size>_extra.csv`: per message, the run id, mode, load group and its size, stop reasons, grammar trigger/resamples, decode times, explainer decode tok/s, model load and settle times (sequential mode), whether the detector result came from an earlier launch, system wired and reclaimable memory, lifetime peak footprint, battery state, Low Power Mode.
- `<device>_<size>_meta_<run>.json`: device, iOS build, llama.cpp build, settings, Metal/offload log lines, load times, memory at each stage, prompt-token check, thermal and battery at start and end.
- `<device>_<size>_llama_<run>.log`: llama.cpp's log (INFO and above).
