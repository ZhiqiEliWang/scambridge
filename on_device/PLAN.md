# On-device: ScamBridge on real iPhones

Goal: measure the paper's ScamBridge pipeline (the 0.6B detector, then the 0.6B explainer) on physical iPhones, and
report per-message latency, memory and accuracy. This answers Reviewer A ("no latency or resource measurements ... on
representative consumer hardware (e.g., smartphones)") and Reviewer B ("under what settings the proposed SLMs can be
deployed on a phone").

As run: the first 100 messages of the PsyScam test split, on an iPhone SE (3rd gen, A15, 4 GB) with Q8_0 weights and an
iPhone 18 Pro (A20 Pro, 12 GB) with Q8_0 and the unquantized bf16 weights, iOS 27.2. The app's launch arguments and
behavior are in `ios_app/README.md`; the runs and their summaries are in `runs/`.

The phone runs the app built and launched from Xcode. This is real on-device execution. The Xcode iOS Simulator is
not acceptable: it runs on the Mac's CPU, so its timings describe the Mac.

## 1. The bundle

`on_device/export_bundle.py` builds the bundle on the server; the prompts and grammar are also committed in
`on_device/bundle/`. Copy it to the Mac:

```bash
# on the Mac; -L follows the symlinks so the real GGUF files are copied
rsync -avL <server>:<bundle dir>/ ~/scambridge_ios_bundle/
```

Contents:
- `models/scambridge-detector-0.6b-bf16.gguf` (1.2 GB, Ollama `qwen3_0.6b_psyscam`, the Table 1 checkpoint)
- `models/scambridge-explainer-0.6b-bf16.gguf` (1.2 GB, Ollama `qwen3_0.6b_explainer`)
- `models/scambridge-{detector,explainer}-0.6b-q8_0.gguf`: not made by `export_bundle.py`. Quantize the two bf16 files with llama.cpp's `llama-quantize ... Q8_0` and copy them in under these names, which `-weights q8_0` loads.
- `prompts.json`: system prompts, rendered templates, sampling, the detector JSON schema
- `detector_answer.gbnf`: the grammar for the detector's JSON answer
- `messages_729.jsonl`: `id`, `label`, `message`, `expected_detector_prompt_tokens`

## 2. Mac and phone setup

1. Mac with Apple silicon and the Xcode release that supports iOS 27. Sign in with your Apple ID (Xcode > Settings > Accounts). A free personal team can install on your own phone; the install expires after 7 days.
2. iPhone: Settings > Privacy & Security > Developer Mode on (reboot), connect by cable, trust the Mac.
3. `ios_app/fetch_llama.sh` gets llama.cpp's prebuilt `llama.xcframework` (b12189 for the reported runs).

## 3. App design

### Model and context setup (C API)
- `llama_backend_init()`.
- Load with `llama_model_load_from_file(path, mparams)`: `n_gpu_layers = 99` (Metal), `use_mmap = true`. Check the load log for `bfloat` support on the GPU; if bf16 kernels are unavailable on Metal, record that layers ran on CPU.
- Context: `n_ctx = 4096` (the paper's Modelfile), `n_batch = 512`.
- Keep detector and explainer loaded together when they fit. The SE cannot hold both Q8_0 models in the A15's Metal working set, so it loads, runs and frees each model per message (`-mode sequential`), and the reported latency includes those reloads.

### Prompts (must match the server token for token)
Detector (Ollama renders `think=true` as ` /think` on the user turn):
```
<|im_start|>system\n\n{detector_system}<|im_end|>\n<|im_start|>user\nMessage: {message} /think<|im_end|>\n<|im_start|>assistant\n
```
Explainer (`think=false`: ` /no_think` plus an empty think block):
```
<|im_start|>system\n\n{explainer_system}<|im_end|>\n<|im_start|>user\n<think>{detector_thinking}</think>{detector_json} /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```
Both strings are in `prompts.json`; `\n` is a newline. Tokenize the full string with `llama_tokenize(..., add_special = false, parse_special = true)` so `<|im_start|>` etc. become single special tokens. Check: the detector prompt token count must equal `expected_detector_prompt_tokens` for each message (within 2).

### Generation
- Sampler chain: `top_k(20)` > `top_p(0.95)` > `temp(0.6)` > `dist(seed)`; stop at `<|im_end|>` or EOS.
- Detector: generate freely through `</think>`, then constrain the answer with the grammar (a lazy grammar sampler triggered by `</think>`). This is one decoding pass, which is what a deployed app would do. Fallback if the lazy grammar is unavailable: parse the JSON after `</think>`, retry up to 5 times, default to "benign" after 5 failures, as the paper's evaluator does. Record which mode was used.
- Max new tokens: 3,072 for the detector, 512 for the explainer.
- Prediction = `scam` field of the JSON. Then build the explainer prompt from the trace and the JSON, and generate the explanation.

### Measurements per message
- Detector: prompt tokens, time to first token, output tokens (trace + JSON), decode tokens/s, total wall time.
- Explainer: the same fields.
- `total_s` = detector total + explainer total (wall clock, including tokenization and sampling).
- Memory: app physical footprint after each message (`task_vm_info.phys_footprint` via `task_info(TASK_VM_INFO)`), and `os_proc_available_memory()`.
- `ProcessInfo.processInfo.thermalState`, battery level, timestamp.

## 4. CSV schema (read by `on_device/summarize_device.py`)

`model, message_id, label, phase, det_prompt_tokens, det_ttft_s, det_output_tokens, det_decode_tps, det_total_s,
det_prediction, det_parse_ok, det_attempts, det_raw_output, exp_prompt_tokens, exp_ttft_s, exp_output_tokens,
exp_total_s, exp_text, total_s, phys_footprint_mb, available_memory_mb, thermal_state, battery_level, timestamp`

`phase` is `warmup` for the first 3 messages and `measured` for the rest. `message_id` is the `id` string from
`messages_729.jsonl`. Quote text fields (`det_raw_output`, `exp_text`).

## 5. Run protocol

1. Record the phone state: model and iOS build, battery, Low Power Mode off, other apps closed, screen kept on (`isIdleTimerDisabled = true`).
2. Build in Release configuration (Debug is much slower).
3. Per run: 3 warm-up messages, then the first 100 messages back to back (`-first 100`).
4. Pull the CSVs and summarize:
   ```bash
   python on_device/summarize_device.py runs/<run>/<device>_0.6b-<weights>+pc+o8.csv \
       --messages ~/scambridge_ios_bundle/messages_729.jsonl
   ```

## 6. Pitfalls

- Memory cap per app: iOS limits each app well below the phone's RAM. Try the `com.apple.developer.kernel.increased-memory-limit` entitlement; if the two models still do not fit, run them one at a time and report the reload time.
- bf16 on Metal: check the load log; report if any layer falls back to CPU.
- Heat: compare the first and last measured messages; report thermal state.
- Debug build or attached debugger slows everything; time in Release.
- Do not report Simulator numbers.

## 7. The reported table

The appendix table "On-device deployment", per message on the 100 messages: device, weights, seconds per message
(detector + explainer, plus the two model loads where each model is reloaded for every message), peak memory, F1. Rows:
iPhone SE Q8_0, iPhone 18 Pro Q8_0, iPhone 18 Pro bf16, and Claude Haiku 4.5 (reasoning, PT prompt) on the same 100
messages from the saved API run (`on_device/api_baseline.py`). `bash main_exp_scripts/on_device_deployment.sh`
(`python -m on_device.table`) prints it from the saved runs.
