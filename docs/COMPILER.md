# ExyNova Model Compiler (`exynova-compile`)

**Status:** `implemented` · `host_tested` · `hardware_verified on SM-A566B (GPU)`
· **NPU lowering:** `blocked` (vendor NCP v26 toolchain, evidence below)
**Code:** [`compiler/exynova_compile/`](../compiler/exynova_compile/) ·
**CLI:** `python tools/exynova_compile.py` / `exynova compile`

---

## 1. What it does

`exynova-compile` turns a foreign decoder-only LLM into **one self-contained
`.exyllm` v4 file** that the ExyNova runtime executes without sidecars:

```
checkpoint ──► frontend ──► ExyNova IR ──► passes ──► execution plan ──► .exyllm v4
(HF/GGUF)                  (typed graph)   fusion     (GPU/CPU/NPU)      (one file)
                                           quantization
```

The file contains:

1. **`CORE`** — quantized weights in the v3 object-stream layout, executed by the
   proven Vulkan/CPU kernel library ([`runtime/src/llm_engine.cpp`](../runtime/src/llm_engine.cpp)).
2. **`TOK`** — the complete `ETOK` vocabulary (no `.tok` sidecar).
3. **`PLAN`** — binary `EXEP` execution plan: per-segment backend, node counts,
   FLOPs, target SoC and NPU status.
4. **`NPU0..NPU9`** — optional vendor-compiled `.nnc` payloads (see §6).
5. **Manifest** — JSON metadata: source hash, architecture, quantization,
   tokenizer, graph summary, plan, per-section hashes, compiler version.
6. **Content SHA-256** over every byte before the trailing digest, plus a separately reported **file SHA-256** (prefix + digest) and CRC32 per section. The runtime verifies the content digest; `inspect` prints both so `sha256sum` works on the file.

`CORE` is written last so the runtime streams it to `EOF-32` without copying the
weights a second time.

## 2. Supported inputs

| Source | Detection | Notes |
|---|---|---|
| HuggingFace directory | `config.json` + `*.safetensors` (sharded index supported) | BF16/F16/F32; `tie_word_embeddings`; Qwen2 QKV bias |
| GGUF v2/v3 | `.gguf` | tensor dequant F32/F16/BF16/Q4_0/Q5_0/Q8_0/Q4_K/Q6_K; Q4_K_M mixtures compile directly. Other K-quants are rejected explicitly |
| Existing `.exyllm` v3 | `repack` | byte-identical object stream + embedded tokenizer |

**Architectures:** RMSNorm + NeoX/half-split RoPE + grouped-query attention +
SwiGLU decoders (`llama`, `qwen2`, `mistral`, `smollm2`). Rejected explicitly:
Qwen3 QK-norm, MoE, sliding-window attention, non-SwiGLU activations, RoPE
scaling, custom `head_dim`. The compiler never drops an unsupported feature
silently.

GGUF tensors are read in ggml's `ne0`-fastest order. For `[out, in]` linear
weights the flat bytes are already row-major HF order, so the loader reshapes
with the reversed dims and must **not** transpose again. A non-square
orientation regression test (`test_gguf_end_to_end`) guards this; the earlier
Qwen2.5 gibberish was caused by exactly that extra transpose.

## 3. Quantization

`--quant mixed` (default) = **Q4_0 body + FP16 embedding + Q8_0 output head +
FP32 norms/biases**, matching the configuration already validated on the A56.
Other policies: `q4_0`, `q8_0`, `f16`, `f32`. Block layout is byte-compatible
with the runtime (32-value blocks, scales after packed data).

## 4. Execution plan

The plan is an **auditable report** (`authoritative=false`), not a runtime
command: `LlmEngine` selects Vulkan/CPU when it loads the model. The report
still names the kernels that dispatch actually uses:

* matvec-heavy ops (`LINEAR`, `SWIGLU`, `LM_HEAD`) → `GPU_VULKAN` when the target
  has a Vulkan device, else `CPU_NEON`;
* `RMSNORM`, `ROPE`, `ATTENTION`, `ADD`, `EMBED` → `CPU_NEON`
  (the engine's current hybrid placement);
* Q4_0 uses `matvec_q4_0_tiled4` only when the output width is `M >= 1536`,
  otherwise `matvec_q4_0`; QKV and fused gate/up use `matvec_q4_0_batch` /
  `matvec_q8_0_batch` for Q4_0/Q8_0; F16 uses `matvec_f16`; F32 goes through
  `VulkanComputeBackend::matmul` (`matmul`), not a fictitious CPU-only kernel.
* CPU segments name CPU primitives (`matvec_q4_0_cpu`, `matvec_q8_0_cpu`,
  `matvec_f16_cpu`, `matmul_f32_cpu`), never Vulkan entry points; GPU segments
  name the Vulkan dispatch. `--target host` is CPU-only unless `--gpu` is
  explicit, because this desktop has no Vulkan device.
* the JSON manifest carries a per-node table (`nodes`: id, op, backend, kernel,
  layer, flops) and per-segment `kernels`; the binary `EXEP` plan stores the
  segment ranges and FLOPs used on device.
* FLOPs are `2 · tokens · in_features · out_features`, plus one-position
  attention (`4 · heads · head_dim`); growing KV-cache work is not modelled as a
  fixed per-token number. SmolLM2-135M is **269.0 MFLOP/token**, not a
  tens-of-GFLOP figure.

`exynova_cli package <model>` prints and verifies the plan on device.

## 5. Verified results

| Check | Result |
|---|---|
| Synthetic HF model → v4 → numpy reference vs C++ runtime | identical greedy token IDs `[96,123,126,17,101,100]` |
| SmolLM2-135M-Instruct (BF16, 30 layers) compile | 8 s, 148.61 MiB single file (from 256.60 MiB), 134,515,008 params, 363 plan nodes, 269.0 MFLOP/token |
| Qwen2.5-0.5B-Instruct Q4_K_M GGUF → v4 | 36 s, 621.46 MiB (from 468.64 MiB), 494,032,768 unique params (tied output detected; stored tensor count 630,167,424), 291 nodes, 988.0 MFLOP/token; content SHA `1c0acb4…fe2a9`, file SHA `94f4e5f4…66078` |
| Qwen2.5-1.5B-Instruct Q4_K_M GGUF → v4 | 60 s, 1.44 GiB (from 1.1 GiB), 1.54B params, 339 nodes, 3,087.3 MFLOP/token; content SHA `2ebbdbec…276de`, file SHA `e5eece2e…3a054` |
| **Qwen2.5-3B-Instruct Q4_K_M GGUF → v4** | **2m37s**, **2.52 GiB** (from 1.96 GiB), 3.086B params, 435 nodes, 6,171.7 MFLOP/token; content SHA `d3ccd178…f0a05`, file SHA `f7ebb9de…c7a4cba` |
| **Qwen2.5-7B-Instruct Q4_K_M (2 shards) → v4** | **~9 min**, **5.39 GiB** (4.68 GB source), 7,615,616,512 params, 339 nodes, 14,141.0 MFLOP/token; content SHA `50edd0dd…f1602`, file SHA `b8f440a0…04ea1` |
| Host CPU generation | SmolLM2 24 tokens 5.56 tok/s; Qwen 0.5B 1.67; 1.5B 0.45; 3B 0.25; 7B 0.14 tok/s (4 tokens), all coherent |
| **Galaxy A56 GPU, SmolLM2-135M** | **6.0–7.1 tok/s** over repeated 64-token runs, TTFT 700–870 ms, load 1.27 s (incl. full SHA-256 verify), 274 MiB RSS |
| Galaxy A56 CPU ablation, SmolLM2-135M | 7.52 tok/s → GPU/CPU **0.8–0.94×** (no GPU win at 135M) |
| **Galaxy A56 GPU, Qwen2.5-0.5B** | **6.36 tok/s** (32 tokens), TTFT 0.84 s, 737 MiB RSS |
| Galaxy A56 CPU, Qwen2.5-0.5B | 1.83 tok/s → **3.5× GPU win** |
| **Galaxy A56 GPU, Qwen2.5-1.5B** | **2.70 tok/s** (32 tokens), TTFT 1.50 s, 1.63 GiB RSS |
| Galaxy A56 CPU, Qwen2.5-1.5B | 0.76 tok/s → **3.6× GPU win** |
| **Galaxy A56 GPU, Qwen2.5-3B** | **1.67 tok/s** (32 tokens), TTFT 4.95 s, 2.72 GiB RSS |
| Galaxy A56 CPU, Qwen2.5-3B | 0.35 tok/s → **4.8× GPU win** |
| **Galaxy A56 CPU, Qwen2.5-7B** | **0.07 tok/s** (4 tokens), load 53.7 s, TTFT 116.6 s, **4.95 GB RSS**, coherent `" Paris. The capital"` |
| Galaxy A56 GPU, Qwen2.5-7B | **verified**: 4 and 8 tokens, 0.28/0.24 tok/s, peak RSS 1568–1647 MB, Q8 KV, 256 MB GPU cache, `--mmap-advice sequential`; the earlier exit-255 attempt and the 45-minute no-output run remain documented as failures (cause: `MADV_RANDOM`) |
| v3 baseline (same device, 64 tokens) | 6.3–9.1 tok/s under the same thermal variance; no v4-specific regression attributable |
| `repack` of the 197.4 MB v3 SmolLM2 model | CORE copied byte-for-byte; identical token IDs/text; quantization metadata derived from the v3 flags (Q4 body, F32 embedding, Q4 head) |
| Host/device determinism | 24 generated token IDs identical on Windows CPU and A56 GPU |
| Tamper detection | flipped byte → SHA-256 rejected (C++ + Python tests) |
| Reproducibility | `SOURCE_DATE_EPOCH` set → byte-identical packages |
| GGUF end-to-end | fixture GGUF v3 (F32 and Q4_0 tensors, tied head, BOS id 0) → compile → C++ parity |
| K-quant fidelity | Q4_K, Q6_K and Q5_0 dequant are byte-identical to `gguf.quants.dequantize` on real Qwen tensors (`max_abs_err=0.0`); Q4_K scale/min and Q6_K sign-bias fixtures assert the layout |
| Real Qwen GGUF | Q4_K_M mixture (Q4_K/Q5_0/Q6_K/Q8_0/F32) compiles without re-export; C++ text matches the HF/llama.cpp reference ("Paris. It is the largest city in Europe and home to…") |
| Plan truth | FLOPs and kernels asserted in tests; repack quant flags asserted |
| Sharded GGUF | llama.cpp `-00001-of-00002.gguf` families are resolved and merged tensor-by-tensor; missing siblings and mismatched architecture/version are rejected. 7B Q4_K_M ships as two shards, so this path is required for the 7B goal. |
| Streaming container writer | Header/manifest/payload are written to the temp file with one incremental SHA-256 and one chunked verification pass; no `BytesIO` duplicate, so 3B compiled with the same pipeline and 7B is not blocked by a 3–4× memory peak. |
| Python compiler tests | 34/34 PASS (`tests/test_compiler_compile.py`); full Python suite 128/128, `sync_benchmark_docs.py --check` green |
| C++ v4 tests | 5/5 PASS (`tests/test_exyllm_v4.cpp`) |
| ONNX device path | `ONNX → .exyndev → runtime/src/onnx_runtime.cpp`; MNIST-12 and MobileNetV2-7 produce the same output hash on scalar, CPU and Vulkan GPU (MobileNet: argmax 881, `0207dc6c3149d3d4`). Device numbers and limits: [`docs/ONNX_DEVICE.md`](ONNX_DEVICE.md) |

`GPU/CPU 0.8–0.94×` is reported honestly for SmolLM2-135M: small matvecs are
dominated by Vulkan submit overhead. As the matrix shapes grow, the GPU wins
clearly: **3.5× at Qwen2.5-0.5B**, **3.6× at Qwen2.5-1.5B** and **4.8× at Qwen2.5-3B**, with matching token text. Earlier runs varied with thermals; the persisted 32-token JSON logs are authoritative. The compiler does not invent a speedup; the same Vulkan
kernel set was used for the 0.5B/1.5B/3B Qwen models.

## 6. NPU: what is real, what is blocked

The compiler **can package** ENN segments into the single file:

```bash
python tools/exynova_compile.py compile model/ -o model.exyllm \
  --npu-segments vendor_nnc/     # npu_segments.json + *.nnc (ENNC/TFL3 magic checked)
```

They become `NPU0…` sections and the plan reports `npu=packaged` with payload
hashes. `--npu require` fails compilation instead of pretending.

**Transformer lowering to the NPU is blocked by measured facts:**

1. The only executable NPU format is Samsung ENN `.nnc`. Real NPU execution
   (`TargetHw=4`) requires an embedded **NCP v26** command-queue program
   (`cmdq isa`, DMA/LLC tables) produced by Samsung's proprietary offline
   compiler (`nncontainer-gen` / `NPUC`), which is not public and not on device.
2. Shell-only probes are misleading: in `adb shell` (`u:r:shell:s0`)
   `EnnInitialize` returns `ENN_RET_FAILED (1)` (`/dev/vertex10` is `rw=NO`). In
   a normal APK (`untrusted_app`) ENN initializes and executes a vendor
   HumanSeg `.nnc`; the app reports **NPU 12.2 ms (0.8× vs CPU)**. NPU image
   models therefore work, while arbitrary LLM lowering remains blocked.
3. NNAPI exposes **one device: `nnapi-reference` (CPU)**; `accelerator_count=0`.
   NNAPI is no route to the NPU on this firmware.
4. Samsung's public **Exynos AI LiteCore 1.2** SDK (NPU/graph compilers,
   on-device JIT) lists only **E9955 (Exynos 2500)** and **E9965 (Exynos 2600)**
   as targets. S5E8855 is not a supported target, so it cannot compile NCP v26
   for this device either.

The compiler therefore records `npu.status=blocked` with this reason in every
non-NPU package, keeps `NPU_ENN` out of the op placement, and does **not** label
GPU work as NPU. See the NPU track in [`ROADMAP.md`](../ROADMAP.md).

## 7. Commands

```bash
# compile a HuggingFace directory
python tools/exynova_compile.py compile ./SmolLM2-135M-Instruct \
  -o smollm2.exyllm --quant mixed --max-seq-len 1024

# compile a GGUF (F16/BF16/Q8_0/Q4_0/Q4_K/Q6_K; Q4_K_M works directly)
python tools/exynova_compile.py compile model.gguf -o model.exyllm

# split GGUF: pass shard 1 or the directory; every sibling is required
python tools/exynova_compile.py compile \
  qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf -o qwen7b.exyllm

# migrate an existing v3 model into one file
python tools/exynova_compile.py repack old.exyllm -o new.exyllm --tokenizer old.exyllm.tok

# generate an inspectable TFLite v3 subgraph of NPU-decomposed ops (BLK-05 stays BLOCKED)
python tools/exynova_compile.py compile ./SmolLM2-135M-Instruct \
  -o smollm2.exyllm --npu-tflite smollm2_npu_sub.tflite

# bundle verified vendor .nnc / .tflite payloads into a single hybrid .exyllm v4
python tools/exynova_compile.py npu-bundle smollm2.exyllm model.nnc \
  -o smollm2_hybrid.exyllm --json

# inspect / verify
python tools/exynova_compile.py inspect model.exyllm
python tools/exynova_compile.py verify model.exyllm

# run it (same CLI, v3 and v4 are auto-detected)
build-host/Release/exynova_cli llm model.exyllm "Hello" 32 --backend gpu --json
build-host/Release/exynova_cli package model.exyllm
```

## 8. Known limits / next steps

* K-quant coverage is Q4_K/Q6_K plus Q5_0 (the mixture used by common Q4_K_M
  exports). Q2_K/Q3_K/Q5_K/Q8_K are rejected explicitly, never approximated.
* Qwen 0.5B, 1.5B and 3B are end-to-end verified on the A56 GPU (8 / 8 / 6
  tokens, 7.69 / 2.16 / 1.24 tok/s decode, peak RSS 454 / 1130 / 1885 MB).
  7B is verified on the host and A56 CPU; its A56 GPU path is **not**
  verified (exit 255, no output, 45 min retry telemetry) and the cause is not
  isolated.
* A split GGUF fingerprint hashes every shard
  (`test_split_gguf_fingerprint_covers_all_shards`); the old "first shard only"
  note was stale.
* The CORE object stream is written tensor-by-tensor into `*.core.tmp` and the
  container streams the section from that path (`test_streaming_core_matches_buffered_and_cleans_temp`);
  there is no 5 GB `bytes` object any more.
  The NPU lowering plan is wired into the pipeline/CLI (`--npu-plan`), with a
  13-test guard: it decomposes RMSNorm/RoPE/SwiGLU/Embedding into standard
  TFLite op ids and marks every matmul/attention `vendor_required` until a
  licensed `nncontainer-gen` (NCP v26) run exists; `read_npu_plan()` rejects a
  plan that declares itself executable.
* Per-layer mixed quantization is not yet represented in the object stream
  (uniform body quant + FP16 embedding + Q8_0 head today).
* The plan is explicitly advisory (`authoritative=false`): the runtime still
  chooses GPU when available. A `--strict-plan` runtime mode that enforces the
  recorded placement is a future step.
* CPU plans and host targets use `*_cpu` kernel names; `--gpu` is required to
  plan a host/generic target with a real Vulkan device.
* Tokenizers are byte-level BPE only; SentencePiece/Unigram/WordPiece checkpoints
  are rejected with a clear message until runtime encoding support exists.
* NPU codegen needs either a vendor NCP v26 compiler integration or a verified
  NCP emitter; until then NPU inference is `BLOCKED`, not simulated.
