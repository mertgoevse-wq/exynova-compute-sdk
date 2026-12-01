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
6. **SHA-256** over the whole package + CRC32 per section.

`CORE` is written last so the runtime streams it to `EOF-32` without copying the
weights a second time.

## 2. Supported inputs

| Source | Detection | Notes |
|---|---|---|
| HuggingFace directory | `config.json` + `*.safetensors` (sharded index supported) | BF16/F16/F32; `tie_word_embeddings`; Qwen2 QKV bias |
| GGUF v2/v3 | `.gguf` | tensor dequant F32/F16/BF16/Q8_0/Q4_0; K-quants rejected explicitly |
| Existing `.exyllm` v3 | `repack` | byte-identical object stream + embedded tokenizer |

**Architectures:** RMSNorm + NeoX/half-split RoPE + grouped-query attention +
SwiGLU decoders (`llama`, `qwen2`, `mistral`, `smollm2`). Rejected explicitly:
Qwen3 QK-norm, MoE, sliding-window attention, non-SwiGLU activations, RoPE
scaling, custom `head_dim`. The compiler never drops an unsupported feature
silently.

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
| Host CPU generation | 24 tokens, coherent text, 5.56 tok/s |
| **Galaxy A56 GPU** | **6.0–7.1 tok/s** over repeated 64-token runs, TTFT 700–870 ms, load 1.27 s (incl. full SHA-256 verify), 274 MiB RSS |
| Galaxy A56 CPU ablation | 7.52 tok/s → GPU/CPU **0.8–0.94×** (no GPU win at 135M) |
| v3 baseline (same device, 64 tokens) | 6.3–9.1 tok/s under the same thermal variance; no v4-specific regression attributable |
| `repack` of the 197.4 MB v3 SmolLM2 model | CORE copied byte-for-byte; identical token IDs/text; quantization metadata derived from the v3 flags (Q4 body, F32 embedding, Q4 head) |
| Host/device determinism | 24 generated token IDs identical on Windows CPU and A56 GPU |
| Tamper detection | flipped byte → SHA-256 rejected (C++ + Python tests) |
| Reproducibility | `SOURCE_DATE_EPOCH` set → byte-identical packages |
| GGUF end-to-end | fixture GGUF v3 (F32 tensors, tied head, BOS id 0) → compile → C++ parity |
| Plan truth | FLOPs and kernels asserted in tests; repack quant flags asserted |
| Python compiler tests | 23/23 PASS (`tests/test_compiler_compile.py`) |
| C++ v4 tests | 5/5 PASS (`tests/test_exyllm_v4.cpp`) |

`GPU/CPU 0.8–0.94×` is reported honestly: for a 135M model with small matvecs
the Vulkan submit overhead dominates, and the A56's GPU clock varies under
sustained load. GPU helps larger FFN shapes (Qwen2.5-0.5B: 2.14×, as documented
in `PROJECT_STATE.md`); the compiler does not invent a speedup.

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
2. On the connected A56 (Android 17), `EnnInitialize` currently returns
   `ENN_RET_FAILED (1)` from a shell process (`/dev/vertex10` exists, `rw=NO`),
   so even packaged segments cannot be executed there right now.
3. NNAPI exposes **one device: `nnapi-reference` (CPU)**; `accelerator_count=0`.
   NNAPI is no route to the NPU on this firmware.

The compiler therefore records `npu.status=blocked` with this reason in every
non-NPU package, keeps `NPU_ENN` out of the op placement, and does **not** label
GPU work as NPU. See the NPU track in [`ROADMAP.md`](../ROADMAP.md).

## 7. Commands

```bash
# compile a HuggingFace directory
python tools/exynova_compile.py compile ./SmolLM2-135M-Instruct \
  -o smollm2.exyllm --quant mixed --max-seq-len 1024

# compile a GGUF (F16/BF16/Q8_0/Q4_0 tensors)
python tools/exynova_compile.py compile model.gguf -o model.exyllm

# migrate an existing v3 model into one file
python tools/exynova_compile.py repack old.exyllm -o new.exyllm --tokenizer old.exyllm.tok

# inspect / verify
python tools/exynova_compile.py inspect model.exyllm
python tools/exynova_compile.py verify model.exyllm

# run it (same CLI, v3 and v4 are auto-detected)
build-host/Release/exynova_cli llm model.exyllm "Hello" 32 --backend gpu --json
build-host/Release/exynova_cli package model.exyllm
```

## 8. Known limits / next steps

* K-quant GGUF dequantization (Q4_K/Q6_K) is not implemented; the compiler
  refuses those tensors instead of approximating.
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
