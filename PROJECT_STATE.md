# ExyNova — Aktueller Projektstand (`PROJECT_STATE.md`, SSOT)

**Stand:** `2026-12-02T02:05+01:00` · **Aktive Phase:** `Phasen 0–3 abgeschlossen · Phase 3.5 Compiler v4 für Qwen2.5-0.5B/1.5B/3B/7B (alle auch A56 GPU) verifiziert · Q8-KV-Cache + mmap-Advice · K-Quant-GGUF (Q4_K/Q6_K/Q5_0) · NPU-Bildmodelle im App-Kontext live, NPU-LLM BLOCKED (BLK-05)`

## 1. Abgeschlossene & verifizierte Bausteine

- **Phase 0 (`done`):** Forensischer Audit, `contracts/v1/` (7 Schemas + Security-Validator), erweiterte `exynova_cli`-Ablation, alle SSOT-Dokumente.
- **Entscheidungen:** `DEC-001` (Hybrid-Monorepo), `DEC-002` (16-Provider-Katalog), `DEC-003` (Phasen 1–4 zuerst), `DEC-004` (Qwen3.5-4B auf Abruf), **`DEC-005` (Single-File-Compiler `.exyllm v4` + ehrlicher NPU-Status)**.
- **Phase 1 (`host_tested`):** `harness/` (16-Schritte-Agent, SQLite+FTS5, PolicyEngine, ContextCompactor, ToolRegistry, symbol_lookup, AdaptiveRouter) + Rust `exynova-guard.exe`.
- **Phase 2 (`host_tested`):** 16 Provider, DPAPI CredentialStore, OpenRouter PKCE, Node v24 MCP-Server; Live-`/models`: openrouter 469, kilo 461, orcarouter 214, bazaarlink 139, huggingface 98, llm7 87, bynara 47, nvidia-nim 30, antigravity-cli 20, exynova-native 6.
- **Phase 3 (`hardware_verified`):** gehärteter `127.0.0.1` Control-/Artifact-Server, unified CLI, Wave64 Vulkan-Kernel #13 (`matvec_q4_0_tiled4`, `2.79×` bei `4096×1536` auf A56), Fake-Fallbacks aus den Chart-Tools entfernt.
- **Phase 3.5 — `exynova-compile` (`hardware_verified`, GPU):** HF-safetensors- und GGUF-Frontend → typisierte IR → Passes (SwiGLU-Fusion, Quantisierung, FLOP-/Memory-Plan) → Backend-Plan (Vulkan/CPU/NPU) → **eine** `.exyllm v4`-Datei (CORE + TOK + PLAN + optionale NPU-Payloads + Manifest + SHA-256/CRC32). `repack` migriert bestehende v3-Modelle byte-identisch. Q4_K/Q6_K/Q5_0 werden byte-genau dequantisiert; echte Q4_K_M-GGUFs kompilieren ohne Re-Export. Siehe [`docs/COMPILER.md`](docs/COMPILER.md).
- **GGUF-Orientierungsfix (`done`):** ggml-flat `[out,in]` wurde fälschlich ein zweites Mal transponiert. Der Loader reshaped jetzt mit `reversed(dims)`; ein Nicht-Quadrat-Regressionstest schützt den Fix. Qwen2.5-0.5B/1.5B liefern danach kohärenten Text und identische Tokenfolgen zum Referenzpfad.
- **Multi-Provider-Fan-out (`host_tested`):** `harness/router/multi_provider.py` teilt explizite Listen auf, wählt pro Teilaufgabe ein Provider-/Modellpaar (local-first, Privacy-Constraints), führt sie parallel aus und isoliert Fehler; 6 Tests.

## 2. Compiler-Evidenz (`2026-12-01`)

| Prüfung | Ergebnis |
|---|---|
| Synthetisches HF-Modell → v4 → numpy-Referenz vs. C++-Runtime | identische Greedy-Token `[96,123,126,17,101,100]` |
| SmolLM2-135M-Instruct (BF16) → `q4_0` mixed | **8 s**, **148,61 MiB** eine Datei (Quelle 256,60 MiB), 134.515.008 Parameter (tied head einmal gezählt), SHA-256 `357341…fee25` |
| Host-CPU-Lauf | SmolLM2 24 Tokens kohärent, **5,56 tok/s**; Qwen 0.5B 12 Tokens **1,67 tok/s**; Qwen 1.5B 12 Tokens **0,45 tok/s** |
| **Qwen2.5-0.5B Q4_K_M → v4** | **36 s**, **621,46 MiB** (Quelle 468,64 MiB), 494.032.768 Parameter, 291 Nodes, 988,0 MFLOP/token, SHA-256 `1c0acb4…fe2a9` |
| **Qwen2.5-1.5B Q4_K_M → v4** | **60 s**, **1,44 GiB** (Quelle 1,1 GiB), 1.543.714.304 Parameter, 339 Nodes, 3.087,3 MFLOP/token, Content-SHA `2ebbdbec…276de`, Datei-SHA `e5eece2e…3a054` |
| **Qwen2.5-3B Q4_K_M → v4** | **2 m 37 s**, **2,52 GiB** (Quelle 1,96 GiB), 3.085.938.688 Parameter, 435 Nodes, 6.171,7 MFLOP/token, Content-SHA `d3ccd178…f0a05`, Datei-SHA `f7ebb9de…c7a4cba` |
| **Qwen2.5-7B Q4_K_M (2 Shards) → v4** | **~9 min**, **5,39 GiB** (Quelle 4,68 GB), 7.615.616.512 Parameter, 339 Nodes, 14.141,0 MFLOP/token, Content-SHA `50edd0dd…f1602`, Datei-SHA `b8f440a0…04ea1` |
| **Qwen2.5-7B Host/A56** | Host CPU **0,14 tok/s**, 5,66 GB RSS, TTFT 67,0 s; A56 CPU **0,07 tok/s**, 4,95 GB RSS, TTFT 116,6 s; **A56 GPU verifiziert:** 4 Tokens **0,28 tok/s** (TTFT 25,7 s), 8 Tokens **0,24 tok/s** (TTFT 24,5 s), Peak-RSS 1568–1647 MB, Q8-KV, 256 MB GPU-Cache, `--mmap-advice sequential`; Text „ Paris. The capital of Spain is Madrid“ |
| **mmap-Advice (neu)** | `MADV_RANDOM` auf dem 5,4-GiB-7B deaktivierte Read-Ahead und erzeugte 45 min I/O-Thrashing ohne Token. `MADV_SEQUENTIAL` + `POSIX_FADV_SEQUENTIAL` machten denselben Lauf in **62 s** mit 8 Tokens fertig. 0.5B: `random` **5,45** vs. `sequential` **2,64 tok/s**; 3B: `random` **0,31** vs. `sequential` **0,47 tok/s** (file-backed CORE, Q8-KV, 16 Tokens). |
| **Qwen2.5-3B A56** | GPU **1,67 tok/s**, CPU **0,35 tok/s** → **4,8×**; TTFT 4,95 s; 2,72 GiB RSS; Text kohärent |
| **Gesplittetes GGUF** | `-00001-of-00002.gguf`-Familien werden erkannt, alle Geschwister geprüft und Tensor-für-Tensor zusammengeführt; fehlende Shards oder Architektur-/Versions-Mismatch werden klar abgelehnt. 7B Q4_K_M liegt genau so vor. **Der Quell-Fingerprint hasht jetzt alle Shards** (Name + Bytes in stabiler Reihenfolge); `test_split_gguf_fingerprint_covers_all_shards` belegt, dass ein manipulierter zweiter Shard den Fingerprint ändert. |
| **Streaming-Container** | Schreibt Header, Manifest und Payload direkt in die Zieldatei mit inkrementellem SHA-256; Verifikation liest CRC32/SHA in 4-MiB-Chunks. Kein `BytesIO`-Duplikat mehr, 3B lief damit durch. |
| **Qwen 0.5B A56 GPU** | **6,36 tok/s** (32 Tokens), TTFT 0,84 s, 737 MiB RSS |
| **Qwen 0.5B A56 CPU** | **1,83 tok/s** → **3,5× GPU-Vorteil** |
| **Qwen 1.5B A56 GPU** | **2,70 tok/s** (32 Tokens), TTFT 1,50 s, 1,63 GiB RSS |
| **Qwen 1.5B A56 CPU** | **0,76 tok/s** → **3,6× GPU-Vorteil**; GPU gewinnt mit größeren Matrizen klar |
| K-Quant-Treue | Q4_K/Q6_K/Q5_0 byte-identisch zu `gguf.quants.dequantize` auf echten Qwen-Tensoren (`max_abs_err=0,0`), inkl. Q4_K-Scale/Min- und Q6_K-Sign-Bias-Tests |
| **Galaxy A56 GPU** (`smollm2_v4.exyllm`) | **6,0–7,1 tok/s** über wiederholte 64-Token-Läufe, TTFT 700–870 ms, 274 MiB RSS, Load 1,27 s inkl. SHA-256; die A56 taktet unter Last sichtbar herunter |
| A56 CPU-Ablation | 7,52 tok/s → GPU/CPU **0,8–0,94×** (ehrlich: kein GPU-Vorteil bei 135M) |
| v3-Baseline gleiches Gerät | 6,3–9,1 tok/s unter derselben thermischen Varianz; kein v4-spezifischer Rückschritt nachweisbar |
| `repack` des 197,4-MB-v3-Modells | CORE byte-identisch, identische 8 Token-IDs/Text, 189,02 MiB eine Datei; Quant-Metadaten (Q4-Body, F32-Embedding, Q4-Head) jetzt aus den v3-Flags abgeleitet |
| Host/Device-Determinismus | 24 generierte Token-IDs auf Windows-CPU und A56-GPU identisch |
| Integrität | manipuliertes Byte → SHA-256-Ablehnung (C++ + Python) |
| Reproduzierbarkeit | `SOURCE_DATE_EPOCH` → byte-identische Pakete |

## 3. NPU — gemessener Blocker (BLK-05)

- `.exyllm v4` kann **ENN-Segmente paketieren** (`--npu-segments`, ENNC/TFL3-Magic, `NPU0…`-Sektionen, Hashes, Plan-Status `packaged`). `--npu require` bricht ohne Segmente ab — kein stiller Fallback.
- **Transfomer-Lowering auf die NPU ist nicht möglich**, solange Samsungs proprietärer Offline-Compiler für **NCP v26** (`cmdq isa`, DMA/LLC-Tabellen) fehlt; ohne ihn gibt es kein ausführbares NPU-Programm.
- Im **App-Kontext** (`untrusted_app`) initialisiert ENN 2.3.30 erfolgreich; die Hardware-Lab-App führt `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` aus und meldet im älteren UI-Screenshot **NPU 12,2 ms (0,8× vs CPU)**; der aktuelle `live_report.json` misst **6,46–7,44 ms NPU vs. 6,48–7,60 ms CPU**. Bildmodelle laufen also real auf der NPU.
- Aus einer **Shell** (`u:r:shell:s0`) liefert `EnnInitialize` **`ENN_RET_FAILED (1)`** (`/dev/vertex10` existiert, `rw=NO`); das ist eine SELinux-/Binder-Grenze, kein Hardware-Defekt. NNAPI meldet **nur `nnapi-reference` (CPU)**, `accelerator_count=0`.
- **Samsung Exynos AI LiteCore 1.2** ist öffentlich, unterstützt als Compile-Ziele aber nur **E9955 (Exynos 2500)** und **E9965 (Exynos 2600)**, nicht S5E8855; Host-Tools nur x86_64-Linux. Kein NCP-v26-Generator für den A56.
- Der Compiler schreibt diesen Status mit Begründung in jedes Paket (`plan.npu.status=blocked`), platziert **keine** Ops auf `NPU_ENN` und bezeichnet GPU-Arbeit nie als NPU.

## 4. Test-Nachweise (alle nach dem letzten Edit ausgeführt)

- `python -m unittest discover -s tests -p "test_*.py"`: **`128/128 PASS`** (inkl. 34 Compiler-Tests: HF, GGUF-F32/Q4_0/Q4_K/Q6_K/Q5_0, Sharding, Orientierung, Repack, CPU-/GPU-Plan, NPU; 6 Multi-Provider-Tests; weitere SSOT-/Controller-/NPU-Tests)
- `python tools/sync_benchmark_docs.py --check`: **grün** — SSOT, alle 7 Docs-Tabellen (README + 5 i18n + BENCHMARKS) und 26 Evidenz-/Telemetriedateien stimmen überein
- Standalone-NPU-Repo: **`5/5 PASS`** (`local_artifacts/exynova-npu-repo`, öffentlich)
- `cargo test --manifest-path harness/rust/Cargo.toml`: **`8/8 PASS`**
- `ctest --test-dir build-host -C Release --output-on-failure`: **`7/7 PASS`** (inkl. `test_exyllm_v4`)
- `exynova-kernels` `ctest --test-dir build-host -C Release`: **`3/3 PASS`**
- `SM-A566B` `test_vulkan_compute`: **`0 failure(s)`** (`MatVec Q4_0 Tiled4 4096×1536` `306.64 µs`, `2.79×`)
- **A56 `exynova_cli package smollm2_v4.exyllm`:** SHA-256 auf dem Gerät verifiziert, Plan `nodes=363 segments=182 npu=blocked`, FLOPs 269,0 M/token
- **Neu (`2026-12-02`, Compiler & Hybrid Runtime):**
  - `compiler/exynova_compile/npu_tflite.py`: reiner Python `TFL3`-FlatBuffer-Emitter (`emit_npu_tflite_subgraph`, `--npu-tflite`) für zerlegte NPU-Builtins (`RMSNorm`, `RoPE`, `SwiGLU`, `Residual ADD`, `Embed GATHER`, `executable=False`, `BLK-05` ehrlich blockiert) + `npu-bundle` CLI (`bundle_npu_hybrid`) bündelt validierte `ENNC`/`TFL3`-Segmente als `NPU0…` in `.exyllm v4` (verifiziert an `smollm2_135m_instruct_v4.exyllm` + `fc_npu_v211.nnc` → `npu_status="packaged"`).
  - `runtime/src/heterogeneous_executor.cpp` + `exynova_jni.cpp` + `MainActivity.java`: `extract_v4_npu_segment`, `measure_concurrent_overlap_fn`, `run_heterogeneous_overlap` (`/dev/vertex10` ENN + Vulkan GPU ohne CPU-Fallback), `nativeRunHybridV4Json` & APK-Intent `run_hybrid_bench`; Prefix/KV-Reuse CLI `--prompt2` auf Host (`smollm2_135m_instruct_v4.exyllm`: `9,05×`) und **live auf A56 Vulkan GPU verifiziert**: `Qwen2.5-0.5B` `9392,52 ms` → `479,24 ms` (`35/37` gecachte Tokens = **`19,60×`** Prefill-Speedup, `a56_prefix_kv_reuse_05b.json`) sowie `Qwen2.5-3B` `85835,90 ms` → `4001,90 ms` (`33/35` gecachte Tokens = **`21,45×`** Prefill-Speedup, `1457,17 MB` Peak-RSS, `a56_prefix_kv_reuse_3b.json`).
  - **Clean-Room NCP v26 Emitter + Live-Hardware-Probe (`ncp_v26.py`, `ncp-emit`):** Emittiert den S5E8855-ABI-konformen 200-Byte-NCP-v26-Header (`intrinsic_ver=0x18`, `abi_ver=0x03010100`, Vector-Strides `16/36/68/28/16`, `hdr_size==body_offset`, `unique_id=0`, `rq_vec_sz=0`) im `ENNC`-v211-Container mit externem 4096-Byte-aligned `Buffer[1]` (`NPU_BINARY`, `TargetHw=4`). Live in der APK auf `SM-A566B` erreicht er `NpuUserDriver::OpenSubGraph` → `VS4L BOOTUP` → `VS4L S_PARAM` → **`VS4L S_GRAPH`** und wechselt durch den exakten ABI-Fix von `errno(14) EFAULT` auf **`RequestUniqueId v5 Failed, errno(22) EINVAL`** (`a56_ncp26_abi_probe.json`, Doku in [`docs/NPU_COMPILER_ARCHITECTURE.md`](docs/NPU_COMPILER_ARCHITECTURE.md)); das grenzt `BLK-05` exakt auf die proprietäre `cmdq isa`-Mikrocode-Semantik ein (`isa_verified=False`).
  - **Android Studio UI Overhaul & Desktop Phase 5 (`2026-12-02`):** Alle 4 Tabs der Android-App (`ExyNovaHardwareLab-debug.apk`, `singleTop`, Bottom-Nav-Bar, Dark-OLED-Design, ehrliche `Vulkan GPU`-Pille, gefilterte `<s>`-Tokens, vorbelegtes Studio-Bild, unclipped `FPS`-HUD, Hardware-Telemetry-Card) auf `SM-A566B` per Vorher/Nachher-Screenshots verifiziert; Desktop um `/api/rea`, `/api/compiler/ncp-emit`, `/api/compiler/export-gguf` + `Compiler & REA Lab` erweitert (`ROADMAP.md` & `.exynova/tasks.json` aktualisiert).
  - **Alle 11 Follow-Ups implementiert & getestet:** Wave64 vs. **Wave128** Vulkan-Autotuning (`a56_vulkan_wave64_vs_128.log`: `Wave64` `313,98 µs` schlägt `Wave128` `395,39 µs` auf `4096×1536`, `0 failures`; `exynova_cli --workgroup-size auto` → `a56_thermal_autotune_05b.json` `7,28 tok/s` + CPU/GPU-Takte `gpu_clock=544 MHz`, `gpu_busy=83%`), **Sliding-Window KV-Shift** (`shift_kv_cache` in FP32/Q8: `test_sliding_window_kv_shift` `80` Tokens bei `max_seq_len=64` + **live A56**: `48` Tokens bei `max_seq_len=32`, `kv_shifts=2`, `6,11 tok/s`, `a56_kv_shift_05b.json`), **`.exyllm v4 → GGUF v3` Export** (`gguf_export.py`, `export-gguf`), **1.000-Fälle-Container-Fuzzer** (`test_container_fuzz.py`), **Reproducible Builds** (`SOURCE_DATE_EPOCH` ohne Host-Pfad-Leak), **HTTP `Range`-Resume Downloads** (`model_manager.py`, `civitai_adapter.py`), **REA-Workflow CLI/Markdown** (`tools/rea_inspect.py`, `apps/cli/exynova_cli.py rea`), und **echter Multi-Provider-HTTP-Dispatch** (`tests/test_followups_platform.py`).

- **Tests & Live-A56-Verifikation (`2026-12-02` abschließend):**
  - `python -m unittest discover -s tests -p "test_*.py"`: **`178/178 PASS`** (`ncp_v26`, `Qwen3.5`, Unigram/WordPiece/SPM, Mixed-Quant, MCP HTTP, ACP, `.sf2`+Harmonora, TradeOra Loopback E2E, Windows Release, Phase-7/10/12/13).
  - `ctest --test-dir build-host -C Release`: **`7/7 PASS`**, `build-host/Release/test_vulkan_probe.exe`: **`38/38 PASS`**, `cargo test`: **`8/8 PASS`**, `exynova-npu`: **`8/8 PASS`**, `tools/release_audit.py --json`: **`ok: true`**, `tools/sync_benchmark_docs.py --check`: **grün**.
  - **`SM-A566B` Batched Vulkan Q4_0 Prefill (`matmul_q4_0_batched.comp`, `test_vulkan_compute` `26/26`, `0 failure(s)`):** 75-Token-Prompt auf A56 (`a56_batched_prefill_bench.json`): **`Qwen2.5-0.5B` `16,97 tok/s` Prefill** (`9,79 tok/s` Decode), **`Qwen2.5-3B` `4,47 tok/s` Prefill** (`gpu_busy 100%`, `gpu_clock 648 MHz`), `LlmEngine Batched Prefill Parity max_abs_err=4.768e-07`.
  - **`--strict-plan` Runtime + `S5E8855` NCP-v26 Probe:** `--strict-plan` live auf `SM-A566B` (`cpu` Exit `1` ohne Fallback, `gpu` `24,48 tok/s`); `ncp26_vec_fix_probe.nnc` / `noweight.nnc` erreichen `VS4L S_GRAPH` → ehrlich weiterhin `RequestUniqueId v5 Failed, errno(22)` (`isa_verified=False`, `a56_ncp26_vec_fix_probe.json`).
  - **Phase 13 & GitHub-Sichtbarkeit (`DEC-006`):** `installer/windows/exynova.iss` + `scripts/build_windows_release.ps1` → `ExyNova-Windows-Portable.zip` + `SHA256SUMS.txt`. `mertgoevse-wq/exynova-compute-sdk` bleibt gemäß `DEC-006` `PRIVATE` (`72ac5b9` enthielt ADB-Serial in Alt-Historie; `HEAD` in `tests/test_desktop_device.py` bereinigt).

## 5. Nächste Schritte

1. **Skalierung:** Qwen2.5-7B läuft jetzt auch auf der A56-GPU (8 Tokens, 0,24 tok/s, 1568 MB Peak-RSS). Der frühere 45-Minuten-Lauf ohne Token ist als Fehlschlag dokumentiert; die Ursache war `MADV_RANDOM`, nicht fehlender RAM. Der file-backed CORE-Emitter ist implementiert und mit 0.5B/3B auf dem A56 gemessen (16 Tokens, `peak_rss_mb`, `tok/s`, Telemetrie). Nächster Hebel: Prefix-/KV-Reuse und GPU-Autotuning, nicht weitere 7B-Grundlastläufe.
2. **NPU-Track:** App-Kontext ist für Bildmodelle verifiziert; ein NCP-v26-Emitter bleibt ohne Vendor-Compiler blockiert. Nächster sinnvoller Schritt ist ein lizenzierter `nncontainer-gen`-Lauf, dessen Ausgabe der öffentliche Inspector prüft.
3. **Phase 4:** Multi-Provider-Router an echte Cloud-/Lokal-Adapter anschließen; die Callable-Schicht und Fehlerisolierung stehen, Provider-Streaming/Retry ist noch nicht verdrahtet.
4. **Phase 5:** Android/Windows-UI auf v4-Compiler, K-Quant-Downloads und Multi-Provider-Status umstellen.

## 6. A56-GPU-Läufe (`2026-12-02`)

- **Qwen2.5-0.5B Q4_0 auf Vulkan GPU:** 8 Tokens, `decode 7,69 tok/s`,
  `peak_rss 454,37 MB`, Text „ Paris. It is the largest city in“;
  `used_vulkan_gpu: true`, `mmap_weights: true`;
  Evidenz `local_artifacts/evidence/qwen25_0.5b_a56_gpu_8tok.json`.
- **Qwen2.5-1.5B Q4_0 auf Vulkan GPU:** 8 Tokens, `decode 2,16 tok/s`,
  `peak_rss 1130,23 MB`, Text „ Paris, and the capital of France is“;
  Evidenz `local_artifacts/evidence/qwen25_1.5b_a56_gpu_8tok.json`.
- **Qwen2.5-3B Q4_0 auf Vulkan GPU:** 6 Tokens, `decode 1,24 tok/s`,
  `peak_rss 1884,97 MB`, Text „ Paris. The capital of Spain“;
  Evidenz `local_artifacts/evidence/qwen25_3b_a56_gpu_6tok.json`.
- **Qwen2.5-7B Q4_0 auf Vulkan GPU (neu):** 8 Tokens, `decode 0,24 tok/s`,
  `peak_rss 1567,66 MB`, TTFT 24,5 s, Q8-KV (1.849.344 B), 256 MB GPU-Cache,
  `--mmap-advice sequential`, Text „ Paris. The capital of Spain is Madrid“;
  Evidenz `local_artifacts/evidence/qwen25_7b_a56_gpu_seq_8tok.json` und
  `.telemetry.json` (7 Samples). Der 4-Token-Lauf (0,28 tok/s) bestätigt das.
- **16-Token-Streaming mit file-backed CORE:** 0.5B `5,45 tok/s` (`random`,
  451,73 MB) bzw. `2,64 tok/s` (`sequential`, 280,29 MB); 3B `0,47 tok/s`
  (`sequential`, 1845,16 MB) bzw. `0,31 tok/s` (`random`, 1814,56 MB).
- **Folge:** alle vier Qwen-Größen laufen nativ auf der A56-GPU. Als Nächstes:
  den NPU-Plan gegen einen lizenzierten `nncontainer-gen` diffen und Prefix-/KV-
  Reuse für die 7B-Prompt-Kosten bauen.

## 7. Multimodal & ONNX-Reuse (`2026-12-02`)

**Status:** `host_getestet` (ONNX-Brücke, Destillation, Mesh, Kunst) · `hardware_verified` (A56 Q&A, Tap-Evidenz, 6-Modus-Matrix) · NPU-Ausführung weiterhin `blockiert (BLK-05)`

- **ONNX-Import ohne Fremdabhängigkeit:** `compiler/exynova_compile/onnx_bridge.py` liest und schreibt ONNX-Protobuf selbst, inferiert statische Shapes/FLOPs und ordnet jeden Knoten einer *Ziel-PU* plus einem *heute lauffähigen* Backend zu. `.exynn` v1 trägt SHA-256 und Quell-Byte-Offsets. `tools/model_zoo/known_models.json` listet 14 Modelle mit geprüfter Lizenz (Apache-2.0/MIT/BSD-3; HumanSeg als nicht-redistributierbares Geräteasset).
- **Gemessener Destillationslauf:** `Loss 0,41910 → 0,02276`, Lehrer-Übereinstimmung `85,16 %`, INT8 max. Fehler `0,002355`, ONNX opset 17 (9 Knoten, 27.659 B), `.exynn` `9/9` strukturell NPU, GPU-Kernel vorhanden; der Graph-Executor (`.exyndev`) liegt in `runtime/src/onnx_runtime.cpp`, die NPU-Ausführung bleibt mit **`npu_executable=false`, `isa_verified=false`** durch `BLK-05` blockiert. Host-Ausführung über `tools/exynova_onnx.py exec` (`onnx_student_exec.json`, Ausgabe finit, SHA-256 `12060d3f…`). ORT-Parität nicht gelaufen (Paket fehlt).
- **Multimodal-Mesh:** deterministische Pixel-Evidenz + Frage-Routing + `AnswerVerifier`; semantische Slots ohne Modell `unavailable`. Berichtsschema `exynova.multimodal.mesh/1`.
- **A56 Q&A (`qwen2.5_3b_v5.exyllm`, greedy, 48 Tokens):** App `4/4`, unabhängige Rubrik `4/4` (`local_artifacts/evidence/qa_eval_independent.json`). Ursachen der früheren 2/4- und 3/4-Läufe waren (a) persistierte Projekt-Skills im Systemprompt („Wave64“-Halluzination), (b) fehlende Arithmetik-Groundung und (c) das schwächere 0.5B-Modell. Alle drei sind adressiert.
- **6-Modus-Matrix (A56, 10 Flappy-Frames, `six_mode_bench_latest.json`):** CPU `1,34 tok/s`, GPU `3,56`, NPU `9,7 ms`/`103 ops/s`, CPU+GPU `2,75` (`0,73×`), **GPU+NPU `4,69` (`1,01×`)**, TURBO `3,03` (`0,68×`). Kooperativer CPU+GPU-Matvec ist auf der speichergebundenen Xclipse 540 kein Gewinn; das bleibt als negative Messung dokumentiert. Der schnellste ehrliche LLM-Pfad ist GPU+NPU.
- **Android:** Tap-to-Inspect misst die Tippregion nativ (Helligkeit/Kanten/Farbe/Detail) und groundet den Vision-Chat; `LocalCalcExpert` groundet Arithmetik deterministisch; prozedurale Kunst wird nativ erzeugt und animiert (320×320). APK `12,07 MB`, alle Screenshots unter `local_artifacts/evidence/ui_*2026-12-02.png`.
- **Grenzen:** Ohne Caption-/OCR-/Detektor-ONNX-Modell keine semantischen Bildlabels; ohne lizenzierten S5E8855-Compiler keine NPU-Ausführung beliebiger ONNX-Graphen. Beides wird im UI und in den Plänen ausdrücklich benannt.
