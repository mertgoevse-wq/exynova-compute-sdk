# ExyNova — Changelog

## Vulkan-Conv-Kernel für MobileNetV2 (`2026-12-02`)

### Added & Verified
- **GPU gewinnt jetzt auf dem A56 (2.12., Lauf 2):** b1-GPU **103,34 ms Median** = 1,37× vs. scalar (CPU 170,25 ms), b8-GPU **618,59 ms** = 1,54× vs. scalar (CPU 904,59 ms), bei identischem Hash/argmax und ohne Depthwise-Conv in `fallbacks`. Ursachen: Spare-Pool für ~100 Aktivierungs-Buffer, Readback nur für echte Konsumenten (Trace: `read 0,01–0,38 ms`), kein Upload für per Kernel explizit deklarierte Write-only-Bindings; Descriptor-Set-Cache wurde wegen Treiber-SIGSEGV verworfen. Rohdaten: `docs/evidence/device_2026-12-02/run2_*` und `summary_run2.json`.
- **Auf dem A56 gemessen (2.12., vorheriger Lauf):** GPU-Anfrage für MobileNetV2 meldet **keinen Depthwise-Conv** mehr im `fallbacks`-Array (nur `GlobalAveragePool` und `Reshape`), `nodes_gpu=100/102`, Hash und argmax in allen Modi identisch (b1 `0207dc6c3149d3d4`/881, b8 `086db718c181f5d7`/7881). b1-GPU `161,35 ms` best (`0,72×` scalar), b8-GPU `1095,74 ms` (`0,87×`, vorher `1315,5 ms`). Diese Zahlen sind der Stand **vor** dem Overhead-Fix; mit ihm liegt die GPU vorn (Zeile darüber). Rohdaten: `docs/evidence/device_2026-12-02/`.
- **Geprüfte Graph-Verträge:** `tests/test_graph_contract.cpp` prüft pro Kernel die explizite Write-only-Maske (fehlend/umsortiert/außerhalb wird abgelehnt) und den Readback-Filter (GPU-only-Aktivierung wird nicht zurückgelesen, CPU-Verbraucher/Output schon). Die Bench-JSON-Prüfung in `tests/test_onnx_runtime.cpp` rechnet den Median aus den serialisierten `samples` nach. Der Socket-Test des PAPER-Servers liest den POST-Body vor jeder Ablehnung und flusht die Antwort, wodurch der Windows-`WinError 10053`-Flake verschwindet (45 Läufe in Folge grün).
- **Descriptor-Pool-Fix:** Der Vulkan-Graph brach bei Knoten 8 ab, weil der Pool nur 8 Descriptor-Sets hatte; MobileNetV2 hat 102 Knoten. Der Pool ist jetzt für volle Graphen dimensioniert.
- **Depthwise- und Tiling-Kernel:** `conv2d_depthwise_f32.comp` führt die 17 Depthwise-Convs von `mobilenetv2-7.onnx` (54 Conv-Knoten, mit dem Repo-Parser gezählt: `docs/evidence/mobilenetv2_depthwise_count.json`) als eigenen Vulkan-Kernel aus; `conv2d_f32_tiled.comp` erledigt vier Pixel pro Invocation. Die Dispatch-Geometrie liegt als `conv_dispatch` im öffentlichen Header.
- **Host-Beweis statt Behauptung:** `tests/test_conv_kernels.cpp` (ctest) rechnet beide Shader-Indexpfade nach und vergleicht **bit-identisch** mit der skalaren Referenz; `tests/test_vulkan_kernels.py` erzwingt `compile_shaders.py --check` (17 Shader, `glslc` + `spirv-val`) und die Backend-/Runtime-Verdrahtung. Rohdaten: `docs/evidence/vulkan_conv_host_proof_2026-12-02.json`.
- **App reproduziert die CLI (3.12.):** Die frisch gebaute APK wurde auf dem A56 installiert (`adb install -r`), der Bench über den echten Intent-Pfad für b1 und b8 gestartet und `onnx_bench.json` gezogen. Hash, argmax, `nodes_gpu`/`nodes_cpu` und `fallbacks` sind für b1 (`0207dc6c3149d3d4`/881, 100/2) und b8 (`086db718c181f5d7`/7881, 100/2) identisch zur CLI, ohne Depthwise-Conv im Fallback. Rohdaten: `docs/evidence/device_2026-12-02/app_*_bench.json`, `cli_*_run3.json`, `app_vs_cli_2026-12-02.json`. Fallback-Einträge nennen `Conv(depthwise)` / `Conv(group=N)`, asymmetrische Pads bleiben auf der CPU.
- **Aufräumen:** inertes `runnable_today` gelöscht; `onnx_exec` bezieht die Op-Menge aus `onnx_ops.NUMPY_EXECUTOR_OPS` und bricht bei Abweichung beim Import ab.

## ONNX-Reuse, Multimodal-Mesh & verifizierte Geräteantworten (`2026-12-02`)

### Added & Verified
- **Reale ONNX-Modelle (`docs/ONNX_REAL_MODEL_EVIDENCE.md`):** Fremdes `mnist-12.onnx` aus `onnx/models` (26.143 B, opset 12, 12 Knoten) wird geparst, geplant und über den neuen numpy-Referenz-Executor **ausgeführt** (`[1,10]`, finit, Ausgabe-SHA-256 `92fc257d…`). `mobilenetv2-7.onnx` (155 Knoten, 3,54 M Parameter) wird geparst/geplant, aber ehrlich **nicht** ausgeführt (`host_unsupported_ops=["BatchNormalization"]`). Kein On-Device-Executor, `runnable_today=false` bleibt.
- **ONNX-Brücke (`compiler/exynova_compile/onnx_bridge.py`, `tools/exynova_onnx.py`):** Eigener Protobuf-Leser **und** -Schreiber (kein `onnx`/`onnxruntime`), statische Shape-/FLOP-Inferenz, S5E8855-Partitionierung mit `target_pu` vs. `runtime_backend`, deterministisches `.exynn` v1 (Gewichts-SHA-256 + Quell-Byte-Offsets) und Modell-Zoo mit **14 permissiv lizenzierten** Modellen (YOLOX-Nano statt AGPL-YOLOv8, Real-ESRGAN BSD-3, RIFE MIT, HumanSeg als nicht-redistributierbares Geräteasset). **Jeder Plan trägt `npu_executable=false`, `isa_verified=false`, `blocker=BLK-05`.**
- **Destillation (`tools/training/distill_to_npu.py`):** Echter numpy-Trainer (temperaturskalierte KL + MSE) mit gemessenem Lauf: Loss `0,41910 → 0,02276`, Lehrer-Übereinstimmung `85,16 %`, INT8 max. Fehler `0,002355`, Export als gültiges ONNX (opset 17, 9 Knoten, 27.659 B, re-parsed) + `.exynn` (`9/9` strukturell NPU-fähig, GPU-Kernel vorhanden, aber **kein Graph-Executor**: `runnable_today=false`) sowie ein numpy-Referenz-Executor (`onnx_exec.py`, `exec`), der das exportierte ONNX hostseitig numerisch ausführt (`onnx_student_exec.json`, Ausgabe finit). **ORT-Parität nicht gelaufen** (onnxruntime nicht installiert).
- **Multimodal-Mesh (`harness/multimodal/`):** Evidenzbasierte Screenshot-Analyse (Palette, Helligkeit, Kontrast, Sobel-Kanten, 4×4-Layout, Salienz, Tap-Crop), deterministische Regionenvorschläge, Frage-Routing und **konservativer `AnswerVerifier`** (erkennt erfundene OCR-/Objektaussagen, Zahlen- und Farbwidersprüche, fehlende Determinismus). Caption/OCR/Detektor/Segmenter bleiben ohne Modell ehrlich `unavailable`.
- **Prozedurale Kunst & Animation (`tools/art/`, Android-JNI `nativeGenerateArtFrame`):** SHA-256-Seed, fBm-Flow, Aurora-Bänder, Berge, Sterne, Vignette; identische Eingaben → byte-identische PNGs. Python-CLI erzeugt echtes Loop-GIF **32 Frames / 384×384** (`local_artifacts/art/exynova_aurora.gif`, 3,47 MB) und MP4; in der App animiert derselbe Generator als 320×320-Frame-Animation (klar als **prozedural, kein Diffusion-Modell** gekennzeichnet).
- **Android: Tap-to-Inspect & Evidenz-Chat (`MainActivity.java`, `LocalCalcExpert.java`, `exynova_jni.cpp`):** Tippen ins 256×256-Eingabebild misst die Objektregion nativ (Helligkeit, Kanten, dominante Farbe, Detailgrad) und speist den Evidenz-Prompt in den NPU+GPU-Vision-Chat. Ein deterministischer Taschenrechner-Experte groundet einfache Arithmetik vor dem LLM. **Live auf `SM-A566B`: Q&A 4/4 (App) und 4/4 (unabhängige Rubrik)** mit `qwen2.5_3b_v5.exyllm`, greedy, 48 Tokens, sauberem Benchmark-Prompt (`qa_eval_independent.json`).
- **Ehrliche 6-Modus-Messung (`six_mode_bench_latest.json`, 10 Flappy-Frames):** CPU `1,34 tok/s`, GPU `3,56`, NPU `9,7 ms` (`103 ops/s`), CPU+GPU `2,75` (`0,73×`), **GPU+NPU `4,69` (`1,01×`, schnellster LLM-Modus)**, TURBO `3,03` (`0,68×`). Der kooperative CPU+GPU-Matvec lohnt sich auf der speichergebundenen Xclipse 540 **nicht**; das wird nicht schöngerechnet. Die produktive 3-PU-Kette ist GPU-LLM + NPU-Segmentierung + CPU-Evidenz/Orchestrierung.
- **Antwort-Verifikation (`tools/verify_qa_answers.py`):** Unabhängige Rubrik (Paris ohne Lyon-Widerspruch, 96 ohne falsches Produkt, Mars, GPU/NPU-Abgrenzung, Spezial-Token-Check) mit `5/5` eigenen Tests; die App-Scorecard wird bewusst nicht vertraut.
- **Runtime-Paritätsfix (`llm_engine.cpp`):** Die uncommittete Wiederholungsstrafe (`1.10`, dedupliziert) brach die C++↔Python-Parität; zurück auf `1.12` pro Vorkommen im 48-Token-Fenster. `test_repack_uses_actual_v3_quantization` und `test_compile_quality_parity_q4_and_f32` wieder grün.

## Batched Vulkan Prefill, Qwen3.5 Hybrid, NCP-v26 Vector Fix & Phasen 6/9/11/13 Abschluss (`2026-12-02`)

### Added & Verified
- **Batched Multi-Token Vulkan Q4_0 Prefill (`backends/vulkan/shaders/matmul_q4_0_batched.comp`, `VulkanComputeBackend::matmul_q4_0_batched`, `LlmEngine::prefill_tokens_batched`):** Batch-Chunking (`B<=16`) lädt Q4_0-Gewichte & Scales pro Tile nur einmal pro Chunk. Auf `SM-A566B` Xclipse 540 verifiziert: `26/26` `test_vulkan_compute` (`0 failure(s)`, Batched Prefill Parity `max_abs_err=4.768e-07`), 75-Token-Prefill auf `Qwen2.5-0.5B` (`16,97 tok/s`) und `Qwen2.5-3B` (`4,47 tok/s`, `a56_batched_prefill_bench.json`).
- **`--strict-plan` Runtime-Durchsetzung & Per-Matrix Mixed-Quant (`flags & 8`):** `LlmEngine::validate_execution_plan` & `--strict-plan` in `exynova_cli` auf Host & `SM-A566B` verifiziert (`smollm2_v4.exyllm`: `--backend cpu --strict-plan` → Exit `1`, kein Fallback; `--backend gpu --strict-plan` → `24,48 tok/s`); gemischte Layer-/Matrix-Quantisierung (`--layer-quant`) in Compiler (`quant.py`, `pipeline.py`, `core_reader.py`, `gguf_export.py`) und C++ `LlmEngine`.
- **Qwen3.5 Hybrid (`qwen3_5` / `Q35H`, `compiler/exynova_compile/qwen35_runtime.py`) & Tokenizer-Erweiterung (`tokenizer.py`):** 3:1 `GatedDeltaNet` + `GatedAttention` + `Q35H`-Serialisierung (`host_qwen35_hybrid_bench.json`, `Q8_0`-Cosine `0,999091`, `74,91 %` State-Speicherersparnis @32k), sowie SentencePiece-`.model`-, Unigram- (`<0xXX>`), WordPiece- (`##`) und SentencePiece-BPE-Export.
- **S5E8855 NCP-v26 9-Vektor-Fix & Live-APK-Probe (`ncp_v26.py`, `a56_ncp26_vec_fix_probe.json`):** 9-Eintrag-`addr_vec`/`mem_vec` (`u32[8]=addr_idx`), 68B `grp_vec`, 28B `thr_vec`, 16B `llc_vec`, `Buffer[1] len+1`, 48-Bit-`cmdq`-Codec & `build_enn_standard_op_nnc`. Live auf `/dev/vertex10`: NCP-v26-Probes erreichen `VS4L S_GRAPH` → weiterhin `RequestUniqueId v5 Failed, errno(22)` (`isa_verified=False` ehrlich beibehalten).
- **Phase 6/9/11/13 Abschluss:** Streamable-HTTP MCP + ACP (`extensions/acp/`), pure-Python/NumPy zero-GPL `.sf2` SoundFont2 Wavetable Synth + `HarmonoraBridge` (`tools/music/sf2_synth.py`, `harmonora_bridge.py`), `TradeOraPaperServer` Live-Loopback (`integrations/spreadwerk/paper_server.py`), Inno Setup (`installer/windows/exynova.iss`) + Portable Release (`scripts/build_windows_release.ps1` → `SHA256SUMS.txt`) & `DEC-006` (`exynova-compute-sdk` bleibt `PRIVATE` nach Historien-Audit, Serial in `tests/test_desktop_device.py` bereinigt). **Gesamt-Verifikation:** Python `178/178`, Host CTest `7/7`, Host Vulkan `38/38`, A56 Vulkan `26/26`, Rust `8/8`, `exynova-npu` `8/8`, `release_audit` OK.

## Phasen 7, 10, 12, 13 & Universal Master Dossier (`2026-12-02`)

### Added & Verified
- **Phase 7 (`harness/swarm/orchestrator.py`):** `SwarmOrchestrator`, thread-sicheres JSON-`SwarmBoard` (`pending -> running -> verified | failed`), `IndependentVerifier` & strikte Merge-Sperre für nicht verifizierte Aufgaben.
- **Phase 10 (`harness/cross_device/`):** `DeviceIdentity` & HMAC-SHA256 `PairingToken` (TTL + Replay-Cache) sowie authentifizierter `CrossDeviceJobServer` & `CrossDeviceClient` (strict allowlisted Handlers, Checkpoint-SHA-Sync, `401`-Schutz).
- **Phase 12 (`tools/training/`):** `export_sft_jsonl` / `export_dpo_jsonl` mit Secret-/Pfad-Redaction (`verify_redacted_text`) + deterministische A/B `Arena` (`run_arena`, `format_arena_markdown`).
- **Phase 13 (`tools/release_audit.py`, `scripts/install_termux.sh`):** Automatisiertes Zero-GPL-/Hygiene-/SSOT-Release-Audit + Termux/Linux-CLI-Setup-Skript.
- **Universal Dossier (`docs/EXYNOVA_MASTER_DOSSIER.md` & `ROADMAP.md`):** Vollständige, LLM-unabhängige Gesamtzusammenfassung inkl. verifizierter Zahlen, Blocker-Matrix und Aufgabentrennung (Host-only vs. Galaxy A56). **Gesamt-Verifikation:** Python `156/156`, Host CTest `7/7`, Rust `8/8`, `release_audit` OK, SSOT Check OK.

## S5E8855 NCP v26 ABI, Android UI Overhaul, Desktop REA & Roadmap Sync (`2026-12-02`)

### Added & Verified
- **S5E8855 NCP v26 ABI & `exynova-npu` Sync ([ncp_v26.py](compiler/exynova_compile/ncp_v26.py), [NPU_COMPILER_ARCHITECTURE.md](docs/NPU_COMPILER_ARCHITECTURE.md)):** Vector-Strides (`16/36/68/28/16`), `hdr_size==body_offset`, `intrinsic_ver=0x18`, `abi_ver=0x03010100`, `ENNC v211` externes 4096-Byte-aligned `Buffer[1]` (`NPU_BINARY`), `TargetHw=4` & Live-A56-Probe (`RequestUniqueId v5 Failed, errno(22) EINVAL` nach `EFAULT`-Fix, `a56_ncp26_abi_probe.json`) + `ncp_v26_emitter.py` (`8/8` Tests) im eigenständigen Repo `exynova-npu`.
- **Android UI Visual Overhaul (`MainActivity.java`, `FlappyBirdView.java`, `NeonSwarmView.java`, `AndroidManifest.xml`):** `singleTop`, Bottom-Nav-Bar, einheitliche Dark-OLED-Flächen, ExyNova-Logo, ehrliche `Vulkan GPU`-Pille, gefilterte `<s>`-Tokens, vorbelegtes Studio-Vorschaubild, unclipped `FPS`-HUD & Hardware-Telemetry-Card — per Live-Screenshots (`ui_after_tab_0..3.png`) auf `SM-A566B` geprüft.
- **Desktop Phase 5 & Roadmap Sync:** `/api/rea`, `/api/compiler/ncp-emit`, `/api/compiler/export-gguf` + `Compiler & REA Lab` UI (`28/28` Controller/Device-Tests, Desktop-Self-Test `84,01 tok/s`), `ROADMAP.md` & `.exynova/tasks.json` vollständig abgeglichen.

## Clean-Room NCP v26 Emitter, Wave128 Autotuning, KV-Shift & Alle 11 Follow-Ups (`2026-12-02`)

### Added & Hardware-Verified on `SM-A566B`
- **Clean-Room NCP v26 Emitter (`compiler/exynova_compile/ncp_v26.py`, `ncp-emit`):** Erzeugt 200B-`NCP v26`-Binaries (`0x0c0ffee0`/`0xc0dec0de`) im `ENNC v211`-FlatBuffer (`TargetHw=4`). Live-Test auf `/dev/vertex10` in der APK dringt durch `libenn_model.so` bis `VS4L BOOTUP` → `VS4L S_PARAM` → **`VS4L S_GRAPH`** vor und dokumentiert dort ehrlich `RequestUniqueId v5 Failed, errno(14)` (`a56_ncp26_cleanroom_probe.json`, `BLK-05`).
- **A56 Vulkan Wave64 vs. Wave128 Autotuning (`matvec_q4_0_tiled4_w128.comp`, `autotune_q4_workgroup`):** Auf `SM-A566B` mit `0` Fehlern verifiziert: `Wave64` (`313,98 µs`, `2,73×`) schlägt `Wave128` (`395,39 µs`, `2,17×`) bei `4096×1536`; `--workgroup-size auto` liefert `7,28 tok/s` auf `Qwen2.5-0.5B` samt echten sysfs-Takten (`cpu0/4/7_freq_khz`, `gpu_clock=544 MHz`, `gpu_busy=83%`, `a56_thermal_autotune_05b.json`).
- **Sliding-Window KV-Shift (`shift_kv_cache`, FP32 + Q8):** Host-CTest (`80` Tokens bei `max_seq_len=64`) und live auf A56 GPU (`48` Tokens bei `max_seq_len=32`, `kv_shifts=2`, `6,11 tok/s`, `a56_kv_shift_05b.json`).
- **`.exyllm v4 → GGUF v3` (`gguf_export.py`, `export-gguf`), `1.000`-Fälle-Container-Fuzzer (`test_container_fuzz.py`), `SOURCE_DATE_EPOCH` Reproducibility, HTTP `Range`-Resume (`model_manager.py`, `civitai_adapter.py`), `rea` Workflow CLI (`tools/rea_inspect.py`, `apps/cli/exynova_cli.py`) & echter Multi-Provider-HTTP-Dispatch (`test_followups_platform.py`).`

## NPU TFLite Compiler, Hybrid NPU+GPU Executor & Prefix/KV Reuse (`2026-12-02`)

### Added
- **Pure-Python TFLite v3 NPU Subgraph Emitter (`compiler/exynova_compile/npu_tflite.py`):** Erzeugt valide, inspizierbare `TFL3`-FlatBuffer-Subgraphen (`RMSNorm`, `RoPE`, `SwiGLU`, Residual-`ADD`, `GATHER`) mit `--npu-tflite` beim Kompilieren; `executable` bleibt ehrlich `false` (`BLK-05`).
- **Hybrid `.exyllm v4` NPU+GPU Bundler (`bundle_npu_hybrid`, `exynova_compile.py npu-bundle`):** Validiert `.nnc` (`ENNC`) / `.tflite` (`TFL3`) Payloads und bettet sie als `NPU0…` in bestehende `.exyllm v4`-Pakete ein (`plan.npu.status = "packaged"`, `manifest.hybrid_pipeline`, `CORE`/`TOK` byte-identisch, 6 neue Unit-Tests in `tests/test_npu_compiler_bundle.py`). Verifiziert im CLI-End-to-End mit `smollm2_135m_instruct_v4.exyllm` + `fc_npu_v211.nnc` & `build-host\Release\exynova_cli.exe package`.
- **C++ Heterogeneous NPU+GPU Executor (`runtime/include/exynova/heterogeneous_executor.h`, `runtime/src/heterogeneous_executor.cpp`):** Atomare `NPU0`-Extraktion (`extract_v4_npu_segment` inkl. Magic-/Traversal-Check), deterministischer `std::thread`-Overlap-Benchmark (`measure_concurrent_overlap_fn`) und echter ENN-`/dev/vertex10` + Vulkan-GPU Co-Execution-Pfad (`run_heterogeneous_overlap`, kein stiller CPU-Fallback).
- **Prefix/KV-Cache-Reuse in CLI (`tools/exynova_cli.cpp --prompt2`) & CTest (`test_multiturn_prefix_kv_reuse`):** Host (`smollm2_135m_instruct_v4.exyllm`: **`9,05×`**) und **live auf Galaxy A56 Vulkan GPU** verifiziert: **Qwen2.5-0.5B** (`9392,52 ms` → `479,24 ms` bei `35/37` gecachten Tokens = **`19,60×`**) und **Qwen2.5-3B** (`85835,90 ms` → `4001,90 ms` bei `33/35` gecachten Tokens = **`21,45×`**, `1457,17 MB` RSS; `a56_prefix_kv_reuse_{05b,3b}.json`).
- **Android JNI & Live Hybrid-APK-Nachweis auf `SM-A566B`:** `ExyNovaNative.nativeRunHybridV4Json` + Intent-Extra `run_hybrid_bench` (schreibt `hybrid_bench_latest.json` nach `extDir()`); signierte APK (`10.822.361 B`) führte `qwen25_05b_hybrid_npu_gpu.exyllm` live auf dem A56 aus (`NPU0` extrahiert → ENN `/dev/vertex10` open `15,069 ms`, exec `16,341 ms`, `nonzero=true`, `FNV1a=0xf8602fe576a395bb` + Vulkan GPU LLM `785,1 ms` prefill / `2225,7 ms` decode; `overlapped 3018,7 ms` vs. `sequential 2722,3 ms` = ehrlich `0,902×`; `a56_apk_hybrid_v4_npu_gpu.json`, Screenshot `exynova_studio_android.png`).

## 7B auf der A56-GPU, Q8-KV & ehrliche Telemetrie (`2026-12-02`)

### Added
- **Qwen2.5-7B Q4_0 auf der A56-GPU:** 4 Tokens (`0,28 tok/s`, TTFT 25,7 s) und 8 Tokens (`0,24 tok/s`, TTFT 24,5 s), Peak-RSS 1567–1647 MB, Text „ Paris. The capital of Spain is Madrid“. Evidenz: `local_artifacts/evidence/qwen25_7b_a56_gpu_seq_{4,8}tok.json`, der 8-Token-Lauf zusätzlich mit 7 gültigen Telemetrie-Samples (`.telemetry.json`).
- **mmap-Advice:** `--mmap-advice random|normal|sequential` in CLI und C++-Runtime. `MADV_SEQUENTIAL` + `POSIX_FADV_SEQUENTIAL` behebt das 45-Minuten-I/O-Thrashing des 5,4-GiB-7B; Host-Test `test_cli_q8_kv_and_mmap_advice_keep_the_tokens` belegt identische Token für alle Varianten.
- **Q8-KV-Cache:** int8 + eine Scale pro Position, `--kv-q8`; Host-Parität (FP32 884.736 B vs. Q8 224.256 B, identische Token), A56 7B 1.849.344 B / 3B 2.396.160 B / 0.5B 811.008 B, `kv_cache_quant: Q8_0` im JSON.
- **16-Token-Streaming mit file-backed CORE:** 0.5B `5,45 tok/s` (`random`) bzw. `2,64 tok/s` (`sequential`); 3B `0,47 tok/s` (`sequential`) bzw. `0,31 tok/s` (`random`). Die v5-Pakete tragen `manifest.core_emitter.file_backed=true`.
- **Desktop-Rest ausgelagert:** `/api/status`, `/api/adb`, `/api/convert-nnc` in `device_controller.py`/`converter_controller.py`, `INDEX_HTML` als `windows/static/index.html`; Desktop ist eine 354-Zeilen-Composition-Root. 18 neue Controller-/UI-Tests.
- **Desktop-Self-Test ausgelagert:** `windows/desktop_self_test.py` bootet den echten Handler
  auf einem ephemeren Loopback-Port; `exynova_desktop.py` ist von 474 auf 354 Zeilen
  geschrumpft und importiert den Self-Test nur bei `--self-test`.
- **Skill-Katalog vereinheitlicht:** `extensions/skills/builtin/llm-runtime-tuner/SKILL.md`
  ist die einzige Quelle für den Q8-KV-/mmap-Tuner; `skills_state` führt die
  SKILL.md-Skills mit den JSON-Skills zusammen, sodass Desktop und CLI denselben
  Tuner zeigen (11 Skills im Desktop, 6 im CLI-Loader).
- **Evidenzprüfung verschärft:** `verify_evidence()` vergleicht `sampled_peak_rss_mb`
  mit `vmrss_kb_max` aus der verlinkten Telemetrie (Toleranz 1 MB) und meldet fehlende
  Links oder abweichende Sampler-Peaks.
- **UI/App:** ehrlicher Arbeitsindikator mit `m:ss`, Markdown, Copy, Export, Provider-Modus, Live-Telemetrie, Toasts und Shortcuts; `/api/health` und `/api/telemetry` als neue Endpunkte.
- **Telemetrie-Werkzeuge:** toleranter Sampler-Parser (`tools/summarize_a56_attempt.py`) versteht auch alte unquotierte Zeilen; `scripts/a56_sample.sh` liefert gültige JSON-Fragmente; `measure_a56_attempt.sh` lädt den Sampler mit auf das Gerät und legt den Runner im Workspace ab (native adb-Pfadauflösung).

### Changed
- **SSOT:** 8 A56-GPU-Läufe (inkl. 7B) und 18 Runtime-Einträge; `python tools/sync_benchmark_docs.py --check` prüft 26 Evidenz-/Telemetriedateien.
- **Tests:** Gesamtsuite **128/128**, CTest 7/7, C++-Suite 27/27, Cargo 8/8, Desktop-Self-Test PASS.
- **Dokumentation:** README/BENCHMARKS und `PROJECT_STATE.md` beschreiben den 7B-Erfolg und den Advice-Trade-off; die alten Fehlschläge bleiben als Evidenz stehen und werden nicht umgedeutet.

## Streaming-CORE, Desktop-Split & NPU-Lowering-Plan (`2026-12-02`)

- **A56-GPU-Premiere (echte Läufe):** Qwen2.5-0.5B Q4_0 läuft auf der
  Vulkan-GPU des A56 (8 Tokens, `decode 7,69 tok/s`, `peak_rss 454,37 MB`,
  mmap-Gewichte, Evidenz `local_artifacts/evidence/qwen25_0.5b_a56_gpu_8tok.json`);
  Qwen2.5-1.5B ebenfalls (8 Tokens, `decode 2,16 tok/s`, `peak_rss 1130,23 MB`,
  Evidenz `qwen25_1.5b_a56_gpu_8tok.json`). Qwen2.5-3B ebenfalls:
  6 Tokens, `decode 1,24 tok/s`, `peak_rss 1884,97 MB`, Text „ Paris. The capital
  of Spain“, Evidenz `qwen25_3b_a56_gpu_6tok.json`. Damit laufen alle drei
  kleineren Modelle nativ auf der A56-GPU; 7B war zu diesem Zeitpunkt noch offen
  und ist im Abschnitt darüber nachgetragen.
- **NPU-Plan im Compiler:** `compile --npu-plan out.json` schreibt den Plan und
  trägt `manifest.npu_lowering` ein; `read_npu_plan()` lehnt einen Plan mit
  `executable: true` ab, und die Op-IDs sind per Test gegen
  `tools/model_to_nnc.py` geparitet (RSQRT-Korrektur 74 statt 76).
### Added
- **NPU-Lowering-Planer:** `compiler/exynova_compile/npu_lowering.py` zerlegt RMSNorm (MUL/MEAN/ADD/RSQRT/MUL), RoPE (SLICE/NEG/CONCAT/MUL/ADD), SwiGLU (LOGISTIC/MUL ×2) und Embedding (GATHER) in Standard-TFLite-Builtins mit exakten Op-IDs; `LINEAR`/`LM_HEAD`/`ATTENTION` bleiben `vendor_required`, `require_executable=True` wirft `NpuLoweringError` statt ein ausführbares NPU-Blob vorzutäuschen. Plan-JSON mit `format: exynova-npu-plan-1`, Lesen/Schreiben getestet (5 Tests).
- **Desktop-Split:** `windows/exynova_desktop.py` delegiert Chat an `chat_controller.handle_desktop_chat()` (lokale Telemetrie, `.exyllm`-Host-CPU, Provider, Gateway) und Skills an `studio_controller.skills_state()`/`save_user_skills_action()`; der Desktop ist von 1.729 auf ~1.430 Zeilen geschrumpft, 8 neue Controller-Tests, Suite 109/109, HTTP-Self-Test PASS (TinyStories 83,02 tok/s).

### Verified limits
- **ENN-Shell-Probe:** ein synthetisches FC/MLP-ENNC mit `TargetHw=2` lädt in der Shell nicht:
  `/dev/vertex10 rw=NO`, `EnnInitialize = ENN_RET_FAILED (1)`; nur der signierte APK-Kontext führt
  Vendor-HumanSeg auf der NPU aus (`7,03 ms`). Evidenz `local_artifacts/evidence/npu_*_ennc_shell_probe.log`.
  Damit ist die `vendor_required`-Markierung des NPU-Plans gemessen, nicht behauptet.
- **README-Korrektur:** die drei Läufe sind die ersten **mmap/bounded-cache**-GPU-Läufe, nicht die ersten
  GPU-Läufe (ältere 32/4-Token-Läufe existieren); der 0.5B-Lauf ist mit 256-MB-Cache langsamer
  (7,69 vs. 15,07 tok/s) und wird so eingeordnet.

### Changed
- **Follow-ups neu geordnet:** `docs/FOLLOW_UPS.md` nennt den file-backed CORE-Emitter als erledigt (Code + Test), den NPU-Lowering-Plan als neuen Rang 2, den Desktop-Split als weitgehend erledigt und „kleinere Modelle zuerst auf dem A56“ als Rang 4; neue Ideen: Prefix-/KV-Reuse, `.exyllm`→GGUF-Export, Thermik-/Leistungstelemetrie, Container-Fuzzing.
- **Zahlen:** Suite 109/109 (30 SSOT-/Controller-/NPU-Tests), SSOT-Check grün (16 Evidenz-/Telemetriedateien), CTest 7/7, Cargo 8/8.

## Compiler v4 Skalierung, K-Quants & Multi-Provider (`2026-12-01`)

### Added
- **Benchmark-SSOT:** [`benchmarks/ssot_metrics.json`](benchmarks/ssot_metrics.json) bündelt alle verifizierten Messwerte; `python tools/sync_benchmark_docs.py --write/--check` erzeugt und prüft die Tabellen in README (EN + 5 i18n) und BENCHMARKS.md und gleicht 16 Evidenzdateien ab. `tests/test_benchmark_ssot.py` deckt Rendering, Drift, Tamper-Erkennung und die Controller ab (13 Tests).
- **Mehrsprachige READMEs:** primäre englische `README.md` mit Hero-Banner und Sprachumschalter sowie vollständige Übersetzungen unter `docs/i18n/` (DE, FR, ES, ZH-CN, HI).
- **K-Quant-GGUF:** Q4_K, Q6_K und Q5_0 Dequantisierung byte-genau gegen `gguf.quants.dequantize`; echte Q4_K_M-Modelle kompilieren ohne Re-Export. Q5_0 ist nötig, weil das Qwen-Q4_K_M-GGUF Q5_0-Tensoren enthält. Nicht unterstützte K-Typen werden weiterhin explizit abgelehnt.
- **Qwen2.5-0.5B/1.5B/3B/7B v4:** alle aus Q4_K_M-GGUF kompiliert, embedded Tokenizer, eine Datei, Host- und A56-Lauf. 0.5B: 621,46 MiB, 494.032.768 Parameter, Content-SHA `1c0acb4…fe2a9`; 1.5B: 1,44 GiB, 1.543.714.304 Parameter, `2ebbdbec…276de`; 3B: 2,52 GiB, 3.085.938.688 Parameter, `d3ccd178…f0a05`; 7B: 5,39 GiB, 7.615.616.512 Parameter, `50edd0dd…f1602`, Datei-SHA `b8f440a0…04ea1`; Host 0,14 tok/s, A56-CPU 0,07 tok/s; der damalige A56-GPU-Exit-255-Versuch ist überholt und im Abschnitt `7B auf der A56-GPU` als Erfolg nachgetragen.
- **Gesplittete GGUFs:** `-00001-of-00002.gguf`-Familien werden vollständig aufgelöst und Tensor-für-Tensor gemerged; fehlende Shards werden abgelehnt. Das ist der Pfad für das 7B-Q4_K_M (zwei Shards).
- **Streaming-Container:** Header/Manifest/Payload gehen direkt in die Zieldatei, SHA-256 wird inkrementell berechnet, die Verifikation liest CRC32/SHA in Chunks. Kein `BytesIO`-Duplikat und kein 3–4× Speicherpeak mehr.
- **Multi-Provider-Fan-out:** `harness/router/multi_provider.py` mit `split_request`, `ProviderEndpoint`, `MultiProviderCoordinator`, local-first/Privacy-Filter, paralleler Ausführung, Fehlerisolierung und 6 Tests.
- **Öffentliches NPU-Repo:** `https://github.com/mertgoevse-wq/exynova-npu` (Apache-2.0) mit ENNC/NCP-v26-Inspector, TFLite→ENNC-Container-Translator, synthetischen Beispielen, Tests und ehrlichen LiteCore-/App-Kontext-Notizen.

### Fixed
- **GGUF-Orientierung:** zusätzliches `.T` auf bereits `[out,in]`-flat-Tensoren entfernt; Qwen lieferte vorher Kauderwelsch. Regressionstest mit nicht-quadratischer Matrix.
- **Path-Contract:** drei Aufrufer behandelten `check_workspace_path_safe()` als Dict statt als Tupel `(bool, str)` und drehten zusätzlich die Argumente. `/v1/rea/inspect`, `windows/controllers/studio_controller.py` und `providers/civitai_adapter.py` prüfen jetzt korrekt; ein Test erzwingt die Ablehnung außerhalb des Workspace.

### Verified
- **Qwen2.5-0.5B A56:** neueste 32-Token-Läufe GPU **6,36 tok/s**, CPU **1,83 tok/s** → **3,5×**; 737 MiB RSS. Frühere Läufe: 4,65–5,10/2,12–2,14.
- **Qwen2.5-1.5B A56:** neueste 32-Token-Läufe GPU **2,70 tok/s**, CPU **0,76 tok/s** → **3,6×**; 1,63 GiB RSS. Frühere Läufe: 3,25–3,49/0,70. Text kohärent.
- **Qwen2.5-3B A56:** neueste 32-Token-Läufe GPU **1,67 tok/s**, CPU **0,35 tok/s** → **4,8×**; 2,72 GB RSS. Frühere GPU-Läufe: 0,84 kalt/1,65 warm.
- **Tests:** Python **109/109** (29 Compiler inkl. K-Quants/Orientierung/Sharding, 8 Multi-Provider, 30 SSOT/Controller/NPU), CTest **7/7**, öffentliches NPU-Repo **5/5**, `sync_benchmark_docs.py --check` grün.
- **NPU:** Bildmodell im APK-Kontext real (`NPU 12,2 ms, 0,8× vs CPU` im älteren UI-Lauf; aktueller `live_report.json`: `6,46–7,44 ms` NPU vs. `6,48–7,60 ms` CPU); Shell bleibt SELinux-blockiert; LiteCore 1.2 unterstützt S5E8855 nicht. LLM-Lowering bleibt `blocked`, ohne Fake-Erfolg.

## Phase 3.5 — `exynova-compile` & Single-File `.exyllm v4` (`2026-12-01`)

### Added
- **Model Compiler (`compiler/exynova_compile/`):** HF-safetensors-Frontend (BF16/F16/F32, sharded, tied embeddings, Qwen2-QKV-Bias), GGUF-Parser mit Dequant für F32/F16/BF16/Q8_0/Q4_0 (später um Q4_K/Q6_K/Q5_0 ergänzt), typisierte IR, Passes (SwiGLU-Fusion, Quantisierung, FLOP-/Memory-Plan), Backend-Planner (Vulkan/CPU/NPU), Container-Writer, numpy-Referenz und `repack` für v3-Modelle.
- **`.exyllm v4` Runtime:** 40-Byte-Header, JSON-Manifest, Section-Tabelle, 4096-Alignment, Content-SHA-256 über alle Bytes vor dem Trailing-Digest + Datei-SHA-256, CRC32 je Sektion, Streaming-Load des `CORE`-Streams, eingebetteter `ETOK`-Tokenizer und binärer `EXEP`-Plan (`runtime/src/exyllm_package.cpp`, `sha256.cpp`).
- **CLI:** `exynova_cli package <model>` (Plan + Integritätsprüfung), `llm --token-ids`, JSON-Felder `package_v4`, `plan`, `token_ids`, `npu_status`; `exynova compile` / `python tools/exynova_compile.py` (`compile|repack|inspect|verify`).
- **NPU-Paketierung:** `--npu-segments DIR` mit `npu_segments.json`; ENNC/TFL3-Magic-Check, `NPU0…`-Sektionen, Plan-Status `packaged`, `--npu require` ohne Fake-Fallback.
- **Tests:** `tests/test_compiler_compile.py` (23/23) inkl. HF/GGUF-End-to-End, Repack, Cross-Language-Parität, Plan-/FLOP-Wahrheit, Tamper-Erkennung und reproduzierbaren Builds; `test_exyllm_v4` (5/5).
- **Dokumentation:** [`docs/COMPILER.md`](docs/COMPILER.md), ROADMAP Phase 3.5 + NPU-Track, `DEC-005`, aktualisierte SSOT-Matrizen.

### Verified
- **SmolLM2-135M-Instruct** → **148,61 MiB** eine `.exyllm v4` (Quelle 256,60 MiB) in 8 s, SHA-256 `357341…fee25`, 134.515.008 Parameter; Host-CPU 5,6 tok/s; **A56 Vulkan 6,0–7,1 tok/s** (TTFT 700–870 ms, 274 MiB RSS); 64 Token-IDs identisch zum Host. GPU/CPU 0,8–0,94× – ehrlich als kein GPU-Vorteil bei 135M ausgewiesen.
- **NPU bleibt ehrlich blockiert:** Shell-`EnnInitialize` → `ENN_RET_FAILED (1)`, `/dev/vertex10 rw=NO`, NNAPI `0` Acceleratoren, kein NCP-v26-Compiler.

### Fixed
- **FLOPs:** Linear/Head nutzten die Input-Breite als Token-Zahl (`dim`-facher Overcount); jetzt `2·tokens·in·out` (SmolLM2 269,0 statt 63,3 GFLOP/token).
- **Plan-Treue:** `matvec_q8_0_2d` (existiert nicht) → `matvec_q8_0`; Tiled4 nur bei `M>=1536`; Fused-SwiGLU als `matvec_q4_0_batch`; F32 wird nie als GPU beansprucht.
- **Repack:** Quant-Policy aus den echten v3-Flags (Body/Embedding/Head) statt Default-Policy; `--quant` wird bei Repack explizit abgelehnt.
- **Tied Head:** fehlender `lm_head` wird nur bei `tie_word_embeddings=true` aliast (vorher stillschweigend immer), Parameter zählen den Head nicht doppelt.
- **NPU:** `--npu off` bettet keine Payloads ein und meldet `status=none`; >10 Segmente werden abgelehnt statt still abgeschnitten.
- **GGUF:** End-to-End-Fixture mit Tensoren, Token-IDs 0 bleiben erhalten (kein `or 1/2`), Unigram/WordPiece-Tokenizer werden klar abgelehnt.
- `from_hf_tokenizer_json` akzeptiert kleine Vokabulare (Fixture-Tests) statt sie fälschlich abzulehnen.
- **F32-Plan (Audit 2):** F32-Matvecs laufen über `VulkanComputeBackend::matmul` und werden als `matmul`/`GPU_VULKAN` geplant statt fälschlich als CPU-only.
- **Plan-Tabelle (Audit 2):** JSON-Manifest enthält pro Node (`nodes`: op, backend, kernel, layer, flops) und pro Segment (`kernels`); QKV nutzt für Q4_0/Q8_0 `matvec_q4_0_batch`/`matvec_q8_0_batch`. `plan.authoritative=false` benennt den Report explizit als Bericht, nicht als Runtime-Kommando.
- **Tied-Head-Default (Audit 2):** fehlt `tie_word_embeddings` in der Config, gilt HFs Default `true`; nur ein explizites `false` ohne `lm_head` wird abgelehnt.
- **Aufräumen (Audit 2):** ungenutzte Symbole (`MATVEC_OPS`, `SUPPORTED_ARCHITECTURES`, `expected_shape`) entfernt; CLI-Compile/Repack und Stats teilen sich je einen Pfad.
- **CPU-Plan (Audit 3):** `_kernel_for` erhält den gewählten Backend und nennt für CPU-Segmente `matvec_q4_0_cpu`/`matvec_q8_0_cpu`/`matvec_f16_cpu`/`matmul_f32_cpu` statt Vulkan-Einstiegspunkte.
- **Host-Target (Audit 3):** `--target host` ist standardmäßig CPU-only (`gpu_available=false`); `--gpu` plant explizit einen Vulkan-Host. Tests decken CPU-Plan, Host-Default und Host-GPU ab.
- **GGUF-Abdeckung (Audit 3):** zusätzlicher End-to-End-Test mit Q4_0-GGUF-Tensoren (nicht nur Dequant-Unit-Test).
- **Roadmap (Audit 3):** Phase 3.5 heißt nicht mehr „Universal“, sondern „Model Compiler (HF/GGUF, decoder-only)“; der Plan ist explizit `authoritative=false`.
- v4-Header von 36 auf 40 Byte korrigiert (`<4sIIIIQIII`), Section-Bounds-Fehler behoben.

## Unreleased / Phasen 0–3 & Vulkan Wave64 (`2026-12-01`)

### Added
- **Rust Guard Binary (`harness/rust/`):** Globales Rust `1.100.1`-Setup über `rustup default stable`; stdlib-only Crate `exynova-guard` (`check-path`, `redact`, `fingerprint` SHA-256, `permission`, `search`), `8/8 cargo test PASS`, `0 clippy warnings`.
- **ExyNova Core (`harness/`):** 16-Schritte `ExyNovaAgent`, `EventBus`, SQLite+FTS5 `SessionStore` + Checkpoints/Resume, 6-Schichten-`PolicyEngine`, `ContextCompactor`, kontrollierte Coding-Tools (`read_file`, `list_files`, `search_files`, `patch_file`, `write_file`, `run_tests`, `git_status`, `symbol_lookup` über `project_index.py`), `AdaptiveRouter`.
- **16-Provider Engine & DPAPI Auth (`providers/`):** `omniroute`, `antigravity-cli` (`agy.exe`), `openrouter` (+ OAuth PKCE `S256`), `kilo`, `groq`, `nvidia-nim` (40-RPM-Pacer), `orcarouter`, `bazaarlink`, `llm7`, `bynara`, `bluesminds`, `agentrouter` (ohne Spoofing), `gemini-api`, `huggingface`, `custom-http`, `exynova-native`. Windows DPAPI `CredentialStore`.
- **Node v24 MCP Bridge (`apps/node_bridge/exynova-mcp-server.mjs`):** Dependency-freier ESM stdio JSON-RPC MCP-Server (`exynova_list_providers`, `exynova_validate_path`, `exynova_hardware_summary`).
- **Hardened API & CLI (`api/server.py`, `apps/cli/exynova_cli.py`, `scripts/exynova.cmd`):** Bearer-Auth, `Origin`-CSRF-Schutz (`403`), `2 MiB`-Limit, CSP-sandboxed Artifact Viewer, `doctor`, `providers`, `chat`, `code`, `resume`, `benchmark`, `serve`.
- **Vulkan Wave64 Shader #13 (`backends/vulkan/shaders/matvec_q4_0_tiled4.comp`):** `subgroupAdd`-basiertes 4-Row-Tiling (`2.79×` bei `4096×1536` auf `SM-A566B`, `M >= 1536` Dispatch), synchronisiert in [`exynova-kernels`](../exynova-kernels).
- **Tests:** `tests/test_phase0_contracts.py` (7/7), `tests/test_phase1_e2e_harness.py` (3/3), `tests/test_phase2_providers.py` (7/7), Test #16 in `tests/test_vulkan_compute.cpp`.

### Fixed
- **`tools/generate_benchmark_charts.py`:** Hartcodierte Fallback-Zahlen aus `build_llm_chart` entfernt.
- **`tools/exynova_cli.cpp` & `contracts/v1/`:** Phase-0 Ablations-Telemetrie + JSON-Verträge.
