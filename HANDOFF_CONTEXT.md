# HANDOFF_CONTEXT.md — ExyNova (Universal Agent Harness & Compute SDK)

**Datum:** `2026-12-02T19:30+01:00`
**Stand:** Der frühere Antigravity-Block ist **gebaut, getestet und auf dem A56 verifiziert**. Zusätzlich sind ONNX-Reuse, Destillation, Multimodal-Mesh, Tap-to-Inspect, prozedurale Kunst und ein unabhängiger Antwort-Verifier implementiert.

**Heute verifiziert (A56 `SM-A566B`):**
1. **Host:** `cmake --build build-host --config Release -j 4` grün, `ctest` **7/7**, Python-Suite grün (inkl. 53 neuer Tests), `release_audit`/`sync_benchmark_docs` grün. Zwei vorbestehende Paritätsfehler wurden durch Rücknahme der geänderten Wiederholungsstrafe (`1.12` pro Vorkommen) behoben — nicht durch Teständerung.
2. **APK:** `scripts\build_android_apk.ps1` baut `local_artifacts/ExyNovaHardwareLab-debug.apk` (~12,07 MB), auf dem A56 installiert und gestartet.
3. **Q&A:** `--ez run_qa_eval true --es qa_model qwen2.5_3b_v5.exyllm --ei qa_max_tokens 48` → **App 4/4, unabhängige Rubrik 4/4** (`local_artifacts/evidence/qa_eval_independent.json`). Sauberer Benchmark-Prompt (keine persistierten Skills), deterministischer Taschenrechner-Experte, 3B statt 0.5B.
4. **6-Modus-Matrix:** `--ez run_six_mode_bench true --es six_mode_model qwen2.5_0.5b_v5.exyllm --ei six_mode_frames 10` → CPU `1,34 tok/s`, GPU `3,56`, NPU `9,7 ms`, CPU+GPU `2,75` (`0,73×`), **GPU+NPU `4,69` (`1,01×`)**, TURBO `3,03` (`0,68×`). Der CPU+GPU-Co-op-Matvec ist auf der Xclipse 540 **kein** Gewinn; als negative Messung dokumentiert (`six_mode_bench_latest.json`).
5. **ONNX auf dem Gerät:** `tools/exynova_onnx.py device` kompiliert ONNX nach `.exyndev` (BN-Folding, Constant-Folding, Batch-Override); `runtime/src/onnx_runtime.cpp` führt den Plan auf CPU (NEON/Threads), Vulkan-GPU und als Batch-Split-Hybrid aus. In der App über `nativeRunOnnxBenchJson`/`nativeRunOnnxTurboJson`, in der „Labor“-Karte und per Intent. Gemessen auf dem A56 (Median aus 5 Läufen, 2.12. Lauf 2): MNIST-12 b8 CPU **0,96×** vs. scalar; MobileNetV2 b1 GPU **103,34 ms = 1,37×** vs. scalar (CPU 170,25 ms), b8 GPU **618,59 ms = 1,54×** (CPU 904,59 ms), Hash/argmax identisch, kein Depthwise-Conv im `fallbacks`-Array; ENN-Turbo **1,35×** (90,58 → 67,35 ms, frischer App-Lauf). Details und Grenzen: [`docs/ONNX_DEVICE.md`](docs/ONNX_DEVICE.md). Die Destillation (`student.onnx`) bleibt ein separates Demo-Artefakt; `npu_executable=false` bleibt.
6. **UI:** Tap-to-Inspect misst echte Pixel (Region 128,121: Helligkeit 0,68, Kanten 7 %, `#ddbb88` 64 %); Evidenz geht in den Vision-Chat. Prozedurale Kunst animiert nativ. Screenshots `local_artifacts/evidence/ui_*2026-12-02.png`.

**Nächste Befehle:**
```powershell
$ErrorActionPreference = 'Stop'
cmake --build build-host --config Release -j 4
ctest --test-dir build-host -C Release --output-on-failure
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_android_apk.ps1
adb install -r local_artifacts\ExyNovaHardwareLab-debug.apk
```
**Offen:** (a) semantische Bildmodelle (Caption/OCR/Detektor) als ONNX auf dem A56 kalibrieren und gegen CPU-Referenz messen; (b) lizenzierter S5E8855-Compiler für echte NPU-Ausführung (`BLK-05`); (c) `tools/samsung_sdk_watcher.py --once` periodisch laufen lassen; (d) Produktvideo aus `adb shell screenrecord` + `local_artifacts/tools/brag`; (e) GPU-Conv als getileter FP16-Shader, um die Speicherbandbreite zu senken (aktuell gewinnt die GPU nur bei großen Batches, siehe `docs/ONNX_DEVICE.md` §4).
**Repos:**
- Hauptprojekt: `c:\Users\Win11 Pro\Projects\ExyNova` (`main`, Remote `mertgoevse-wq/exynova-compute-sdk`)
- Öffentliches Kernel-SDK: `C:\Users\Win11 Pro\Projects\exynova-kernels` (`main`)
- Öffentliche NPU-Toolchain: `https://github.com/mertgoevse-wq/exynova-npu` (`master`)

---

## 1. Schnelle Weiterarbeit (Claude Code, Codex, Freebuff, Antigravity)

Pflichtlektüre: [`AGENTS.md`](AGENTS.md) → [`PROJECT_STATE.md`](PROJECT_STATE.md) →
[`ROADMAP.md`](ROADMAP.md) → [`DECISIONS.md`](DECISIONS.md) → [`.exynova/tasks.json`](.exynova/tasks.json).

```powershell
python apps/cli/exynova_cli.py doctor
python -m unittest discover -s tests -p "test_*.py" -v
cargo test --manifest-path harness/rust/Cargo.toml
ctest --test-dir build-host -C Release --output-on-failure
ctest --test-dir "C:\Users\Win11 Pro\Projects\exynova-kernels\build-host" -C Release --output-on-failure
```

**Compiler (neu, Phase 3.5):**

```powershell
# HF-Ordner -> eine .exyllm v4 (Gewichte + Tokenizer + Plan + Hashes)
python tools/exynova_compile.py compile <hf_dir> -o model.exyllm --quant mixed --max-seq-len 1024
# GGUF (F32/F16/BF16/Q8_0/Q4_0/Q4_K/Q6_K; Q4_K_M direkt)
python tools/exynova_compile.py compile model.gguf -o model.exyllm
# bestehendes v3-Modell ohne Requantisierung migrieren
python tools/exynova_compile.py repack alt.exyllm -o neu.exyllm --tokenizer alt.exyllm.tok
python tools/exynova_compile.py inspect model.exyllm
python tools/exynova_compile.py verify model.exyllm
# Ausführen (v3/v4 werden automatisch erkannt)
build-host\Release\exynova_cli.exe llm model.exyllm "Hallo" 32 --backend gpu --json
build-host\Release\exynova_cli.exe package model.exyllm
```

## 2. Verifizierter Stand dieser Session

- **Compiler-Pipeline:** HF-safetensors (BF16/F16/F32, sharded, tied embeddings, Qwen2-Bias) und GGUF-Parser/Dequant (F32/F16/BF16/Q8_0/Q4_0/**Q4_K/Q6_K/Q5_0**) → IR (RMSNorm/RoPE/GQA/SwiGLU, Fusion, FLOP-Plan) → Backend-Plan → `.exyllm v4` (`CORE` + `TOK` + `PLAN` + optionale `NPU*` + Manifest + SHA-256/CRC32). Q4_K/Q6_K/Q5_0 sind byte-identisch zu `gguf.quants.dequantize` (`max_abs_err=0.0`); Q4_K_M-GGUFs laufen direkt.
- **GGUF-Orientierung gefixt:** flat `[out,in]` wurde doppelt transponiert; jetzt `reshape(reversed(dims))` ohne `.T`, Regressionstest vorhanden.
- **Fünf echte Modelle kompiliert:** SmolLM2-135M (148,61 MiB), Qwen2.5-0.5B (621,46 MiB), Qwen2.5-1.5B (1,44 GiB), Qwen2.5-3B (2,52 GiB), Qwen2.5-7B (5,39 GiB, 7,62B Parameter, Content-SHA `50edd0dd…f1602`, Datei-SHA `b8f440a0…04ea1`). Gesplittete GGUFs werden erkannt und gemerged.
- **Parität:** synthetisches HF-Modell → v4 → C++-Runtime liefert exakt die numpy-Referenz-Token `[96,123,126,17,101,100]`; Host- und A56-GPU-Lauf erzeugen dieselben 24 Token-IDs.
- **A56-Messung:** SmolLM2 GPU **6,0–7,1 tok/s** vs CPU 7,52 tok/s (**0,8–0,94×**). Qwen2.5-0.5B GPU **6,36** vs CPU 1,83 (**3,5×**), 737 MiB RSS. Qwen2.5-1.5B GPU **2,70** vs CPU 0,76 (**3,6×**), 1,63 GiB RSS. Qwen2.5-3B GPU **1,67** vs CPU 0,35 (**4,8×**), 2,72 GiB RSS. Frühere Läufe: 0.5B 4,65–5,10/2,12–2,14, 1.5B 3,25–3,49/0,70, 3B 0,84 kalt/0,35. Qwen2.5-7B Host 0,14 tok/s (5,66 GB RSS), A56-CPU 0,07 tok/s (4,95 GB RSS) und **A56-GPU 0,24–0,28 tok/s** (4/8 Tokens, Peak-RSS 1568–1647 MB, Q8-KV, `--mmap-advice sequential`); der frühere Exit-255-Versuch bleibt als Fehlschlag dokumentiert. Alle Texte kohärent; kein erfundener Speedup.
- **Integrität:** manipuliertes Byte wird per SHA-256 abgelehnt; `SOURCE_DATE_EPOCH` erzeugt byte-identische Pakete.
- **Tests (`2026-12-02` aktuell):** Python **178/178** (inkl. S5E8855 NCP-v26 9-Vektor-Fix & 48-Bit-`cmdq`-Codec, Qwen3.5 3:1 Hybrid `GatedDeltaNet`/`GatedAttention`, Unigram/WordPiece/SentencePiece-Tokenizer, `flags & 8` Mixed-Quant, Streamable-HTTP MCP, ACP, `.sf2` SoundFont2 + Harmonora, TradeOra Loopback E2E, Windows Release, Phase-7/10/12/13), Host-CTest **7/7**, Host-Vulkan-Probe **38/38**, `SM-A566B` Vulkan-Compute **26/26 (`0 failures`)**, `cargo` **8/8**, `exynova-kernels` **3/3**, `exynova-npu` **8/8**, `tools/release_audit.py --json` OK, `tools/sync_benchmark_docs.py --check` grün.
- **Neue A56 Live-Benchmarks & `/dev/vertex10` Probe (`2026-12-02`):**
  - **Batched Multi-Token Vulkan Q4_0 Prefill (`matmul_q4_0_batched.comp`, B<=16):** Live auf `SM-A566B` Xclipse 540 (`B=1/4/16` Parity `<=1.526e-05`, `LlmEngine Batched Prefill Parity max_abs_err=4.768e-07`, `a56_batched_prefill_bench.json`, 75-Token-Prompt): **`Qwen2.5-0.5B` `16,97 tok/s` Prefill** (`9,79 tok/s` Decode) und **`Qwen2.5-3B` `4,47 tok/s` Prefill** (`gpu_clock 648 MHz`, `gpu_busy 100%`).
  - **`--strict-plan` Runtime-Durchsetzung:** Auf Host & `SM-A566B` verifiziert (`smollm2_v4.exyllm`: `--backend cpu --strict-plan` bricht mit Exit `1` und `Strict plan violation` ohne Fallback ab; `--backend gpu --strict-plan` liefert `24,48 tok/s`).
  - **NCP-v26 S5E8855 9-Vektor-Layout + Live-APK-Probe (`a56_ncp26_vec_fix_probe.json`):** `ncp26_vec_fix_probe.nnc` & `ncp26_vec_fix_noweight.nnc` (9 `addr_vec`, 9 `mem_vec` mit `u32[8]=addr_idx`, `grp_vec`, `thr_vec`, `llc_vec`, `Buffer[1] len+1`) erreichen in `com.exynova.lab` `VS4L BOOTUP` → `VS4L S_PARAM` → `VS4L S_GRAPH` → weiterhin **`RequestUniqueId v5 Failed, errno(22)`** (`isa_verified=False` ehrlich beibehalten). Standard-Op `enn_add_cpu_hw1.nnc` (`TargetHw=1`) erzeugt im AIDL-Service `enn::model::ModelGraphBuilder::build()`-Crash (`DEAD_OBJECT`).
  - **Qwen3.5 Hybrid (`Q35H`) Host-Benchmark (`host_qwen35_hybrid_bench.json`):** `qwen3_5` 3:1 Gated DeltaNet + Gated Full Attention kompiliert + ausgeführt (`Q8_0` Prefill-Cosine `0,999091`, 32k-Kontext Speicherersparnis **`74,91 %`** durch O(1)-DeltaNet-State; `llama_cpp_available=false`).
  - **Phase 13 Windows Release & Sichtbarkeit (`DEC-006`):** `installer/windows/exynova.iss` + `scripts/build_windows_release.ps1` → `ExyNova-Windows-Portable.zip` + `SHA256SUMS.txt`. `mertgoevse-wq/exynova-compute-sdk` bleibt wegen Alt-Commit `72ac5b9` vorerst `PRIVATE` (`HEAD` in `tests/test_desktop_device.py` bereinigt).
- **Vollständige Übergabe:** Siehe [`docs/EXYNOVA_MASTER_DOSSIER.md`](docs/EXYNOVA_MASTER_DOSSIER.md) für die LLM-unabhängige Komplettanalyse (gemacht/funktioniert/defekt/blockiert + Host-only vs. A56-Aufgaben).
- **A56 Live-Follow-ups (`2026-12-02`):** Prefix/KV-Reuse **0.5B `19,60×`** (`9392,5→479,2 ms`) & **3B `21,45×`** (`85,8→4,0 s`, `1457 MB` RSS); In-APK Hybrid `.exyllm v4` (`NPU0` `/dev/vertex10` `16,34 ms` + GPU `0,902×` Overlap); `--workgroup-size auto` + Thermik/Takt (`7,28 tok/s`, `gpu_clock 544 MHz`, `gpu_busy 83%`); Sliding-Window KV-Shift (`48` Tokens bei `max_seq_len=32`, `kv_shifts=2`, `6,11 tok/s`); ABI-exaktes S5E8855 NCP-v26 `.nnc` (`16/36/68/28/16`, 4096-aligned `Buffer[1]`, `NPU_BINARY`) passiert Pointer/ABI-Checks bis `VS4L S_GRAPH` und scheitert erst dort an `RequestUniqueId v5 Failed, errno(22)` (`a56_ncp26_abi_probe.json`, [`docs/NPU_COMPILER_ARCHITECTURE.md`](docs/NPU_COMPILER_ARCHITECTURE.md)); alle 4 Android-Tabs überarbeitet & per Screenshot (`ui_after_tab_0..3.png`) verifiziert.
- **Benchmark-SSOT & i18n:** `benchmarks/ssot_metrics.json` ist die einzige Zahlenquelle; `python tools/sync_benchmark_docs.py --check` prüft README (EN + DE/FR/ES/ZH-CN/HI), BENCHMARKS und 26 Evidenz-/Telemetriedateien. Der Split-GGUF-Fingerprint hasht jetzt alle Shards (`test_split_gguf_fingerprint_covers_all_shards`).
- **Plan & Metadaten korrigiert (Audit-Runde 1):** FLOP-Formel (`2·tokens·in·out`, SmolLM2 = 269,0 MFLOP/token statt 63,3 GFLOP), Kernelnamen spiegeln den echten Dispatch (`matvec_q4_0_tiled4` nur bei `M>=1536`, sonst `matvec_q4_0`; `matvec_q8_0`; kein GPU-Anspruch für F32), Fused-SwiGLU nutzt `matvec_q4_0_batch`; Repack leitet die Quantisierung aus den v3-Flags ab; tied LM-Head wird nur bei `tie_word_embeddings=true` aliast und nicht doppelt gezählt.
- **Phase 4 ergänzt:** `inference/gguf/llamacpp_adapter.py` (Server-Lifecycle, `/completion`, `/v1/chat/completions`, JSON-Schema→GBNF), `model_manager.py` (kuratierte GGUF-Modelle, SHA-256, Disk-Check), `native.py` (`NativeBridge`, ehrlicher Vergleich). Qwen3.5-4B-Lauf steht noch aus.

## 3. NPU-Wahrheit (nicht überspringen)

- `.exyllm v4` **kann** vorcompilierte ENN-Segmente paketieren (`--npu-segments`, `NPU0…`, `plan.npu.status=packaged`). `--npu require` bricht ohne Segmente ab.
- **Kein Transformer-Lowering auf die NPU:** echte NPU-Ausführung (`TargetHw=4`) benötigt ein NCP-v26-Programm (`cmdq isa`, DMA/LLC) aus Samsungs nicht-öffentlichem Offline-Compiler; ohne ihn existiert kein ausführbares NPU-Programm.
- **A56 im App-Kontext:** ENN 2.3.30 initialisiert im APK; HumanSeg-`.nnc` läuft, UI **NPU 12,2 ms (0,8× vs CPU)** im älteren Lauf; aktueller `live_report.json`: **6,46–7,44 ms NPU vs. 6,48–7,60 ms CPU**. Bildmodelle sind real NPU-beschleunigt.
- **A56 in der Shell:** `EnnInitialize` → `ENN_RET_FAILED (1)`, `/dev/vertex10` `rw=NO` (SELinux/Binder, kein Hardware-Defekt); NNAPI nur `nnapi-reference` (CPU), `accelerator_count=0`.
- **LiteCore 1.2:** öffentlich, Compile-Ziele nur E9955/E9965 (Exynos 2500/2600); S5E8855 fehlt. Kein NCP-v26-Generator für den A56.
- Der Compiler schreibt `npu.status=blocked` samt Begründung in jedes Paket und platziert **keine** Ops auf `NPU_ENN`. GPU-Arbeit wird nie als NPU bezeichnet.
- Nächste Schritte: NPU-1 (ENN im APK-Kontext), NPU-2 (Vendor-Compiler/NCP-Emitter), NPU-3 (Segment-Lowering + numerische Prüfung). Siehe [`ROADMAP.md`](ROADMAP.md#npu-inferenz-track-blk-05-parallel-zu-phase-354).

## 4. Sicherheits- & Lizenzregeln (strikt)

- Niemals Keys aus `~/.cc-providers`, `~/.bluesminds`, `~/.tradeora` oder `.env` lesen/loggen/committen.
- Niemals Header/Client-IDs spoofen (AgentRouter `401` bleibt ehrlich `BLOCKED`).
- Niemals ADB-Seriennummern, `.apk`, `.exyllm`, `.nnc`, `.secrets*` oder `harness/rust/target/` committen.
- Strikte **No-GPL/AGPL**-Regel; llama.cpp wird nur als separater Prozess (MIT) angebunden, nicht gelinkt.
- `.exyllm`-Dateien sind Build-Artefakte und bleiben in `local_artifacts/` (gitignored).
