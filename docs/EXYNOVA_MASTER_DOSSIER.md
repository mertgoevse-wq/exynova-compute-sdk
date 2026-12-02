# ExyNova — Master Project Dossier & Universal LLM Handoff

> **Zweck dieses Dokuments:** Vollständige, eigenständige Architektur-, Evidenz-, Blocker- und Aufgabenreferenz für **ExyNova**. Kann 1:1 an **Claude Code**, **Freebuff**, **Codex**, **ChatGPT**, **Gemini** oder ein anderes KI-System übergeben werden, um sofort faktenbasiert, ohne Kontextverlust und ohne Zahlen zu erfinden weiterzuarbeiten.

---

## 1. Projekt-Identität, Tech-Stack & GitHub-Repositories

- **Ziel:** Entwicklung von ExyNova vom hardwarenahen Compute-SDK (Samsung Exynos 1580 / `S5E8855` mit **Xclipse 540 Vulkan GPU** + **Samsung ENN 2.3.30 NPU** `/dev/vertex10`) zu einer vollständigen, modellunabhängigen, multimodalen KI-Agentenplattform mit eigenem Harness, Compiler (`.exyllm v4`), Desktop/Web Studio und nativer Android-App.
- **Tech-Stack:** Python `3.14`, C++20 / Vulkan 1.3 Compute (SPIR-V via `glslc`) / Samsung ENN C++-ABI, Rust (`exynova-guard`), Node.js v24 MCP-Bridge, Android Java/JNI (`NDK 27.2.12479018`).
- **3 GitHub-Repositories:**
  1. `mertgoevse-wq/exynova-compute-sdk` (`main`, **PRIVATE**) — Haupt-Monorepo (`C:\Users\Win11 Pro\Projects\ExyNova`).
  2. `mertgoevse-wq/exynova-kernels` (`main`, **PUBLIC**) — Öffentliches C++/Vulkan-Compute-SDK (`C:\Users\Win11 Pro\Projects\exynova-kernels`).
  3. `mertgoevse-wq/exynova-npu` (`master`, **PUBLIC**) — Eigenständiger ENNC/NCP-v26-Inspektor, TFLite→ENNC-Translator & S5E8855-ABI-Emitter (`local_artifacts/exynova-npu-repo`).

---

## 2. Was vollständig gebaut & verifiziert funktioniert

### A) `exynova-compile` & `.exyllm v4` Compiler-Pipeline (`compiler/exynova_compile/`)
- **Frontends:** HuggingFace `safetensors` (`BF16`/`F16`/`F32`, Sharding, Tied Embeddings, Qwen2 QKV-Bias) und GGUF v2/v3 (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`/`Q5_0` — byte-identisch zu `gguf.quants.dequantize`, Multi-Shard Split-GGUFs `-00001-of-00002.gguf` inkl. All-Shard-Fingerprint).
- **Verbindliche Compiler-Invarianten:**
  - *GGUF-Orientierung:* Tensoren werden als `[out, in]` geladen (`flat.reshape(tuple(reversed(dims)))`), **kein** zusätzliches `.T` (abgesichert durch Nicht-Quadrat-Test).
  - *Quant-Parität:* K-Quant-Dequant (`Q4_K`/`Q6_K`/`Q5_0`) bleibt byte-identisch zu `gguf.quants.dequantize` (`max_abs_err=0.0`).
  - *Sharding:* `-00001-of-00002.gguf`-Familien werden vollständig aufgelöst; alle Shards fließen in `_fingerprint_path` ein (ein älteres lokales 7B-Artefakt vor dem Fix trägt noch den alten Source-Fingerprint).
  - *Tied-Head:* Erkannt über gesampelte Zeilen, einfach in der Parameterzahl gezählt; separat quantisierter Head bleibt im Container erhalten.
- **Verifizierte Compiler-Artefakte (`.exyllm v4`):**
  - `SmolLM2-135M-Instruct` (BF16 SafeTensors, `148,61 MiB`, `134.515.008` Params)
  - `Qwen2.5-0.5B-Instruct` (Q4_K_M GGUF, `621,46 MiB`, `494.032.768` unique Params / tied Head, Content-SHA `1c0acb4…fe2a9`, File-SHA `94f4e5f4…66078`)
  - `Qwen2.5-1.5B-Instruct` (Q4_K_M GGUF, `1,44 GiB`, `1.543.714.304` Params, Content-SHA `2ebbdbec…276de`, File-SHA `e5eece2e…3a054`)
  - `Qwen2.5-3B-Instruct` (Q4_K_M GGUF, `2,52 GiB`, `3.085.938.688` Params, Content-SHA `d3ccd178…f0a05`, File-SHA `f7ebb9de…c7a4cba`)
  - `Qwen2.5-7B-Instruct` (2 GGUF-Shards, `5,39 GiB`, `7.615.616.512` Params, Content-SHA `50edd0dd4f5698d4c3ea881bd3aeb102ce6993109955ecb8c9ed55f6b71f1602`, File-SHA `b8f440a0799af309cdb4f6360b347b5c00908ec1a20d1ed112b76bb333d04ea1`)
- **Single-File-Container `.exyllm v4`:** `TOK` (byte-level BPE) + `PLAN` (`EXEP`) + `CORE` (file-backed Streaming, zero `BytesIO`-Duplikat) + optionale `NPU0…`-Payloads (`npu-bundle`) + Content-/File-SHA-256 + pro-Sektion CRC32 (256-Entry-LUT).
- **NPU-Tooling:**
  - `--npu-plan` (`npu_lowering.py`): Zerlegt elementweise Ops (`RMSNorm`, `RoPE`, `SwiGLU`, `ADD`, `GATHER`) ehrlich und markiert `LINEAR`/`LM_HEAD`/`ATTENTION` als `vendor_required`.
  - `--npu-tflite` (`npu_tflite.py`): Erzeugt inspizierbare TFLite-v3-Subgraphen (`TFL3`, `executable=False`).
  - `npu-bundle` (`pipeline.py`): Bettet validierte `.nnc`/`TFL3`-Modelle als `NPU0…` in `.exyllm v4` ein (`plan.npu.status="packaged"`).
  - `ncp-emit` (`ncp_v26.py`): Clean-Room-Emitter für `S5E8855` `NCP v26` (`200B`-Header, Strides `16/36/68/28/16`, `intrinsic_ver=0x18`, `abi_ver=0x03010100`) in extern 4096-Byte-aligned `ENNC v211` (`NPU_BINARY`, `TargetHw=4`, `isa_verified=False`).
- **Export, Fuzzing & Reproduzierbarkeit:**
  - `export-gguf` (`gguf_export.py`): Exportiert `.exyllm v4` zurück nach GGUF v3 (`F32`/`F16`/`Q8_0`/`Q4_0` + Tokenizer) mit verifiziertem Roundtrip.
  - `SOURCE_DATE_EPOCH`: Normalisiert Zeitstempel und `source.path`-Basenames für byte-identische Builds über verschiedene Pfade.
  - `tests/test_container_fuzz.py`: **1.000** deterministische Header-/Offset-/CRC32-Mutationen → ausschließlich `ContainerError`, 0 Abstürze.

### B) C++ Runtime, Vulkan Xclipse 540 GPU & Live Galaxy A56 Messwerte
- **Vulkan GPU Autotuning (`backends/vulkan/`):** Wave64 (`matvec_q4_0_tiled4.comp`) vs. Wave128 (`matvec_q4_0_tiled4_w128.comp`), live auf `SM-A566B` bei `4096×1536` (`0 failures`): Scalar `858,28 µs` vs. **`Wave64` `313,98 µs` (`2,73×`)** vs. `Wave128` `395,39 µs` (`2,17×`), `max_abs_err = 3.052e-05`; `autotune_q4_workgroup()` wählt `Wave64`.
- **Echte Qwen2.5-Benchmarks auf `SM-A566B` (`benchmarks/ssot_metrics.json`):**
  - `Qwen2.5-0.5B`: **6,36 tok/s** GPU vs. 1,83 CPU (`3,5×`), 737 MB RSS (ältere/Autotune-Läufe: 4 Tokens `15,07`, `mmap`+`Q8-KV` `7,28–7,69 tok/s`, `449–456 MB` RSS).
  - `Qwen2.5-1.5B`: **2,70 tok/s** GPU vs. 0,76 CPU (`3,6×`), 1,63 GB RSS (`mmap`: `2,16 tok/s`, 1130 MB).
  - `Qwen2.5-3B`: **1,67 tok/s** GPU vs. 0,35 CPU (`4,8×`), 2,72 GB RSS (`mmap`+`Q8-KV`: `1,24 tok/s`, 1885 MB).
  - `Qwen2.5-7B` (`5,39 GiB`, 7,62B Params): Host CPU `0,14 tok/s` (`5,66 GB`), A56 CPU `0,07 tok/s` (`4,95 GB`; `load_ms=53686,09`, `ttft_ms=116604,43`; mmap-CPU-RSS `1,35–1,38 GiB` disk-gebunden), **A56 Vulkan GPU `0,24–0,28 tok/s`** (`1568–1647 MB` Peak-RSS über `--kv-q8` (`1.849.344 B` KV; `0.5B`: `811.008 B`, `3B`: `2.396.160 B`), `256 MB` GPU-Cache, `64 MiB` Row-Chunked Matvec & `--mmap-advice sequential`, kohärenter Text). Frühere 7B-GPU-Fehlschläge (Exit 255 in `qwen7b_a56_gpu.json` bzw. 45-min `MADV_RANDOM`-Thrashing in `qwen25_7b_a56_gpu_4tok.telemetry.json`) bleiben als Evidenz dokumentiert; `MADV_SEQUENTIAL` + `POSIX_FADV_SEQUENTIAL` behebt das Thrashing.
- **Sister `.nnc`-Zoo & ENN `2.3.30` (`tools/nnc_inspect.py --sister-zoo`):** **5/5** `ex8845` (A55), `Rose` & `Santa` `.nnc`-Modelle laufen live auf `/dev/vertex10` (`HumanSeg 6,34–6,46 ms`, `SID 56,38 ms`, `aiUPSCALER 182,96 ms`, `aiDEBLUR 140,22 ms`, `aifrc 14,11 ms`) + Custom `valid_add_cpu_hw1.nnc` (`0,387 ms`, `ENN_RET_SUCCESS`).
- **Multi-Turn Prefix/KV-Reuse (`--prompt2`, `Q8_0` KV):**
  - `Qwen2.5-0.5B` auf A56 GPU: Prefill `9392,52 ms → 479,24 ms` (`35/37` Tokens gecacht = **`19,60×`**).
  - `Qwen2.5-3B` auf A56 GPU: Prefill `85835,90 ms → 4001,90 ms` (`33/35` Tokens gecacht = **`21,45×`**, `1457,17 MB` RSS).
- **Sliding-Window KV-Shift (`shift_kv_cache` in FP32 & Q8):**
  - Host CTest (`test_sliding_window_kv_shift`): `80` Tokens generiert bei `max_seq_len=64`.
  - Live auf A56 GPU (`a56_kv_shift_05b.json`): `48` Tokens bei `max_seq_len=32`, **`kv_shifts=2`**, `6,11 tok/s`, kohärenter Text.
- **Sysfs Takt-/Leistungstelemetrie (`tools/exynova_cli.cpp`):** Liest `cpu0/4/7_freq_khz`, `gpu_clock` (`544 MHz`), `gpu_max_clock` (`1300 MHz`), `gpu_busy` (`83–85%`).
- **Live Hybrid `.exyllm v4` (`NPU0` + GPU) in der Android-APK (`SM-A566B`):**
  - `HeterogeneousExecutor` + `nativeRunHybridV4Json` extrahierte `HumanSeg` aus `NPU0` und führte `/dev/vertex10` (**`16,341 ms` NPU**, `nonzero=true`, `FNV1a=0xf8602fe576a395bb`) parallel zu Vulkan GPU (`Qwen2.5-0.5B`: `785,1 ms` Prefill, `2225,7 ms` Decode) aus (`overlapped 3018,7 ms` vs. `sequential 2722,3 ms` = ehrlich `0,902×`; Screenshot `exynova_studio_android.png`).

### C) Plattform, Agent-Harness, Studio UI, Multimodal & Governance
- **Harness & Guard:** 16-Schritt-Agent-Loop (`harness/agent_loop/`), SQLite+FTS5 Sessions, PolicyEngine, Rust-Binary `harness/rust/exynova-guard.exe`, Phase 7 `SwarmOrchestrator` (`harness/swarm/orchestrator.py` + `IndependentVerifier`), Phase 10 HMAC-SHA256 `CrossDeviceJobServer`/`Client` (`harness/cross_device/`).
- **16-Provider-Registry & Routing:** OpenAI, Anthropic, Gemini, OpenRouter (+ PKCE), Nvidia NIM, HuggingFace, Groq, LLM7, Bynara, OrcaRouter, Kilo Code, BazaarLink, BluesMinds, Antigravity CLI, OmniRoute (`localhost:20128`), ExyNova Native + `MultiProviderCoordinator` (HTTP Fan-out, Timeouts, Retry-Isolation).
- **Memory, Skills & MCP:** 9-Tier SQLite+FTS5 Memory (`memory/store.py`), `SKILL.md`-Loader & HTTPS-Installer (`extensions/skills/`), `stdio` MCP Client (`extensions/mcp/`) & Node v24 MCP-Bridge (`apps/node_bridge/`).
- **Desktop / Web Studio & Android APK:**
  - `windows/exynova_desktop.py` + `windows/controllers/` + `windows/static/index.html` + Web Studio `apps/studio_web/index.html` (`/studio`, `/api/rea`, `/api/compiler/ncp-emit`, `/api/compiler/export-gguf`, `PathSafetyGuard`/CSRF).
  - Android APK (`android/`, `ExyNovaHardwareLab-debug.apk`): 4 Tabs (Chat, NPU Studio, Spiele, System) mit Bottom-Nav-Bar, Dark-OLED-Design, ehrlicher `Vulkan GPU`-Pille, unclipped Spiele-HUD (`FPS`), `NetworkSecurityConfig` (HTTPS-only außer Loopback) & Live-Screenshot-Verifikation (`ui_after_tab_0..3.png`).
- **Multimodal, Research & Training:** Zero-GPL MIDI+24-Bit WAV (`tools/music/`), Pure-Python PDF 1.4 (`tools/pdf_doc/`), `rea` Inspector (`tools/rea_inspect.py`), `VerifiedCitationLedger` (`tools/research/academic.py`), `PAPER_ONLY` TradeOra Bridge (`integrations/spreadwerk/`), CivitAI `Range`-Resume (`providers/civitai_adapter.py`), `ModelManager` HTTP `Range`-Resume (`inference/gguf/model_manager.py`), SFT/DPO secret-bereinigter Export & A/B Arena (`tools/training/`), `tools/release_audit.py` + `scripts/install_termux.sh`.

---

## 3. Was NICHT funktioniert, unvollständig ist oder blockiert (`Blocker-Matrix`)

| Thema | Aktueller Realitäts-Status | Exakte technische Ursache / Beleg |
|---|---|---|
| **`BLK-05`: Beliebige LLMs auf der NPU (`NCP v26`)** | **`BLOCKED`** | Kein öffentlicher `nncontainer-gen` für `S5E8855` (LiteCore 1.2 unterstützt nur E9955/E9965 x86_64 Linux); Standard-TFLite-Ops ohne `Operator`-Slot `9` (`0x16`) landen auf `hw: 0` (deaktivierter CPU-UserDriver). Unser ABI-konformes Clean-Room-`ENNC v211` (`NPU_BINARY`, Strides `16/36/68/28/16`, `TargetHw=4`) durchläuft `libenn_model.so` → `VS4L BOOTUP` → `VS4L S_PARAM` → `VS4L S_GRAPH` und scheitert erst im NPU-Kernel an **`RequestUniqueId v5 Failed, errno(22) EINVAL`** wegen fehlender proprietärer S5E8855-`cmdq isa`-Mikrocode-Semantik (`a56_ncp26_abi_probe.json`). |
| **`BLK-01` / `BLK-03`: ENN NPU aus `adb shell` & `/dev/vertex10`-IOCTL** | **`BLOCKED` (SELinux)** | Aus `u:r:shell:s0` hat `/dev/vertex10` `rw=NO` (`hal_enn_default` in SELinux `Enforcing`) → `IEnnInterfaceAidl::init()` liefert `BR_FAILED_REPLY (-1 Operation not permitted)` / `ENN_RET_FAILED(1)`. **Lösung im Projekt:** Im signierten APK-Kontext (`untrusted_app` + `<uses-native-library>`) läuft `libenn_public_api_cpp.so` gegen `/dev/vertex10` zuverlässig für vorkompilierte `.nnc`s. |
| **`BLK-02`: Kein NNAPI Vendor-HAL auf Android 17** | **`UNSUPPORTED`** | `probe_nnapi()` meldet nur `nnapi-reference` (CPU, `accelerator_count=0`); ENN + Vulkan Compute sind die aktiven Hardware-Pfade. |
| **`BLK-04`: `third_party/a56-kernel` ohne `drivers/vision/npu`** | **`BLOCKED` (Out-of-Tree)** | `npu.ko` liegt nicht im A56-Kernel-Drop; `third_party/a55-kernel` (`S5E8845`) dient als Referenz. |
| **Thermal Zones & `battery_temp_c` im CLI-JSON** | **`null` auf non-root Shell** | SELinux verweigert der ADB-Shell Leserechte auf `/sys/class/power_supply/battery/temp` bzw. `thermal_zone*/temp`; CPU/GPU-Takte & `gpu_busy` werden hingegen real ausgelesen. |
| **`AgentRouter` Provider** | **`BLOCKED` (`401`)** | Erfordert client-spezifische Session/Spoofing-Prüfung. Laut Regel strikt **kein** Client-Header-Spoofing. |
| **CivitAI Bild-Ausführung** | **`download_and_inspect_only`** | Lädt Checkpoints legal per HTTPS + SHA-256 + `Range`-Resume, enthält aber noch keine lokale Vulkan/ENN SDXL/Flux-Inferenz-Engine. |
| **`Qwen3.5-4B` (Gated DeltaNet / Vision)** | **`OPEN` / ungetestet** | Weder heruntergeladen noch in IR/C++-Runtime auf Gated-DeltaNet-Layer geprüft oder auf A56 gebenchmarkt. |
| **Offene Phasen-Details** | `in_progress` / `planned` | Streamable-HTTP MCP & ACP (Phase 6), SoundFont/Harmonora-Bridge (Phase 9), Windows MSIX/Inno-Installer (Phase 13), SentencePiece/Unigram-Tokenizer im Compiler, `--strict-plan` Runtime-Flag, Batched Vulkan Prefill (`7B` TTFT senken). |

---

## 4. Konkrete verbleibende Aufgabenliste (strikt getrennt)

### A) Aufgaben OHNE Samsung Galaxy A56 (100% Host-autonom)
1. **Qwen3.5-4B Support & Eval (Phase 4):** `config.json` / Gated-DeltaNet-Architektur prüfen, IR-/Quant-Passes im Compiler erweitern, `llama.cpp`-GGUF-Referenzvergleich & Host-Benchmark fahren.
2. **Compiler-Erweiterungen:** SentencePiece/Unigram/WordPiece-Tokenizer-Export für `.exyllm v4`, per-layer Mixed-Quant-Streams (statt einheitlichem Body-Quant), `--strict-plan` Durchsetzung in `exynova_cli`/`LlmEngine`.
3. **Phase 6 Abschluss (MCP Streamable HTTP & ACP):** Streamable-HTTP-Transport neben `stdio` in `extensions/mcp/client.py` + Agent Client Protocol (ACP) Bridge.
4. **Phase 9 Audio-Finish:** Optionale SoundFont-`.sf2`-Renderer- oder Harmonora-Bridge (streng GPL-frei).
5. **Phase 11 Live-Test:** End-to-End Integrationstest gegen laufenden lokalen TradeOra/SpreadWerk `PAPER_ONLY`-Server (`127.0.0.1:8765`).
6. **Phase 13 Windows-Installer:** Inno Setup / MSIX / portables ZIP-Release-Skript inkl. Signatur-Check und `release_audit.py`.
7. **Sichtbarkeits-Prüfung GitHub:** Prüfen/Abstimmen, ob `mertgoevse-wq/exynova-compute-sdk` (`PRIVATE`) auf `PUBLIC` geschaltet werden soll.
8. **Weitere Kernel-/Compiler-Erweiterungen:** Optional `layernorm.comp`, `quantize_i8.comp`, `dequantize_i8.comp`, `VK_KHR_shader_float16_int8` FP16-MatMul auf Xclipse 540, optionales `backends/opencl/`-Experiment gegen `libOpenCL.so` (`3.546`) sowie TFLite-FlatBuffer-Importer in ExyNova IR v1.

### B) Aufgaben MIT Samsung Galaxy A56 (`SM-A566B` über ADB)
1. **Batched Vulkan Prefill-Shader (`Phase 4 / Skalierung`):** `matmul_q4_0` für Multi-Token-Prefill implementieren, um `Qwen2.5-7B` TTFT (`24,5–25,7 s`) und `3B` TTFT deutlich zu senken — danach real auf A56 messen.
2. **`Qwen2.5-7B` Multi-Turn `--prompt2` & `KV-Shift`:** Live-Messung auf `SM-A566B` Vulkan GPU mit Prefix-Reuse & Sliding-Window-Shift.
3. **Live Cross-Device Pairing Test (Phase 10):** `CrossDeviceJobServer` auf Windows-Host starten und Job + Checkpoint-Sync vom A56 (APK oder Termux/ADB-Forward) authentifiziert ausführen.
4. **Phase 8 Observe–Act–Verify Loop:** End-to-End Android UI-Steuerungs-Workflow mit automatisiertem Screencap + Vision/UI-Dump-Verifikation.
5. **Thermik-Vergleich (gekühlt vs. warm):** 64-Token-Vulkan-Lauf auf A56 mit CPU/GPU-Taktlog (`gpu_clock`, `gpu_busy`) und App-seitiger Akku-Temperatur aufzeichnen.
6. **Lizenziertes `nncontainer-gen` Diff (`BLK-05`) & NPU-Parität:** Sobald eine offizielle Samsung `S5E8855`-Compiler-Ausgabe vorliegt, per `tools/nnc_inspect.py` gegen `ncp_v26.py` & `npu_lowering.py` diffen; deterministische Referenz-Tensoren gegen `EnnNpuBackend` vs. CPU-Referenz numerisch abgleichen.
   *(Schnell-Repro Android/Device: `.\scripts\build_android_apk.ps1`, `.\scripts\run_device_tests.ps1`, Live-App-Report `/sdcard/Android/data/com.exynova.lab/files/exynova_app_report.json`.)*

### B) Aktuelle Baseline (`2026-12-02` verifiziert nach letztem Edit)
- Python Suite: **`178/178 PASS`**, Host CTest: **`7/7 PASS`**, Host Vulkan Probe: **`38/38 PASS`**, A56 Vulkan Compute: **`26/26 PASS (0 failure(s))`**, Rust `exynova_guard`: **`8/8 PASS`**, `exynova-npu` Repo: **`8/8 PASS`**, `exynova-kernels`: **`3/3 PASS`**, `tools/release_audit.py --json`: **`ok: true`**, `tools/sync_benchmark_docs.py --check`: **grün**.
- **Neu auf `SM-A566B`:** Batched Q4_0 Prefill (`matmul_q4_0_batched.comp`, 75-Token-Prompt): `0.5B` **`16,97 tok/s` Prefill**, `3B` **`4,47 tok/s` Prefill** (`a56_batched_prefill_bench.json`); `--strict-plan` live verifiziert (`cpu` Exit `1` vs `gpu` `24,48 tok/s`); 9-Vektor-NCP-v26-Probe (`a56_ncp26_vec_fix_probe.json`) stößt bei `VS4L S_GRAPH` ehrlich weiter auf `RequestUniqueId v5 Failed, errno(22)` (`isa_verified=False`).
- **Neu auf Host:** `Qwen3.5` (`qwen3_5` 3:1 Gated DeltaNet + Gated Full Attention, `host_qwen35_hybrid_bench.json`, `74,91 %` State-Ersparnis @32k), SentencePiece/Unigram/WordPiece + Mixed-Quant (`flags & 8`), Streamable-HTTP MCP + ACP, `.sf2` SoundFont2 + `HarmonoraBridge`, `TradeOraPaperServer` Live-E2E (`127.0.0.1:8765`), Windows `.iss` + Portable ZIP (`SHA256SUMS.txt`) & `DEC-006` (`exynova-compute-sdk` bleibt `PRIVATE` nach Historien-Audit, Serial in `HEAD` bereinigt).

---

## 5. Arbeitsregeln (`AGENTS.md`) & Startbefehle für das nächste LLM

### Pflichtregeln
- **Keine erfundenen Zahlen / Keine stillen CPU-Fallbacks:** Jede Leistungsmessung braucht eine echte JSON-/Log-Evidenzdatei unter `local_artifacts/evidence/`.
- **Zero-GPL/AGPL & Zero-Bypass:** Keine GPL-Libraries, kein Header-Spoofing, kein Umgehen von Auth/Bot-Checks, keine behauptete NPU-LLM-Ausführung ohne `EnnOpenModel == ENN_RET_SUCCESS`.
- **Windows-Regeln:** In PowerShell 5.1 **niemals `&&`** verwenden (immer `;` + `$ErrorActionPreference = 'Stop'`). MSVC (`build-host`) und NDK (`build-android`) **nie gleichzeitig** bauen (`-j 4` max).
- **Git-Hygiene:** Niemals `local_artifacts/`, `*.exyllm`, `*.nnc`, `*.apk`, `*.gguf`, `.dpapi`, `.env`, Keys oder echte ADB-Seriennummern committen.

### Verifikations-Kommandos (Host Baseline: Python `156/156`, CTest `7/7`, Rust `8/8`, `exynova-kernels` `3/3`, `exynova-npu` `8/8`)
```powershell
$ErrorActionPreference = 'Stop'
python -m unittest discover -s tests -p "test_*.py"
python tools/release_audit.py --json
python tools/sync_benchmark_docs.py --check
ctest --test-dir build-host -C Release --output-on-failure
cargo test --manifest-path harness/rust/Cargo.toml --quiet
```

### Copy-&-Paste Starter-Prompt für Claude Code / Freebuff / Codex
```text
Lies AGENTS.md und docs/EXYNOVA_MASTER_DOSSIER.md vollständig. Arbeite evidenzbasiert, ohne GPL-Code, ohne erfundene Zahlen und ohne geheime Keys/Seriennummern zu loggen oder zu committen. Führe zuerst die Verifikations-Kommandos aus Abschnitt 5 aus und übernimm anschließend die nächste offene Aufgabe aus Abschnitt 4A (ohne Galaxy A56) oder 4B (mit Galaxy A56 über ADB).
```
