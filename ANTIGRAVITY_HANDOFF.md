# ExyNova — Antigravity Handoff

**Stand:** 2026-12-01 21:45 (Europe/Berlin)  
**Workspace:** `C:\Users\Win11 Pro\Projects\ExyNova`  
**Branch:** `main` · letzter Commit: `86fdbf0` · **Arbeitsbaum uncommitted**  
**Zweck:** Dieses Dokument ist der eigenständige Einstieg für einen autonomen Agenten (Antigravity, Claude Code, Codex, Freebuff). Es beschreibt, was real verifiziert ist, was blockiert ist und was als Nächstes getan werden darf — ohne Erfolge zu erfinden.

> **Zuerst lesen:** `AGENTS.md`, `PROJECT_STATE.md`, `ROADMAP.md`, `SECURITY_MODEL.md`, `docs/COMPILER.md`, `docs/FOLLOW_UPS.md`.  
> **Dieses Dokument gewinnt bei Widersprüchen**, wenn eine ältere Zusammenfassung noch einen überholten 7B- oder Teststand behauptet.

---

## 1. In 60 Sekunden

ExyNova ist eine lokale KI-Plattform für Windows und Samsung Exynos (Galaxy A56, Exynos 1580 / S5E8855). Der Kern ist ein eigener Model-Compiler, der HuggingFace-SafeTensors und echte GGUF-Dateien in **eine** `.exyllm v4`-Datei packt, plus eine C++/Vulkan-Runtime, eine Python-/Rust-Agent-Harness, 16 Provider-Adapter, eine Android-App und eine öffentliche NPU-Toolchain.

**Real erreicht:**

- Qwen2.5 **0.5B, 1.5B, 3B und 7B** aus realen Q4_K_M-GGUFs kompiliert; 7B aus zwei Shards gemerged.
- 0.5B/1.5B/3B/7B laufen auf der A56 **auf GPU und CPU**; 7B zusätzlich auf dem Host. Der 7B-GPU-Lauf ist mit 4/8 Tokens, Q8-KV und `--mmap-advice sequential` belegt.
- Q4_K/Q6_K/Q5_0-Dequantisierung byte-identisch zu `gguf.quants.dequantize` (`max_abs_err=0.0`).
- NPU-**Bildmodell** läuft im Android-App-Kontext real; NPU-**LLM** ist ohne Samsungs NCP-v26-Compiler blockiert.
- 16 Provider im Katalog; Multi-Provider-Fan-out ist als Callable-Schicht getestet, aber **noch nicht** an echte Provider produktiv verdrahtet.
- **Benchmark-SSOT:** `benchmarks/ssot_metrics.json` ist die einzige Zahlenquelle; `python tools/sync_benchmark_docs.py --check` prüft README (EN + DE/FR/ES/ZH-CN/HI), BENCHMARKS und 26 Evidenz-/Telemetriedateien. Die Tabellen werden per `--write` erzeugt.
- **Doku-Sprachen:** Primäre englische `README.md` plus vollständige Übersetzungen in `docs/i18n/` (DE, FR, ES, ZH-CN, HI).
- Öffentliches NPU-Repo: <https://github.com/mertgoevse-wq/exynova-npu> (Apache-2.0; GitHub zeigt Lizenz als „Other“, weil die LICENSE eigene Zusätze enthält).

**Nicht erreicht:**

- Kein NPU-LLM. Kein NCP-v26-Emitter, kein gelieferter Vendor-Compiler für S5E8855.
- Kein 7B-Lauf mit mehr als 8 Tokens auf der A56-GPU; 4 und 8 Tokens sind verifiziert, ein 32-Token-Lauf steht aus.
- Kein CivitAI-Provider, keine produktive Multi-Provider-Anfrage über zwei echte Provider.
- UI ist funktional, aber nicht der finale „simpel wie ChatGPT, umfangreich wie Claude“-Umbau.
- Roadmap-Phasen 5–13 sind überwiegend `planned`.

---

## 2. Statuslegende — bitte exakt verwenden

| Status | Bedeutung |
|---|---|
| `VERIFIED` | Auf dem genannten Host/Gerät tatsächlich ausgeführt und mit Output, Test oder Hash belegt. |
| `HARDWARE_VERIFIED` | Auf realer Zielhardware gelaufen, nicht nur kompiliert. |
| `HOST_TESTED` | Nur auf dem Windows-Host getestet; keine Aussage über Android/NPU. |
| `IMPLEMENTED` | Code vorhanden, aber nicht end-to-end auf Zielhardware bewiesen. |
| `PARTIALLY_VERIFIED` | Teilweise belegt; die Einschränkung steht ausdrücklich dabei. |
| `BLOCKED` | Extern blockiert; Grund und fehlende Voraussetzung sind dokumentiert. |
| `PLANNED` | Noch nicht implementiert. |

**Verboten:** „funktioniert“, „läuft auf NPU“, „schneller“ oder „7B auf A56“ ohne konkrete Messung. Ein GPU-Fallback ist kein NPU-Erfolg. Ein Ladeversuch ohne Output ist kein Lauf.

---

## 3. Verifizierte Modell- und Hardware-Ergebnisse

### 3.1 Compiler-Artefakte

| Modell | Quelle | `.exyllm v4` | Parameter | Content-SHA-256 | Datei-SHA-256 |
|---|---|---:|---:|---|---|
| SmolLM2-135M-Instruct | BF16 SafeTensors | 148,61 MiB | 134.515.008 | — | — |
| Qwen2.5-0.5B-Instruct | Q4_K_M GGUF | 621,46 MiB | 494.032.768 (unique; tied Head) | `1c0acb4…fe2a9` | `94f4e5f4…66078` |
| Qwen2.5-1.5B-Instruct | Q4_K_M GGUF | 1,44 GiB | 1.543.714.304 | `2ebbdbec…276de` | `e5eece2e…3a054` |
| Qwen2.5-3B-Instruct | Q4_K_M GGUF | 2,52 GiB | 3.085.938.688 | `d3ccd178…f0a05` | `f7ebb9de…c7a4cba` |
| **Qwen2.5-7B-Instruct** | **2 GGUF-Shards** | **5,39 GiB** | **7.615.616.512** | **`50edd0dd4f5698d4c3ea881bd3aeb102ce6993109955ecb8c9ed55f6b71f1602`** | **`b8f440a0799af309cdb4f6360b347b5c00908ec1a20d1ed112b76bb333d04ea1`** |

7B-Details: 28 Layer, Dim 3584, Vocab 152.064, 339 Tensoren/Nodes, 170 Segmente, 5.785.072.800 Bytes, Q4_0-Body + F16-Embedding + Q8_0-Head, embedded Tokenizer mit 152.064 Einträgen, Plan 14.141,0 MFLOP/token.

**Wichtig:** Der 7B-Compile dauerte ca. 9 Minuten. Der Streaming-Writer vermeidet die frühere 3–4×-`BytesIO`-Kopie, aber der CORE-Stream wird weiterhin im RAM aufgebaut. Der Quell-Fingerprint eines gesplitteten GGUF deckt derzeit **nur den ersten Shard** ab; das ist eine bekannte Manifest-Lücke (siehe §9, P0-1), kein Laufzeitfehler.

### 3.2 Host- und A56-Messungen

| Modell | Host CPU | A56 GPU | A56 CPU | GPU/CPU | A56 Peak-RSS |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M | 5,56 tok/s | 6,0–7,1 tok/s | 7,52 tok/s | 0,8–0,94× | 274 MB |
| Qwen2.5-0.5B | 1,67 tok/s | 6,36 tok/s | 1,83 tok/s | 3,5× | 737 MB |
| Qwen2.5-1.5B | 0,45 tok/s | 2,70 tok/s | 0,76 tok/s | 3,6× | 1627 MB |
| Qwen2.5-3B | 0,25 tok/s | 1,67 tok/s | 0,35 tok/s | 4,8× | 2720 MB |
| **Qwen2.5-7B** | **0,14 tok/s** | **0,24–0,28 tok/s** (4/8 Tokens, Q8-KV, sequential mmap) | **0,07 tok/s** | 4,0× | **1568 MB** |

**7B-A56-CPU-Lauf (echte Ausgabe, 4 Tokens):**

- Modell: `/data/local/tmp/qwen2.5_7b_v4.exyllm`
- `load_ms=53686.09`, `ttft_ms=116604.43`, `decode_tok_s=0.07`, `peak_rss_mb=4947.12`
- Text: `" Paris. The capital"`, Token-IDs `[12095,13,576,6722]`
- Paketprüfung auf dem Gerät: `ok=True`, Content-SHA stimmt mit `50edd0dd…f1602` überein.
- Evidenz: `local_artifacts/evidence/qwen7b_a56_cpu_4tok.json`, `.err` leer.

**7B-Host (echte Ausgabe, 4 Tokens):**

- `load_ms=64888.67`, `ttft_ms=66973.90`, `decode_tok_s=0.14`, `peak_rss_mb=5656.68`
- Text: `" Paris. The capital"`, Token-IDs `[12095,13,576,6722]`
- Evidenz: `local_artifacts/evidence/qwen7b_host_cpu_4tok.json`.

**7B-A56-GPU (Erfolg, `2026-12-02`):** 8 Tokens, `decode 0,24 tok/s`, `peak_rss 1567,66 MB`, TTFT 24,5 s, Q8-KV (1.849.344 B), 256 MB GPU-Cache, `--mmap-advice sequential`, Text „ Paris. The capital of Spain is Madrid“. Der 4-Token-Lauf lieferte 0,28 tok/s. Evidenz: `local_artifacts/evidence/qwen25_7b_a56_gpu_seq_8tok.json` und `.telemetry.json` (7 Samples, AP 49,6 °C, Akku 34,4 °C).

**7B-A56-GPU (frühere Fehlschläge):** Der erste Ladeversuch endete mit **Exit 255** und leerem JSON/stdout/stderr; der zweite lief 45 min mit `R`/`D`-Wechsel und ohne Output. Beides bleibt als Evidenz dokumentiert (`qwen7b_a56_gpu.json`, `qwen25_7b_a56_gpu_4tok.telemetry.json`). Die Ursache des zweiten Fehlschlags war `MADV_RANDOM` (Read-Ahead aus); `MADV_SEQUENTIAL` behebt ihn.

**Zweiter GPU-Versuch + mmap-CPU-Vergleich (`2026-12-02`):**

- GPU: 45 min ohne Output, `R`/`D` wechselnd, `VmRSS ≈ 0,9 GiB`, Sys-CPU ≈ 175 s; vom Agenten beendet. Telemetrie: `local_artifacts/evidence/qwen25_7b_a56_gpu_4tok.telemetry.json`.
- CPU mit mmap: `VmRSS ≈ 1,35–1,38 GiB` vs. `4,95 GB` Heap-Peak (**−72 %**), aber in 42 min kein Token (disk-gebunden); vom Agenten beendet. Telemetrie: `local_artifacts/evidence/qwen25_7b_a56_cpu_mmap_4tok.telemetry.json`. Das ist ein RSS-Beleg, **kein** abgeschlossener Lauf.
- **NPU+GPU-Hybrid (CLI):** `blocked` — `EnnInitialize` aus `u:r:shell:s0` liefert `ENN_RET_FAILED(1)`; das `.nnc` läuft im APK-Kontext live (siehe §3.3). Evidenz: `local_artifacts/evidence/npu_gpu_hybrid_a56.json`.

### 3.3 APK-Live-Verifikation (`2026-12-02`)

`local_artifacts/ExyNovaHardwareLab-debug.apk` wurde mit `adb install -r` installiert (`Success`, `com.exynova.lab`) und auf `SM-A566B` bedient:

- **Chat:** echte TinyStories-15M-Antwort mit `36,33 tok/s · 220 Tok · GPU Q4_0`.
- **NPU-Studio:** `SRIB_HumanSeg` lief über „Auf Samsung NPU (/dev/vertex10) ausführen“ mit **`NPU 7,63 ms vs. CPU 6,7 ms` (0,9×)** und echtem HumanSeg-Output.
- **Spiele:** 25-Frames-Benchmark: Flappy `NPU 7,13 ms`, `GPU 2,23 ms`, `NPU+GPU 9,47 ms`, `GPU+NPU 9,50 ms`; Swarm `GPU 1,97 ms`, `GPU+NPU 9,42 ms`.
- **System:** Skills, Modellkatalog und ehrlicher Hardware-Footer gerendert.
- **`/help`:** lokaler `SkillCommandHelper` antwortet ohne LLM-Aufruf mit allen Befehlen.

Evidenz: `local_artifacts/evidence/a56_apk_ui_verification_2026-12-02.json`, Screenshot `local_artifacts/evidence/exynova_studio_android.png`, UI-Dumps `local_artifacts/evidence/ui_*.xml`.

**Evidenz-Index (Headline-Claims):** Die Dateien unter `local_artifacts/` sind git-ignoriert und gehören nicht in einen Commit; sie sind lokale Prüfprotokolle.

| Claim | Befehl | Persistierte Evidenz |
|---|---|---|
| 7B kompiliert, 5,39 GiB, SHA | `python tools/exynova_compile.py compile ...` | `local_artifacts/qwen7b_compile.log`; `inspect`/`sha256sum` |
| 0.5B/1.5B/3B A56 CPU+GPU | `adb shell "... 32 --backend cpu\|gpu --json"` | `local_artifacts/evidence/qwen2.5_{0.5b,1.5b,3b}_v4_a56_{cpu,gpu}_32tok.json` |
| 7B Host 0,14 tok/s | `exynova_cli.exe llm ... 4 --backend cpu --json` | `local_artifacts/evidence/qwen7b_host_cpu_4tok.json` |
| 7B A56-CPU 0,07 tok/s | `adb shell "... 4 --backend cpu --json"` | `local_artifacts/evidence/qwen7b_a56_cpu_4tok.json` |
| 7B A56-GPU 0,24–0,28 tok/s | `adb shell "... 8 --backend gpu --max-seq-len 64 --gpu-cache-mb 256 --kv-q8 --mmap-advice sequential --json"` | `local_artifacts/evidence/qwen25_7b_a56_gpu_seq_8tok.json` + `.telemetry.json`; 4-Token-Lauf `..._seq_4tok.json` |
| 7B A56-GPU früher Exit 255 | `adb shell "... 1 --backend gpu --json"` | `local_artifacts/evidence/qwen7b_a56_gpu.json` + `.exit` (Fehlschlag, nicht umgedeutet) |
| 7B Paket-SHA | A56 `package` | `local_artifacts/evidence/qwen7b_a56_package.txt`, Content-SHA `50edd0dd…f1602`, `EXIT:0` |
| Tests | Python/CTest/Cargo/SSOT | letzte Läufe: 128/128, CTest 7/7, Cargo 8/8, SSOT-Check grün (26 Evidenzdateien) |

**Hinweis:** Die Tabelle nutzt die neuesten 32-Token-Läufe. Frühere Messungen lagen bei 0.5B 4,65–5,10 GPU/2,12–2,14 CPU, 1.5B 3,25–3,49/0,70 und 3B 0,84 kalt; das sind thermische Abweichungen, keine anderen Builds. Die JSON-Logs unter `local_artifacts/evidence/` sind die Wahrheit.

**Kohärenz:** 0.5B/1.5B/3B wurden gegen den HF-/llama.cpp-Referenzpfad geprüft; 7B ist kohärent (`" Paris. The capital"`), aber in den gespeicherten 4-Token-Läufen **nicht** vollständig gegen die Referenz verglichen. Die frühere GGUF-Transposition (zusätzliches `.T`) ist behoben und durch einen Nicht-Quadrat-Regressionstest abgesichert.

---

## 4. Architektur — wo was liegt

| Bereich | Pfad | Technik / Aufgabe | Reifegrad |
|---|---|---|---|
| Plattformverträge | `contracts/v1/` | JSON-Schemas, Pfad-Containment, Secret-Redaction, Permission-Modell | `VERIFIED` |
| Agent-Core | `harness/` | Python-3.14-Agent-Loop, Context Compaction, PolicyEngine, Checkpoints, Loop-Breaker, AdaptiveRouter | `HOST_TESTED` |
| Native Guard | `harness/rust/` | Rust-Binary für Workspace-Suche, Junction-/Pfadprüfung, Secret-Redacting, SHA-256 | `VERIFIED`, 8/8 Cargo |
| Provider Engine | `providers/` | 16 Provider, DPAPI-CredentialStore, PKCE, OpenAI-/Gemini-/`agy`-/native-Adapter | `HOST_TESTED`; Chat gegen Cloud-Keys `NOT_TESTED` |
| Multi-Provider | `harness/router/multi_provider.py` | Fan-out, Splitter, local-first/Privacy, Parallelität, Fehlerisolierung | `HOST_TESTED`, 6 Tests; **keine echte Provider-Registry** |
| CLI/API | `apps/cli/`, `api/server.py` | `doctor`, `chat`, `code`, `serve`, Bearer + Origin-Block + CSP-Artifacts | `HOST_TESTED` |
| Node-MCP-Bridge | `apps/node_bridge/` | Stdio-JSON-RPC, 0 npm-Abhängigkeiten | `HOST_TESTED` |
| Compiler | `compiler/exynova_compile/` | HF/GGUF → IR → Plan → `.exyllm v4`; K-Quants, Shards, Streaming-Writer, `repack` | `HARDWARE_VERIFIED` (0.5B/1.5B/3B/7B GPU; 7B auch Host/CPU) |
| C++ Runtime | `runtime/`, `tools/exynova_cli.cpp` | v3/v4-Loader, SHA-Verify, Q4_0/Q8_0/F16, KV-Cache, LLM-Engine | `HARDWARE_VERIFIED` |
| Vulkan | `backends/vulkan/` | Xclipse-540-Kernels, Wave64 `matvec_q4_0_tiled4`, batched QKV/Gate+Up, 2D-Dispatch | `HARDWARE_VERIFIED` |
| ENN/NPU | `backends/npu_enn/`, `android/` | ENN 2.3.30, HumanSeg-`.nnc`, NPU-Studio | Bildmodell `VERIFIED`; LLM-Lowering `BLOCKED` |
| Android | `android/` | Hardware-Lab-App, Chat, NPU-Studio, Spiele | funktionaler Prototyp; UI-Refactor offen |
| Windows | `windows/` | Desktop-UI (Simple/Pro) | Legacy; Sicherheitsbefunde offen |
| NPU-Toolchain | `local_artifacts/exynova-npu-repo/` + öffentliches Repo | ENNC/NCP-Inspector, TFLite→ENNC-Container, keine LLM-Codegen-Behauptung | öffentlich, 5/5 Tests |
| Artefakte | `local_artifacts/` | Modelle, APK, Screenshots | **git-ignoriert, niemals committen** |

### 4.1 Compiler-Pipeline

```
HF SafeTensors / GGUF (inkl. Shards)
        │
        ▼
Frontend: mmap, Metadaten, Tokenizer, Dequant (F32/F16/BF16/Q8_0/Q4_0/Q5_0/Q4_K/Q6_K)
        │
        ▼
Typisierte IR: RMSNorm, RoPE, GQA, SwiGLU, Embedding, LM-Head
        │
        ▼
Passes: SwiGLU-Fusion, Quantisierung, FLOP-/Memory-Plan, Backend-Planner
        │
        ▼
Container v4: CORE + ETOK + EXEP-Plan + optionale NPU0…-Sektionen + Manifest + SHA-256/CRC32
        │
        ▼
eine Datei `.exyllm` → C++ Runtime (CPU/GPU), NPU-Status explizit
```

**Orientierungsregel:** GGUF-Tensoren werden als HF-Orientierung `[out,in]` geladen: `flat.reshape(tuple(reversed(dims)))`. **Kein zusätzliches `.T`.** Diese Regel nicht ohne den Nicht-Quadrat-Test ändern.

**Quant-Regel:** K-Quant-Dequant muss byte-identisch zu `gguf.quants.dequantize` bleiben (`max_abs_err=0.0`). Keine Näherung, kein stiller Fallback auf F16.

**Shard-Regel:** `-00001-of-00002.gguf`-Familien werden vollständig aufgelöst; fehlende Geschwister oder abweichende Architektur/Version werden abgelehnt. Spätere Shards dürfen keine Architektur-Metadaten tragen.

**Tied-Head-Regel:** Ein tied Output-Head wird über gesampelte Zeilen erkannt und nur einmal in der Parameterzahl gezählt; der separat quantisierte Head bleibt im Container erhalten. Nicht „vereinfachen“, ohne die Parametertests zu prüfen.

---

## 5. NPU — die harte Wahrheit

### Was real läuft

- Im **Android-App-Kontext** (`untrusted_app`) initialisiert Samsung ENN 2.3.30 erfolgreich.
- Die App führt `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` aus.
- UI-Messung (älterer Screenshot): **NPU 12,2 ms (0,8× vs CPU)**. Der aktuelle `local_artifacts/live_report.json` misst **6,46–7,44 ms NPU vs. 6,48–7,60 ms CPU** für HumanSeg. Beides ist ein echtes Bildmodell auf der NPU, kein GPU-Label; die Werte sind unterschiedliche Läufe/Lastzustände.
- NPU+GPU-Hybridpfade für Spiele/Bildmodelle existieren und sind auf der A56 gemessen.

### Was blockiert ist

- Aus einer **ADB-Shell** (`u:r:shell:s0`) liefert `EnnInitialize` **`ENN_RET_FAILED (1)`**; `/dev/vertex10` existiert, ist aber `rw=NO`. Das ist eine SELinux-/Binder-Grenze, kein Hardwaredefekt.
- NNAPI meldet nur **`nnapi-reference` (CPU)**, `accelerator_count=0`. NNAPI ist auf diesem Gerät kein NPU-Weg.
- Ein echtes NPU-Programm (`TargetHw=4`) braucht **NCP v26** mit `cmdq isa` und DMA-/LLC-Tabellen, erzeugt von Samsungs proprietärem Offline-Compiler (`nncontainer-gen` / `NPUC`).
- **Samsung Exynos AI LiteCore 1.2** ist öffentlich, unterstützt als Compile-Ziele aber nur **E9955 (Exynos 2500)** und **E9965 (Exynos 2600)**, nicht **S5E8855**. Host-Tools nur x86_64-Linux.
- Deshalb: **kein NPU-LLM**, kein „Transformer auf NPU“-Claim, kein NCP-v26-Fake. Der Compiler schreibt `plan.npu.status=blocked` mit Begründung und platziert keine Ops auf `NPU_ENN`.

### Öffentliches NPU-Repo

<https://github.com/mertgoevse-wq/exynova-npu>

Enthält `ennc_inspect.py` (ENNC/NCP-Header, Tensoren, Ops, NPU-Optionen), `model_to_nnc.py` (synthetische ENNC-Container, TFLite→ENNC-Container-Übersetzung) und Tests. **Container-Übersetzung ist keine NPU-Codegenerierung.** Das Repo sagt das ausdrücklich.

---

## 6. Provider, Router und Multi-Provider

### Katalog (16)

`omniroute`, `antigravity-cli`, `openrouter`, `kilo`, `groq`, `nvidia-nim`, `orcarouter`, `bazaarlink`, `llm7`, `bynara`, `bluesminds`, `agentrouter`, `gemini-api`, `huggingface`, `custom-http`, `exynova-native`.

**Live-Kataloge am 2026-12-01:** OpenRouter 469, Kilo 461, OrcaRouter 214, BazaarLink 139, HuggingFace 98, LLM7 87, Bynara 47, NVIDIA NIM 30, Antigravity CLI 20, `exynova-native` 6 Modelle. AgentRouter bleibt `BLOCKED` (401/Policy; **kein Header-Spoofing**). Groq/BluesMinds brauchen Keys. Gemini- und Custom-HTTP-Adapter sind loopback-getestet, nicht live mit Key.

**Credentials (nur Namen, keine Werte):** `OPENROUTER_API_KEY`, `KILO_API_KEY`, `NVIDIA_API_KEY`, `HF_TOKEN`, `GROQ_API_KEY`, `ORCAROUTER_API_KEY`, `BAZAARLINK_API_KEY`, `LLM7_API_KEY`, `BYNARA_API_KEY`, `BLUESMINDS_API_KEY`, `AGENTROUTER_API_KEY`, `GEMINI_API_KEY`, `CUSTOM_HTTP_API_KEY`. Bevorzugt `CredentialStore`/DPAPI unter `.exynova/secrets.dpapi.json` (git-ignoriert); Env-Overrides sind erlaubt. Keine Werte dokumentieren oder committen.

**CivitAI:** `local_artifacts/civitai.json` existiert und enthält eine echte API-Antwort mit **3 Checkpoint-Einträgen** und Download-URLs (u. a. Pony Diffusion V6 XL). Es gibt aber **keinen CivitAI-Adapter**, keinen UI-Downloadpfad und **kein verifiziertes Bild-Backend** für SDXL/Flux. Ein Download allein wäre kein NPU-/GPU-Lauf und darf nicht als solcher bezeichnet werden. Status: `PARTIALLY_VERIFIED` (Rohdaten) / `BLOCKED` (Produktpfad).

### HuggingFace-Download

- **Android:** `android/src/com/exynova/lab/HuggingFaceCatalog.java` listet Modelle; `MainActivity.downloadAndConvertDirectModel()` lädt **direkte offene TinyLlama-`.bin`-URLs** + `llama2.c`-Tokenizer und konvertiert lokal nach `.exyllm` Q4_0. Kein generischer HF-Browser, kein gated/tokenbasierter Download.
- **Python:** `tools/download_hf_llm.py` lädt Presets wie SmolLM2-135M und Qwen2.5-0.5B über `huggingface_hub` und erzeugt `.exyllm` v2/v3; es ist **nicht** der v4-Compiler für beliebige Modelle.
- **Grenzen:** kein HF-Suche-UI, kein User-Token-Flow, keine Garantie für gated Modelle, keine v4-Konvertierung beliebiger HF-Checkpoints. Status: `PARTIALLY_VERIFIED`.

### Multi-Provider-Fan-out

`harness/router/multi_provider.py` kann eine Anfrage auf mehrere Callables aufteilen, parallel ausführen, Fehler isolieren und local-first/Privacy-Filter anwenden. Die Komplexitätsklassifikation ist **regelbasiert** (`_complexity()`), und `AdaptiveRouter.rank_models()` bewertet Kandidaten; **es gibt kein kleines Router-Modell** lokal oder in der Cloud. **Es ist noch keine Produktfunktion:** Provider-Registry, Timeout/Cancel, Retry, Streaming und Kosten-/Rate-Limit-Durchsetzung fehlen; eine Aufteilung auf Subagenten ist **nicht** implementiert. Der nächste echte Test muss zwei konfigurierte Provider mit echten Keys verwenden.

---

## 7. UI, Android und Windows

### Android

- Hardware-Lab-App mit Chat, NPU-Studio, Modellkatalog, Spielen (Flappy Bird 4 Modi, Neon Swarm) und Telemetrie.
- Die App ist ein funktionaler Prototyp, kein fertiger ChatGPT-Konkurrent. `MainActivity.java` ist ca. 2.164 Zeilen; Katalog, Download, NPU-Studio, Chat und Navigation sind nicht sauber getrennt.
- Bekannte Sicherheitsbefunde: JNI-/Intent-Pfade ohne vollständiges Containment, ChatML-Tag-Injection, Modell-Downloads ohne SHA-256-/Byte-Limit, `usesCleartextTraffic="false"` explizit setzen. Diese sind in `SECURITY_MODEL.md` §3 dokumentiert und **nicht** alle geschlossen.

### Windows

- `windows/exynova_desktop.py` ist eine Legacy-UI mit ca. 1.738 Zeilen.
- Auditbefunde: unauthentifizierter HTTP-Server, fehlendes Pfad-Containment in `_resolve_repo_path`, SSRF im Legacy-Gateway, `innerHTML`-XSS in Skills/Telemetrie, Key in `localStorage`. Migration auf `api/server.py` ist Phase 5.
- Der gehärtete `api/server.py` ist die richtige Basis: `127.0.0.1`, zufälliger Bearer, Origin-Block, 2-MiB-Limit, CSP-Artifact-Viewer.

### UI-Ziel

„Simpel wie ChatGPT, umfangreich wie Claude“ heißt: klare Standardansicht, Progressive Disclosure für Profi-Funktionen, keine Überladung. Das ist **Design-/Refactor-Arbeit**, keine erledigte Eigenschaft. Vor einem Rewrite erst die bestehenden Screens und `USER_PREFERENCES.md` lesen.

---

## 8. Roadmap-Stand

| Phase | Status | Kurzfassung |
|---|---|---|
| 0 Audit & Entscheidungen | `done` | Verträge, Host-/Device-Inventur, Blocker, DEC-001–005 |
| 1 Minimal-Harness | `done (host_tested)` | Agent-Loop, Tools, Sessions, Checkpoints, Cancellation |
| 2 Provider Engine | `done (host_tested)` | 16 Provider, DPAPI, PKCE, Router; Cloud-Chat mit Nutzerkeys offen |
| 3 Coding/CLI/Artifacts | `done (hardware_verified)` | CLI, API, Artifact-Viewer, kleine Coding-Aufgabe |
| 3.5 Model Compiler | `hardware_verified` (0.5B/1.5B/3B/7B GPU; 7B auch Host+CPU) | NPU-LLM blockiert |
| 4 Lokale Inferenz & Qwen3.5 | `in_progress` | Native Qwen 0.5B–7B; llama.cpp-Adapter; Qwen3.5-4B, Cloud-Adapter, Multi-Provider-Produkt fehlen |
| 5 Android/Windows-Vereinheitlichung | `planned` | Prototypen existieren; Security- und UI-Refactor offen |
| 6 Gedächtnis/MCP/Skills | `planned` | Verzeichnisse/Ansätze vorhanden, nicht produktiv |
| 7 Multi-Agenten Swarm | `planned` | `harness/swarm/` untracked/vorbereitet, kein verifizierter Zwei-Agenten-Lauf |
| 8 Vision/Gerätebedienung | `planned` | `tools/vision/` vorhanden, kein Observe–Act–Verify-Nachweis |
| 9 Musik/Audio | `planned` | keine GPL-Audioabhängigkeiten; Harmonora-Bridge offen |
| 10 Cross-Device | `planned` | kein Pairing/Remote-Inferenz-Nachweis |
| 11 Research/TradeOra | `planned` | `PAPER_ONLY`, keine Live-Orders |
| 12 Bench/Arena/Training | `planned` | keine reproduzierbaren Vorher/Nachher-Scores |
| 13 Release Engineering | `planned` | kein Installer, kein signiertes Release, kein finales Lizenzaudit |

**NPU-Track:** NPU-1 App-Bildpfad `hardware_verified`; NPU-2 NCP-v26 `blocked`; NPU-3 Transformer-Lowering `planned`; NPU-4 Payload-Paketierung `implemented`.

---

## 9. Priorisierte Arbeitsliste für den autonomen Agenten

### P0 — zuerst, weil es die Glaubwürdigkeit oder den 7B-Pfad betrifft

**P0-1: Split-GGUF-Quellfingerprint vervollständigen — `done` (2026-12-02)**

- **Erledigt:** `_fingerprint_path` hasht alle Shards (Name + Bytes in stabiler Reihenfolge); `test_split_gguf_fingerprint_covers_all_shards` beweist, dass ein manipulierter zweiter Shard den Fingerprint ändert. Das vorhandene 7B-Artefakt stammt noch aus der Zeit vor dem Fix und trägt den alten Fingerprint; ein Re-Compile ist nicht erneut gelaufen.
- Aufgabe: `_fingerprint_path` für `-0000N-of-0000M`-Familien alle Shards in stabiler Reihenfolge hashen (Name + Bytes); Test mit zwei Fixture-Shards; bestehende Shard-Merge-Tests grün halten.
- Abnahme: Manifest enthält alle Shards; ein manipulierter zweiter Shard ändert den Source-Fingerprint; 7B neu kompilieren **oder** ausdrücklich dokumentieren, dass das vorhandene 7B-Artefakt noch den alten Fingerprint trägt.
- **Nicht** den Runtime-Content-SHA mit dem Source-Fingerprint verwechseln.

**P0-2: 7B-A56-GPU abgeschlossen (`2026-12-02`)**

- **Erfolg:** 4 Tokens `0,28 tok/s` (TTFT 25,7 s) und 8 Tokens `0,24 tok/s` (TTFT 24,5 s), Peak-RSS 1567,66 MB, Q8-KV 1.849.344 B, 256 MB GPU-Cache, Text „ Paris. The capital of Spain is Madrid“. Evidenz: `qwen25_7b_a56_gpu_seq_{4,8}tok.json`; der 8-Token-Lauf hat 7 gültige Telemetrie-Samples.
- **Ursache der früheren Fehlschläge:** `MADV_RANDOM` deaktivierte den Read-Ahead; `--mmap-advice sequential` (`MADV_SEQUENTIAL` + `POSIX_FADV_SEQUENTIAL`) behebt das. Der 45-Minuten-Lauf ohne Output bleibt als Evidenz dokumentiert.
- Abnahme erfüllt: JSON mit `backend=gpu`, Text und `decode_tok_s`; kein Erfolg behauptet, bevor diese Werte vorlagen.

**P0-3: File-backed CORE-Emitter (erledigt)**

- CORE wird tensorweise in `*.core.tmp` geschrieben und per `path=` in den Container gestreamt; `manifest.core_emitter.file_backed=true`.
- A56-Messung: 0.5B 5,45/2,64 tok/s (`random`/`sequential`), 3B 0,47/0,31 tok/s, jeweils 16 Tokens mit Q8-KV und Telemetrie.

**P0-4: Multi-Provider produktiv verdrahten**

- Provider-Registry an `MultiProviderCoordinator` anschließen; Timeout, Cancel, Retry, Streaming, Fehlerisolierung und Kosten-/Rate-Limit-Metadaten.
- Abnahme: eine echte Anfrage wird auf zwei konfigurierte Provider verteilt; ein absichtlich fehlschlagender Provider beeinflusst den anderen nicht; keine Secrets in Logs.
- Credentials nur über `CredentialStore`/Umgebung, niemals in Commits oder Chat.

### P1 — Produktfunktionen und Sicherheit

**P1-1: CivitAI-/Bildmodell-Provider**

- `local_artifacts/civitai.json` ist bereits eine echte Rohantwort mit 3 Checkpoints + Download-URLs. Darauf einen Adapter mit legalem Download, SHA-256 und Byte-Limit bauen; klar als „nur Download“ markieren, solange kein Bild-Backend läuft.
- Ein echter SDXL/Flux-Lauf auf GPU ist eine eigene Aufgabe, kein automatischer NPU-Erfolg.

**P1-2: Android-Download- und JNI-Härtung**

- SHA-256 und Größenlimit für Modell-Downloads, Pfad-Containment in JNI/Intent, ChatML-Tag-Injection beheben, `usesCleartextTraffic="false"`.
- Abnahme: Tests für Traversal, zu große Datei, falschen Hash; APK-Build und ein realer Smoke-Test.

**P1-3: UI-Refactor Android/Windows**

- `MainActivity.java` und `exynova_desktop.py` in Controller/Views zerlegen; `api/server.py` als gemeinsame Basis; Simple/Pro Progressive Disclosure.
- Abnahme: Katalog, Download, Chat, NPU-Studio und Navigation getrennt testbar; Android-Build + Desktop-Smoke.

**P1-4: Qwen3.5-4B und llama.cpp-Pfad**

- `inference/gguf/`-Adapter real gegen Qwen3.5-4B prüfen; Download nur auf Abruf, SHA-256, Speicherbudget.
- Abnahme: Host- und A56-Vergleich mit Text, tok/s, TTFT, RSS; keine Gated-DeltaNet-Behauptung ohne Test.

**P1-5: NPU nur mit legalem Vendor-Zugang**

- Wenn ein lizenzierter `nncontainer-gen`/NPUC für Exynos 1580 verfügbar ist: ein Segment erzeugen, mit `ennc_inspect.py` prüfen, numerisch gegen Vulkan vergleichen.
- Ohne Toolchain: **nichts** implementieren, was NPU-Codegen simuliert. `BLK-05` bleibt offen.

### P2 — Qualität und Release

- Benchmark-SSOT: eine JSON/CSV-Quelle erzeugt README-/COMPILER-Tabellen; keine handgepflegten Duplikate.
- Docs-Drift: nach jedem Lauf `PROJECT_STATE.md`, `HANDOFF_CONTEXT.md`, `docs/COMPILER.md`, `BENCHMARKS.md`, `.exynova/tasks.json` aktualisieren.
- ~~4-Bit-/Q8-KV-Cache für 7B~~ **erledigt:** `--kv-q8`, Host-Parität und A56-Werte (7B 1.849.344 B, 3B 2.396.160 B, 0.5B 811.008 B); eine Perplexity-Abweichung ist noch nicht gemessen.
- Phase 6–13 nur nach den jeweiligen Abnahmekriterien in `ROADMAP.md` starten.

---

## 10. Befehle, die der Agent beherrschen muss

### Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
ctest --test-dir build-host -C Release --output-on-failure
cargo test --manifest-path harness/rust/Cargo.toml --all-targets
ctest --test-dir build-host -C Release   # nur ExyNova: 7/7
```

**Nicht** `ctest --test-dir build-host` für `exynova-kernels` verwenden: dieses Schwester-Repo/build liegt nicht in diesem Workspace. Die **3/3** stammen aus dem separaten Kernel-Repo und sind hier nicht reproduzierbar; für einen Nachweis den dortigen Build/Testbefehl verwenden.

Erwarteter Stand in diesem Tree: Python **128/128**, Compiler **34/34**, CTest **7/7**, Cargo **8/8**, NPU-Repo **5/5**, `sync_benchmark_docs.py --check` grün. `exynova-kernels` **3/3** nur im Schwester-Repo.

### NPU-Repo (öffentlich, separat)

```bash
git clone https://github.com/mertgoevse-wq/exynova-npu
cd exynova-npu
python -m unittest discover -s tests
python ennc_inspect.py model.nnc --json
python model_to_nnc.py tflite2nnc model.tflite model.nnc
```

Das ist ein **Container-Inspector/Translator**, kein NPU-Codegen. Keine Vendor-Firmware weiterverteilen.

### Kompilieren

```bash
python tools/exynova_compile.py compile model.gguf -o model.exyllm --max-seq-len 1024

# 7B: ersten Shard übergeben; alle Geschwister müssen daneben liegen
python tools/exynova_compile.py compile \
  qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf \
  -o qwen2.5_7b_instruct_v4.exyllm --max-seq-len 1024
```

### Inspect / Verify / Lauf

```bash
python tools/exynova_compile.py inspect model.exyllm
python tools/exynova_compile.py verify model.exyllm
build-host/Release/exynova_cli.exe llm model.exyllm "The capital of France is" 8 --backend cpu --json
build-host/Release/exynova_cli.exe package model.exyllm
```

### Android/Windows bauen und installieren

```powershell
# Android APK (aapt2/d8/apksigner; kein Gradle-Projekt)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/build_android_apk.ps1
# Ausgabe: local_artifacts\ExyNovaHardwareLab-debug.apk
adb install -r local_artifacts\ExyNovaHardwareLab-debug.apk

# Windows Desktop Self-Test
python windows/exynova_desktop.py --self-test
# oder:
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/start_desktop_lab.ps1
```

### Android

```bash
adb devices                     # Seriennummer nicht in Docs/Logs übernehmen
adb push model.exyllm /data/local/tmp/model.exyllm
adb shell "/data/local/tmp/exynova_cli_v4 package /data/local/tmp/model.exyllm"
adb shell "/data/local/tmp/exynova_cli_v4 llm /data/local/tmp/model.exyllm \"The capital of France is\" 4 --backend cpu --json"
```

**Wichtig:** ADB-Seriennummern, Modellgewichte, `.exyllm`, `.nnc`, `.apk`, `.env` und `local_artifacts/` niemals committen.

### Repro

```bash
SOURCE_DATE_EPOCH=1764547200 python tools/exynova_compile.py compile ... 
```

Zwei Builds mit identischem `SOURCE_DATE_EPOCH` müssen byte-identisch sein; Datei-SHA getrennt vom Content-SHA prüfen.

---

## 11. Git- und Sicherheitsregeln

### Aktueller Arbeitsbaum

**32 Einträge, 24 modifiziert + 8 untracked.** **Nicht** blind `git add -A`.

| # | Status | Pfad | Einordnung |
|---:|---|---|---|
| 1 | `M` | `.exynova/decisions/DEC-004.json` | pre-existing, nicht Teil dieses Handoffs |
| 2 | `M` | `.exynova/tasks.json` | Aufgabenstand, 7B aktualisiert |
| 3 | `M` | `.gitignore` | pre-existing |
| 4 | `M` | `BENCHMARKS.md` | 7B-Tabelle |
| 5 | `M` | `CHANGELOG.md` | 7B/Teststand |
| 6 | `M` | `COMPATIBILITY_MATRIX.md` | K-Quants korrigiert |
| 7 | `M` | `FEATURE_MATRIX.md` | Compiler/CTest |
| 8 | `M` | `HANDOFF_CONTEXT.md` | 7B |
| 9 | `M` | `HARDWARE_CAPABILITIES.md` | 7B/CTest |
| 10 | `M` | `OPEN_QUESTIONS.md` | pre-existing |
| 11 | `M` | `PROJECT_STATE.md` | 7B/Teststand |
| 12 | `M` | `README.md` | 7B/CTest |
| 13 | `M` | `ROADMAP.md` | 7B/CTest |
| 14 | `M` | `compiler/exynova_compile/cli.py` | Compiler |
| 15 | `M` | `compiler/exynova_compile/container.py` | Streaming/SHA |
| 16 | `M` | `compiler/exynova_compile/frontends/gguf.py` | K-Quants/Shards |
| 17 | `M` | `compiler/exynova_compile/pipeline.py` | Verify/Parameter |
| 18 | `M` | `docs/COMPILER.md` | 7B/Teststand |
| 19 | `M` | `docs/HARDWARE_EVIDENCE.md` | CTest/NPU-Abgleich |
| 20 | `M` | `docs/PROJECT_STATUS.md` | historischer Stand markiert |
| 21 | `M` | `harness/router/__init__.py` | Router-Export |
| 22 | `M` | `harness/router/router.py` | Router |
| 23 | `M` | `tests/test_compiler_compile.py` | 34 Compiler-Tests |
| 24 | `M` | `windows/exynova_desktop.py` | pre-existing Legacy-UI |
| 25 | `??` | `ANTIGRAVITY_HANDOFF.md` | **dieses Dokument** |
| 26 | `??` | `docs/FOLLOW_UPS.md` | priorisierte Liste |
| 27 | `??` | `harness/router/multi_provider.py` | Multi-Provider |
| 28 | `??` | `harness/swarm/` | vorbereitet, Phase 7 |
| 29 | `??` | `integrations/` | vorbereitet |
| 30 | `??` | `tests/test_multi_provider.py` | 6 Tests |
| 31 | `??` | `tools/research/` | vorbereitet |
| 32 | `??` | `tools/vision/` | vorbereitet |

- **Kein Commit, Push oder Release ohne ausdrückliche Nutzerfreigabe.** Keine unzusammenhängenden Dateien in einen Commit mischen.
- Vor einem Commit zuerst `git diff -- <pfad>` prüfen; pre-existing Änderungen nicht „aufräumen“.
- Remote: `https://github.com/mertgoevse-wq/exynova-compute-sdk` (privat). Öffentlich ist nur `exynova-npu`.

### Nie committen

- `.exyllm`, `.nnc`, `.apk`, Modellgewichte, `local_artifacts/`
- `.env`, API-Keys, Tokens, DPAPI-Dateien, `secrets.*`
- ADB-Seriennummern oder Geräte-Fingerprints in Dokumentation/Logs
- Screenshots mit Keys, privaten Pfaden oder Seriennummern

### Lizenzen

- Apache-2.0-Projekt; **keine GPL/AGPL**-Abhängigkeiten.
- Keine Copyleft-Audio-/Video-/ML-Libs ohne Prüfung.
- Keine Extraktion oder Weiterverteilung von Samsung-Firmware/Proprietär-Tools.
- Kein Header-Spoofing, keine Umgehung von Auth, Paywalls, CAPTCHAs, Rate-Limits oder SELinux.

### Autonomie

Standard ist `hybrid`. `destructive` ist **immer** gated. Netzwerk-, Geräte- und Schreibaktionen außerhalb des Workspace brauchen Freigabe. Keine echten Orders, keine Deploys, keine Löschungen ohne Auftrag.

---

## 12. Was der Agent **nicht** tun darf

1. **Keine Fake-Ergebnisse.** Kein „NPU läuft“, wenn nur der Vulkan-Pfad lief. Kein „7B auf A56“, wenn nur CPU lief. Kein „schneller“, ohne Messung.
2. **Keine stillen Fallbacks.** Quant-/Backend-Fehler müssen abbrechen oder explizit als Fallback sichtbar sein.
3. **Keine Dequant-Änderung** ohne byte-identischen Test gegen `gguf.quants.dequantize`.
4. **Keine GGUF-Orientierung „vereinfachen“** (kein zusätzliches `.T`).
5. **Keine tied-Head-Doppelzählung** wieder einführen.
6. **Keine NPU-Codegen-Simulation** ohne Vendor-Compiler.
7. **Keine GPL/AGPL-Abhängigkeit.**
8. **Keine Secrets/Seriennummern/Modelle committen.**
9. **Keine ungefragten großen Rewrites** an verifiziertem Compiler/Runtime; erst Tests, dann kleine Änderung.
10. **Keine Phasen 6–13** starten, solange P0/P1 und die Phase-4-Abnahme offen sind.

---

## 13. Erste 10 Aktionen für Antigravity

1. `git status --short` und `git diff --stat` lesen; keine fremden Änderungen zurücksetzen.
2. `PROJECT_STATE.md`, `ROADMAP.md`, `SECURITY_MODEL.md`, `docs/COMPILER.md`, `docs/FOLLOW_UPS.md` lesen.
3. Testbasis ausführen: Python, CTest, Cargo; Ergebnisse notieren.
4. P0-1 (Split-Fingerprint) implementieren und testen.
5. P0-3 (file-backed CORE) implementieren und Peak-RSS messen.
6. P0-2 (7B-GPU) mit Speichertelemetrie erneut versuchen; Ergebnis ehrlich dokumentieren.
7. P0-4 (Multi-Provider) an Provider-Registry/Timeout/Retry anschließen.
8. P1-1 (CivitAI) nur als Downloadpfad oder mit echtem Bild-Backend umsetzen.
9. P1-2/P1-3 (Android-Härtung/UI) in kleinen, testbaren Schritten beginnen.
10. Nach jedem grünen Schritt Docs/Tasks aktualisieren und einen **kleinen, thematischen** Commit vorschlagen — nicht ausführen, bis der Nutzer zustimmt.

---

## 14. Copy-&-Paste-Prompt für Antigravity

```text
Du arbeitest autonom im Repository ExyNova unter C:\Users\Win11 Pro\Projects\ExyNova.

Lies zuerst vollständig:
1. ANTIGRAVITY_HANDOFF.md
2. AGENTS.md
3. PROJECT_STATE.md
4. ROADMAP.md
5. SECURITY_MODEL.md
6. docs/COMPILER.md
7. docs/FOLLOW_UPS.md

Arbeite ausschließlich auf Basis verifizierter Evidenz. Verwende die Statuslegende
aus dem Handoff. Behaupte niemals einen NPU-LLM-Lauf, einen 7B-GPU-Lauf oder einen
Speedup ohne konkrete Messung. Keine Fake-Ergebnisse, keine stillen Fallbacks,
keine GPL/AGPL-Abhängigkeiten, keine Secrets, keine ADB-Seriennummern, keine
Modellgewichte committen.

Beginne mit P0-1 (Split-GGUF-Quellfingerprint), dann P0-3 (file-backed CORE),
dann P0-2 (7B-A56-GPU ehrlich testen), dann P0-4 (Multi-Provider produktiv).
Nach jedem Schritt: betroffene Tests ausführen, Docs aktualisieren, Ergebnis
mit Datei-/Content-Hash und Messwerten belegen. Commits/Push/Deploy nur nach
ausdrücklicher Freigabe. Der Arbeitsbaum enthält fremde Änderungen: nicht
git add -A, nicht resetten, nicht ungefragt committen.
```

---

## 15. Kontaktpunkte / SSOT

| Thema | Datei |
|---|---|
| Projektstatus | `PROJECT_STATE.md` |
| Roadmap & Abnahme | `ROADMAP.md` |
| Compiler-Details | `docs/COMPILER.md` |
| Provider | `PROVIDER_MATRIX.md` |
| Sicherheit | `SECURITY_MODEL.md` |
| Architektur | `ARCHITECTURE.md` |
| Offene Follow-ups | `docs/FOLLOW_UPS.md` |
| Aufgabenstatus | `.exynova/tasks.json` |
| NPU-Wahrheit | `docs/NPU_REVERSE_ENGINEERING.md`, öffentliches `exynova-npu`-Repo |
| Benchmarks | `BENCHMARKS.md`, `HARDWARE_CAPABILITIES.md` |

**Kurzfazit:** Der Compiler- und 0.5B–7B-GPU-Pfad ist die stärkste, real belegte Achse; 7B läuft jetzt auch auf der A56-GPU (4/8 Tokens, 0,24–0,28 tok/s). NPU-LLM bleibt extern blockiert. Die nächsten sinnvollen Arbeiten sind der NCP-v26-Diff, Prefix-/KV-Reuse und die Produktverdrahtung des Multi-Provider-Routers — nicht weitere Behauptungen.
