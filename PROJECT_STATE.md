# ExyNova — Aktueller Projektstand (`PROJECT_STATE.md`, SSOT)

**Stand:** `2026-12-01T21:45+01:00` · **Aktive Phase:** `Phasen 0–3 abgeschlossen · Phase 3.5 Compiler v4 für Qwen2.5-0.5B/1.5B/3B (A56 GPU) und 7B (Host + A56 CPU) verifiziert · K-Quant-GGUF (Q4_K/Q6_K/Q5_0) · NPU-Bildmodelle im App-Kontext live, NPU-LLM BLOCKED (BLK-05)`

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
| **Qwen2.5-7B Host/A56** | Host CPU **0,14 tok/s**, 5,66 GB RSS, TTFT 67,0 s, Text „Paris. The capital“; A56 CPU **0,07 tok/s**, 4,95 GB RSS, TTFT 116,6 s, Text „Paris. The capital“; A56 GPU-Ladeversuch **Exit 255, ohne Output** (kein GPU-Erfolg) |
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

- `python -m unittest discover -s tests -p "test_*.py"`: **`106/106 PASS`** (inkl. 29 Compiler-Tests: HF, GGUF-F32/Q4_0/Q4_K/Q6_K/Q5_0, Sharding, Orientierung, Repack, CPU-/GPU-Plan, NPU; 6 Multi-Provider-Tests; 28 SSOT-/Controller-/NPU-Tests)
- `python tools/sync_benchmark_docs.py --check`: **grün** — SSOT, alle 7 Docs-Tabellen (README + 5 i18n + BENCHMARKS) und 16 Evidenzdateien stimmen überein
- Standalone-NPU-Repo: **`5/5 PASS`** (`local_artifacts/exynova-npu-repo`, öffentlich)
- `cargo test --manifest-path harness/rust/Cargo.toml`: **`8/8 PASS`**
- `ctest --test-dir build-host -C Release --output-on-failure`: **`7/7 PASS`** (inkl. `test_exyllm_v4`)
- `exynova-kernels` `ctest --test-dir build-host -C Release`: **`3/3 PASS`**
- `SM-A566B` `test_vulkan_compute`: **`0 failure(s)`** (`MatVec Q4_0 Tiled4 4096×1536` `306.64 µs`, `2.79×`)
- A56 `exynova_cli package smollm2_v4.exyllm`: **SHA-256 auf dem Gerät verifiziert**, Plan `nodes=363 segments=182 npu=blocked`, FLOPs 269,0 M/token

## 5. Nächste Schritte

1. **Skalierung:** Qwen2.5-7B ist kompiliert, auf Host und A56-CPU gelaufen (Heap); A56-GPU ist nicht verifiziert. Zwei Versuche vom 2026-12-02 belegen den Speicherblocker: GPU 45 min ohne Output (`VmRSS≈0,9 GiB`, I/O-blockiert), mmap-CPU 42 min ohne Token (`VmRSS≈1,38 GiB` vs. 4,95 GiB Heap). Der file-backed CORE-Emitter ist implementiert (tensorweises Schreiben in `*.core.tmp`); als Nächstes: 3B auf dem A56 messen (GPU + mmap-CPU), damit die Gewichte nachweislich aus der Datei kommen, danach 7B erneut.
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
- **Qwen2.5-3B Q4_0 auf Vulkan GPU:** gestartet, blieb im Datei-I/O-Wait
  (`RSS 1,44 GB`, `state D`, kein Ergebnis) — ehrlich offen, nicht als Erfolg
  gezählt; Evidenz `local_artifacts/evidence/qwen25_3b_a56_gpu_6tok.json`.
- **Folge:** die 0.5B/1.5B-Zahlen sind der erste echte GPU-LLM-Lauf auf dem
  Gerät; als Nächstes: 3B mit kürzerer Sequenz/KV-Quant abschließen, dann 7B
  erneut versuchen und den NPU-Plan gegen einen lizenzierten `nncontainer-gen`
  diffen.
