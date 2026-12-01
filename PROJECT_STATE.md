# ExyNova — Aktueller Projektstand (`PROJECT_STATE.md`, SSOT)

**Stand:** `2026-12-01T19:05+01:00` · **Aktive Phase:** `Phasen 0–3 abgeschlossen · Phase 3.5 Compiler auf Host + A56-GPU hardware-verifiziert · Phase 4 GGUF/llama.cpp-Brücke implementiert · NPU-Inferenz BLOCKED (BLK-05)`

## 1. Abgeschlossene & verifizierte Bausteine

- **Phase 0 (`done`):** Forensischer Audit, `contracts/v1/` (7 Schemas + Security-Validator), erweiterte `exynova_cli`-Ablation, alle SSOT-Dokumente.
- **Entscheidungen:** `DEC-001` (Hybrid-Monorepo), `DEC-002` (16-Provider-Katalog), `DEC-003` (Phasen 1–4 zuerst), `DEC-004` (Qwen3.5-4B auf Abruf), **`DEC-005` (Single-File-Compiler `.exyllm v4` + ehrlicher NPU-Status)**.
- **Phase 1 (`host_tested`):** `harness/` (16-Schritte-Agent, SQLite+FTS5, PolicyEngine, ContextCompactor, ToolRegistry, symbol_lookup, AdaptiveRouter) + Rust `exynova-guard.exe`.
- **Phase 2 (`host_tested`):** 16 Provider, DPAPI CredentialStore, OpenRouter PKCE, Node v24 MCP-Server; Live-`/models`: openrouter 469, kilo 461, orcarouter 214, bazaarlink 139, huggingface 98, llm7 87, bynara 47, nvidia-nim 30, antigravity-cli 20, exynova-native 6.
- **Phase 3 (`hardware_verified`):** gehärteter `127.0.0.1` Control-/Artifact-Server, unified CLI, Wave64 Vulkan-Kernel #13 (`matvec_q4_0_tiled4`, `2.79×` bei `4096×1536` auf A56), Fake-Fallbacks aus den Chart-Tools entfernt.
- **Phase 3.5 — `exynova-compile` (`hardware_verified`, GPU):** HF-safetensors- und GGUF-Frontend → typisierte IR → Passes (SwiGLU-Fusion, Quantisierung, FLOP-/Memory-Plan) → Backend-Plan (Vulkan/CPU/NPU) → **eine** `.exyllm v4`-Datei (CORE + TOK + PLAN + optionale NPU-Payloads + Manifest + SHA-256/CRC32). `repack` migriert bestehende v3-Modelle byte-identisch. Siehe [`docs/COMPILER.md`](docs/COMPILER.md).

## 2. Compiler-Evidenz (`2026-12-01`)

| Prüfung | Ergebnis |
|---|---|
| Synthetisches HF-Modell → v4 → numpy-Referenz vs. C++-Runtime | identische Greedy-Token `[96,123,126,17,101,100]` |
| SmolLM2-135M-Instruct (BF16) → `q4_0` mixed | **8 s**, **148,61 MiB** eine Datei (Quelle 256,60 MiB), 134.515.008 Parameter (tied head einmal gezählt), SHA-256 `357341…fee25` |
| Host-CPU-Lauf | 24 Tokens kohärent, **5,56 tok/s** |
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
- Auf dem angeschlossenen A56 (Android 17) liefert `EnnInitialize` aus einer Shell **`ENN_RET_FAILED (1)`** (`/dev/vertex10` existiert, `rw=NO`); NNAPI meldet **nur `nnapi-reference` (CPU)**, `accelerator_count=0`.
- Der Compiler schreibt diesen Status mit Begründung in jedes Paket (`plan.npu.status=blocked`), platziert **keine** Ops auf `NPU_ENN` und bezeichnet GPU-Arbeit nie als NPU.

## 4. Test-Nachweise (alle nach dem letzten Edit ausgeführt)

- `python -m unittest discover -s tests -p "test_*.py"`: **`40/40 PASS`** (inkl. 23 Compiler-Tests: HF, GGUF-F32/Q4_0, Repack, CPU-/GPU-Plan, NPU)
- `cargo test --manifest-path harness/rust/Cargo.toml`: **`8/8 PASS`**
- `ctest --test-dir build-host -C Release --output-on-failure`: **`7/7 PASS`** (inkl. `test_exyllm_v4`)
- `exynova-kernels` `ctest --test-dir build-host -C Release`: **`3/3 PASS`**
- `SM-A566B` `test_vulkan_compute`: **`0 failure(s)`** (`MatVec Q4_0 Tiled4 4096×1536` `306.64 µs`, `2.79×`)
- A56 `exynova_cli package smollm2_v4.exyllm`: **SHA-256 auf dem Gerät verifiziert**, Plan `nodes=363 segments=182 npu=blocked`, FLOPs 269,0 M/token

## 5. Nächste Schritte

1. **Phase 4:** Qwen3.5-4B/GGUF real laden und im Agent-Loop vergleichen (Adapter + `ModelManager` + llama.cpp-Bridge stehen; Download/Test offen).
2. **NPU-Track:** ENN im App-Kontext wiederbeleben (Hardware-Lab-APK, `EnnInitialize`), danach NCP-v26-Emitter/Vendor-Compiler evaluieren; erst dann Transformer-Segmente numerisch gegen GPU verifizieren.
3. **Phase 5:** Android/Windows-UI auf den v4-Compiler und die gehärtete API umstellen (inkl. `package`-Ansicht und Modell-Download mit SHA-256).
