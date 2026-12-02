# ExyNova — Changelog

## Streaming-CORE, Desktop-Split & NPU-Lowering-Plan (`2026-12-02`)

- **A56-GPU-Premiere (echte Läufe):** Qwen2.5-0.5B Q4_0 läuft auf der
  Vulkan-GPU des A56 (8 Tokens, `decode 7,69 tok/s`, `peak_rss 454,37 MB`,
  mmap-Gewichte, Evidenz `local_artifacts/evidence/qwen25_0.5b_a56_gpu_8tok.json`);
  Qwen2.5-1.5B ebenfalls (8 Tokens, `decode 2,16 tok/s`, `peak_rss 1130,23 MB`,
  Evidenz `qwen25_1.5b_a56_gpu_8tok.json`). Qwen2.5-3B ebenfalls:
  6 Tokens, `decode 1,24 tok/s`, `peak_rss 1884,97 MB`, Text „ Paris. The capital
  of Spain“, Evidenz `qwen25_3b_a56_gpu_6tok.json`. Damit laufen alle drei
  kleineren Modelle nativ auf der A56-GPU; 7B bleibt offen.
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
- **Qwen2.5-0.5B/1.5B/3B/7B v4:** alle aus Q4_K_M-GGUF kompiliert, embedded Tokenizer, eine Datei, Host- und A56-Lauf. 0.5B: 621,46 MiB, 494.032.768 Parameter, Content-SHA `1c0acb4…fe2a9`; 1.5B: 1,44 GiB, 1.543.714.304 Parameter, `2ebbdbec…276de`; 3B: 2,52 GiB, 3.085.938.688 Parameter, `d3ccd178…f0a05`; 7B: 5,39 GiB, 7.615.616.512 Parameter, `50edd0dd…f1602`, Datei-SHA `b8f440a0…04ea1`; Host 0,14 tok/s, A56-CPU 0,07 tok/s, A56-GPU Exit 255 ohne Output.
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
