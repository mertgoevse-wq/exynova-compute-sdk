# ExyNova — Changelog

## Phase 3.5 — `exynova-compile` & Single-File `.exyllm v4` (`2026-12-01`)

### Added
- **Model Compiler (`compiler/exynova_compile/`):** HF-safetensors-Frontend (BF16/F16/F32, sharded, tied embeddings, Qwen2-QKV-Bias), GGUF-Parser mit Dequant für F32/F16/BF16/Q8_0/Q4_0 (K-Quants werden explizit abgelehnt), typisierte IR, Passes (SwiGLU-Fusion, Quantisierung, FLOP-/Memory-Plan), Backend-Planner (Vulkan/CPU/NPU), Container-Writer, numpy-Referenz und `repack` für v3-Modelle.
- **`.exyllm v4` Runtime:** 40-Byte-Header, JSON-Manifest, Section-Tabelle, 4096-Alignment, SHA-256 über das Gesamtpaket, CRC32 je Sektion, Streaming-Load des `CORE`-Streams, eingebetteter `ETOK`-Tokenizer und binärer `EXEP`-Plan (`runtime/src/exyllm_package.cpp`, `sha256.cpp`).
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
