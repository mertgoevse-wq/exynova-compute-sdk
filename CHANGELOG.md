# ExyNova — Changelog

## Phase 3.5 — `exynova-compile` & Single-File `.exyllm v4` (`2026-12-01`)

### Added
- **Model Compiler (`compiler/exynova_compile/`):** HF-safetensors-Frontend (BF16/F16/F32, sharded, tied embeddings, Qwen2-QKV-Bias), GGUF-Parser mit Dequant für F32/F16/BF16/Q8_0/Q4_0 (K-Quants werden explizit abgelehnt), typisierte IR, Passes (SwiGLU-Fusion, Quantisierung, FLOP-/Memory-Plan), Backend-Planner (Vulkan/CPU/NPU), Container-Writer, numpy-Referenz und `repack` für v3-Modelle.
- **`.exyllm v4` Runtime:** 40-Byte-Header, JSON-Manifest, Section-Tabelle, 4096-Alignment, SHA-256 über das Gesamtpaket, CRC32 je Sektion, Streaming-Load des `CORE`-Streams, eingebetteter `ETOK`-Tokenizer und binärer `EXEP`-Plan (`runtime/src/exyllm_package.cpp`, `sha256.cpp`).
- **CLI:** `exynova_cli package <model>` (Plan + Integritätsprüfung), `llm --token-ids`, JSON-Felder `package_v4`, `plan`, `token_ids`, `npu_status`; `exynova compile` / `python tools/exynova_compile.py` (`compile|repack|inspect|verify`).
- **NPU-Paketierung:** `--npu-segments DIR` mit `npu_segments.json`; ENNC/TFL3-Magic-Check, `NPU0…`-Sektionen, Plan-Status `packaged`, `--npu require` ohne Fake-Fallback.
- **Tests:** `tests/test_compiler_compile.py` (11/11) inkl. Cross-Language-Parität, Tamper-Erkennung und reproduzierbaren Builds; `test_exyllm_v4` (5/5).
- **Dokumentation:** [`docs/COMPILER.md`](docs/COMPILER.md), ROADMAP Phase 3.5 + NPU-Track, `DEC-005`, aktualisierte SSOT-Matrizen.

### Verified
- **SmolLM2-135M-Instruct** → **148,52 MiB** eine `.exyllm v4` (Quelle 256,60 MiB) in 10 s; Host-CPU 5,56 tok/s; **A56 Vulkan 7,11 tok/s**, TTFT 671 ms, 280 MiB RSS; 24 Token-IDs identisch zum Host; v4 auf Parität zur v3-Baseline (6,67–7,26 tok/s).
- **NPU bleibt ehrlich blockiert:** Shell-`EnnInitialize` → `ENN_RET_FAILED (1)`, `/dev/vertex10 rw=NO`, NNAPI `0` Acceleratoren, kein NCP-v26-Compiler.

### Fixed
- `from_hf_tokenizer_json` akzeptiert kleine Vokabulare (Fixture-Tests) statt sie fälschlich abzulehnen.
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
