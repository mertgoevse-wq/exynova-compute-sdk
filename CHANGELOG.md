# ExyNova — Changelog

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
