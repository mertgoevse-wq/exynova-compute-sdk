# ExyNova — Modulare Plattform-Architektur (SSOT)

Hybrid-Architektur gemäß bestätigter Entscheidung **`DEC-001` (2026-12-01)**: Ein gemeinsamer Kern unter einheitlichen JSON-Verträgen ([`contracts/v1/`](contracts/v1/)) kombiniert **Python 3.14**, **Rust 1.100**, **Node v24** und **C++17 / Vulkan / ENN** ohne unnötige Rewrites oder GPL-Abhängigkeiten.

## 1. Implementierte Schichten (Stand Phase 1–3)

| Schicht | Verzeichnis & Tech | Konkrete Aufgabe im Gesamtsystem |
|---|---|---|
| **Plattformverträge** | `contracts/v1/` (JSON Schema + Python) | Verbindliches Nachrichten-, Tool-, Event-, Checkpoint-, Provider-, Telemetrie- & Task-Format; `check_workspace_path_safe`, `redact_secrets`, `evaluate_permission` |
| **Native Guard & Search** | `harness/rust/` (Rust `1.100.1`, 0 Externe Crates) | Kompilierte Native Binary `exynova-guard.exe` für schnelle Workspace-Suche, Pfad-/NTFS-Junction-Prüfung, Secret-Redacting und FIPS-180-4 SHA-256 Fingerprinting |
| **ExyNova Core** | `harness/` (Python `3.14.7`, SQLite `3.50.6` FTS5) | Deterministischer 16-Schritte-Agent-Loop (`ExyNovaAgent`), Context Compaction, 6-Schichten-PolicyEngine, Checkpoints, Loop-Breaker, `AdaptiveRouter`, `symbol_lookup` |
| **Provider Engine & Auth** | `providers/` (Python Stdlib + `crypt32` DPAPI) | Katalog für **16 Provider**, Windows DPAPI CredentialStore (`.exynova/secrets.dpapi.json`), OpenRouter PKCE `S256`, OpenAI-/Gemini-/`agy`-/`exynova_cli`-Adapter |
| **MCP Bridge (Stdio)** | `apps/node_bridge/` (Node `v24.22.1` ESM, 0 npm deps) | Stdio JSON-RPC 2.0 MCP-Server (`exynova_list_providers`, `exynova_validate_path`, `exynova_hardware_summary`) für IDE-/Agenten-Kopplung |
| **Unified CLI & Local API** | `apps/cli/`, `api/server.py`, `scripts/exynova.cmd` | `doctor`, `providers list/fetch/test/set-key/openrouter-pkce`, `chat`, `code`, `resume`, `benchmark`, `serve` (gehärteter `127.0.0.1` Server mit Bearer + Origin-Block + CSP Artifacts) |
| **Compute SDK & Kernels** | `backends/vulkan/`, `backends/npu_enn/`, `runtime/`, `sdk/`, [`exynova-kernels`](../exynova-kernels) | Xclipse-540-Vulkan-Kernels (13 SPIR-V-Shader inkl. Wave64 `matvec_q4_0_tiled4`), ENN `2.3.30` NPU, `LlmEngine v3`, Android JNI + CLI |
| **Model Compiler (Phase 3.5)** | `compiler/exynova_compile/` (Python/numpy), `runtime/src/exyllm_package.cpp`, `runtime/src/sha256.cpp` | HF-safetensors-/GGUF-Frontend → typisierte IR → Passes/Plan → **eine** `.exyllm v4`-Datei (CORE + TOK + PLAN + optionale NPU-Payloads + Manifest + SHA-256/CRC32); `exynova compile`, `repack`, `package`; NPU-Status explizit (`blocked`/`packaged`) |

## 2. Weitere Produktbereiche (Phasen 4–13 Roadmap)

- **Phase 4 (`inference/gguf/`):** Anbindung von `llama.cpp` / GGUF für **Qwen3.5-4B** (Gated DeltaNet + Partial M-RoPE + ViT) & Vulkan Batched Prefill.
- **Phase 5 (`apps/android/`, `windows/`):** Vereinheitlichte `Simple` / `Pro IDE` / `Swarm`-Oberflächen über `api/server.py` (Schließen der Desktop-/Android-Audit-Befunde).
- **Phase 6–13 (`memory/`, `harness/swarm/`, `tools/vision/`, `tools/music/`, `integrations/`):** Erweitertes Gedächtnis, Git-Worktree Swarm, Observe–Act–Verify, FL-Studio/Harmonora-Audio-Studio, `TradeOra` `PAPER_ONLY`-Finance-Bridge, Model Arena & Training Pipeline.
