# ExyNova — Feature Matrix (SSOT)

Statuswerte: `VERIFIED` / `PARTIALLY VERIFIED` / `EXPERIMENTAL` / `UNSUPPORTED` / `BLOCKED` / `NOT TESTED` (bzw. `PLANNED`).

| Produktbereich / Feature | Aktueller Status | Belegte Evidenz / Lücken | Phase |
|---|---|---|---|
| **ExyNova Core (16-Step Agent Loop, SQLite+FTS5, Policy, Compaction)** | `VERIFIED` (Host E2E) | `tests/test_phase1_e2e_harness.py` (`3/3 PASS`), löst Coding-Bug + Test-Verifikation + Resume + Loop-Break; `apps/cli/exynova_cli.py code` verdrahtet | Phase 1 (Done Host) |
| **Rust Guard & Fast Search (`harness/rust/exynova-guard.exe`)** | `VERIFIED` | Rust `1.100.1` global installiert, `clippy` 0 Warnings, `cargo test` `8/8 PASS`, SHA-256 Parität zu Python | Phase 1–3 |
| **Node v24 ESM MCP Bridge (`apps/node_bridge/exynova-mcp-server.mjs`)** | `VERIFIED` | Pure Node v24.22.1 (0 npm deps), stdio JSON-RPC `initialize` / `tools/list` / `tools/call` getestet (`test_phase2_providers.py`) | Phase 2–6 |
| **Provider Engine (16 Provider + DPAPI + PKCE + Live `/models`)** | `VERIFIED` (Katalog) / `PARTIALLY VERIFIED` (Chat) | `test_phase2_providers.py` (`7/7 PASS`), 10 Provider-Kataloge live abgerufen (`openrouter` 469, `kilo` 461, `orcarouter` 214, `bazaarlink` 139, `huggingface` 98, `llm7` 87, `bynara` 47, `nvidia-nim` 30, `antigravity-cli` 20, `exynova-native` 6); Live-Chat gegen Cloud-Keys folgt mit Nutzerschlüsseln | Phase 2 |
| **Hardened Localhost Control API (`api/server.py`) & CLI (`apps/cli/`)** | `VERIFIED` (Host) | `127.0.0.1`-Bind, Bearer-Auth (`401`), Origin-CSRF-Block (`403`), `2 MiB`-Limit, CSP-Sandboxed Artifact Viewer, Project Indexer (`symbol_lookup`) | Phase 3 |
| **C++17 Compute SDK & Vulkan Wave64 (`matvec_q4_0_tiled4`)** | `VERIFIED` | Host CTest `6/6`, `exynova-kernels` CTest `3/3`, A56 `test_vulkan_compute` `0 failure(s)` (`2.06×` FFN `4096×1536`, `M >= 1536` Dispatch) | Phase 0 / 4 |
| **Benchmark Chart Generator (`tools/generate_benchmark_charts.py`)** | `VERIFIED` (Clean) | Hartcodierte Fallback-Messwerte aus `build_llm_chart` entfernt (gibt `""` bei fehlenden JSON-Keys zurück) | Phase 5 Vorab-Fix |
| **`LlmEngine v3` (`.exyllm`) vs Qwen3.5-4B / `llama.cpp` GGUF** | `PARTIALLY VERIFIED` | `LlmEngine v3` für Qwen2.5/SmolLM2/Llama verifiziert (`2.3×+` auf GPU); **Qwen3.5-4B** & GGUF-Adapter Ziel für Phase 4 | Phase 4 |
| **Samsung ENN `2.3.30` physische NPU (`/dev/vertex10`)** | `PARTIALLY VERIFIED` | 5/5 Samsung-`.nnc`-Modelle auf physischer NPU verifiziert; eigene LLMs auf NPU **BLOCKED (`BLK-05`)** durch `NCP v26` | Forschung |
| **Windows Desktop (`windows/exynova_desktop.py`) & Android Lab v6** | `EXPERIMENTAL` / `VERIFIED` (Legacy) | Bestand läuft, Anbindung an gehärtete Core-API (`api/server.py`) & Download-SHA-256 in Phase 5 | Phase 5 |
| **Multi-Agent Swarm, Vision/UI-Control, Musikstudio, Research, TradeOra, Bench** | `NOT TESTED` (`PLANNED`) | Modulverträge & No-GPL-/PAPER_ONLY-Grenzen festgelegt; Umsetzung ab Phase 7–12 | Phase 7–12 |
