# ExyNova — Aktueller Projektstand (`PROJECT_STATE.md`, SSOT)

**Stand:** `2026-12-01T18:17+01:00` · **Aktive Phase:** `Phasen 0–3 Kernbasis auf Host verifiziert · Vulkan Wave64 Kernel auf A56 & in exynova-kernels verifiziert · Bereit für Phase 4`

## 1. Abgeschlossene & verifizierte Bausteine

- **Phase 0 (`done`):** Forensischer Audit, `contracts/v1/` (7 Schemas + Security-Validator), erweiterte `exynova_cli`-Ablation, alle SSOT-Dokumente.
- **Entscheidungen (`RESOLVED`):**
  - `DEC-001`: Hybrid-Monorepo (**Python 3.14 + Rust `1.100.1` + Node `v24` + C++17/Vulkan**; `exynova-kernels` separat mit neuen optimierten Kernels synchronisiert).
  - `DEC-002`: **16-Provider-Katalog** inkl. Live-`/models`-Abruf (`omniroute`, `antigravity-cli`, `openrouter`, `kilo`, `groq`, `nvidia-nim`, `orcarouter`, `bazaarlink`, `llm7`, `bynara`, `bluesminds`, `agentrouter` ohne Header-Spoofing, `gemini-api`, `huggingface`, `custom-http`, `exynova-native`).
  - `DEC-003`: Phasen 1–4 zuerst, danach `Harmonora` (Phase 9) & `TradeOra` `PAPER_ONLY` (Phase 11).
- **Phase 1 (`host_tested`):** `harness/` (16-Schritte `ExyNovaAgent`, SQLite+FTS5 Sessions/Checkpoints, `PolicyEngine`, `ContextCompactor`, `ToolRegistry`, `symbol_lookup` Project Indexer, `AdaptiveRouter`) + natives Rust Binary `harness/rust/target/release/exynova-guard.exe` (`8/8 cargo test PASS`, `0 clippy warnings`).
- **Phase 2 (`implemented`, Katalog live getestet):** `providers/` (16 Provider, Windows DPAPI `CredentialStore`, OpenRouter PKCE `S256`, OpenAI/Gemini/`agy`/Offline-Adapter) + Pure Node v24 MCP-Server (`apps/node_bridge/exynova-mcp-server.mjs`). Live-Abruf: `openrouter` (`469`), `kilo` (`461`), `orcarouter` (`214`), `bazaarlink` (`139`), `huggingface` (`98`), `llm7` (`87`), `bynara` (`47`), `nvidia-nim` (`30`), `antigravity-cli` (`20`), `exynova-native` (`6`).
- **Phase 3 (`host_tested`):** Abgesicherter `127.0.0.1` Control- & Artifact-Server (`api/server.py`) und einheitliches CLI (`apps/cli/exynova_cli.py`, `scripts/exynova.cmd`).
- **Compute-Optimierung & Chart-Fix:** Wave64 Vulkan-Shader #13 `matvec_q4_0_tiled4.comp` auf Galaxy A56 verifiziert (**`2.79×`** bei `4096×1536`, `0 failure(s)`), in [`exynova-kernels`](../exynova-kernels) übernommen (`3/3 ctest`), Fallback-Fakewerte aus `tools/generate_benchmark_charts.py` entfernt.

## 2. Test-Nachweise (alle nach letztem Edit ausgeführt)

- `python -m unittest discover -s tests -p "test_*.py" -v`: **`17/17 PASS`**
- `cargo test --manifest-path harness/rust/Cargo.toml`: **`8/8 PASS`**
- `ctest --test-dir build-host -C Release --output-on-failure`: **`6/6 PASS`**
- `exynova-kernels` `ctest --test-dir build-host -C Release`: **`3/3 PASS`**
- `SM-A566B` `test_vulkan_compute`: **`0 failure(s)`** (`MatVec Q4_0 Tiled4 4096×1536` `306.64 µs`, `2.79×`)
