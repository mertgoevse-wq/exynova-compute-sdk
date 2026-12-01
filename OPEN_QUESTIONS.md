# ExyNova — Offene Produktentscheidungen (OPEN_QUESTIONS.md)

## Abgeschlossene Interviewrunde 1 (`2026-12-01`)

1. **`DEC-001` (RESOLVED):** Hybrid-Architektur direkt im `ExyNova`-Monorepo: **Python 3.14 Core** + **Rust (`exynova-guard`)** + **Node v24 (`apps/node_bridge` MCP)** + **C++17 / Vulkan / ENN Compute**; `exynova-kernels` bleibt separat öffentlich und übernimmt verifizierte optimierte Kernels.
2. **`DEC-002` (RESOLVED):** Kombi-Start Cloud + Lokal mit Live-`/models`-Abruf für **16 Provider** (`omniroute`, `antigravity-cli`, `openrouter`, `kilo`, `groq`, `nvidia-nim`, `orcarouter`, `bazaarlink`, `llm7`, `bynara`, `bluesminds`, `agentrouter` über Key ohne Header-Spoofing, `gemini-api`, `huggingface`, `custom-http`, `exynova-native`).
1. **`DEC-003` (RESOLVED):** Klare Reihenfolge (`C`): erst Phasen 1–4 stabil fertigstellen, danach Musik/`Harmonora` (Phase 9) und Finanzen/`TradeOra` (`PAPER_ONLY`, Phase 11) andocken.
2. **`DEC-004` (RESOLVED):** `llama.cpp` / GGUF-Brücke einbinden (`inference/gguf/`), Qwen3.5-4B (~2,8 GB Q4_K_M) erst auf Abruf laden und UI im Einfach-Modus (mit Umschalter zu Pro IDE / Swarm / Studio / Research) starten.

## Nächste vorgemerkte Produktentscheidungen (ab Phase 13 / Live-Betrieb)

- **`DEC-005` (Release & Download-Freigabe):** Ob die lokalen Git-Commits nun zu GitHub gepusht und Qwen3.5-4B `2,8 GB` GGUF jetzt heruntergeladen werden sollen.
