# ExyNova — Offene Produktentscheidungen (OPEN_QUESTIONS.md)

## Abgeschlossene Interviewrunde 1 (`2026-12-01`)

1. **`DEC-001` (RESOLVED):** Hybrid-Architektur direkt im `ExyNova`-Monorepo: **Python 3.14 Core** + **Rust (`exynova-guard`)** + **Node v24 (`apps/node_bridge` MCP)** + **C++17 / Vulkan / ENN Compute**; `exynova-kernels` bleibt separat öffentlich und übernimmt verifizierte optimierte Kernels.
2. **`DEC-002` (RESOLVED):** Kombi-Start Cloud + Lokal mit Live-`/models`-Abruf für **16 Provider** (`omniroute`, `antigravity-cli`, `openrouter`, `kilo`, `groq`, `nvidia-nim`, `orcarouter`, `bazaarlink`, `llm7`, `bynara`, `bluesminds`, `agentrouter` über Key ohne Header-Spoofing, `gemini-api`, `huggingface`, `custom-http`, `exynova-native`).
3. **`DEC-003` (RESOLVED):** Klare Reihenfolge (`C`): erst Phasen 1–4 stabil fertigstellen, danach Musik/`Harmonora` (Phase 9) und Finanzen/`TradeOra` (`PAPER_ONLY`, Phase 11) andocken.

## Nächste vorgemerkte Produktentscheidungen (für Phase 4 / 5)

- **`DEC-004` (Qwen3.5-4B GGUF Download & Standard-Startmodus):** Welches Quantisierungsziel (~2,7–3,2 GB GGUF) für den ersten Offline-Qwen3.5-4B-Vergleich heruntergeladen werden darf und welcher Standard-Modus (`Einfach` vs `Pro IDE`) beim App-Start vorausgewählt wird.
- **`DEC-005` (Phase 8 Gerätebedienung):** Ob die autorisierte UI-Bedienung (`Observe–Act–Verify`) zuerst auf Windows Desktop oder Android Galaxy A56 (`SM-A566B`) aufgebaut wird.
- **`DEC-006` (Phase 9 ExyNova Studio):** Priorität innerhalb von FL Studio Exporten (mehrspurige MIDI-Arrangements + SoundFont-WAV vs Audio-Analyse).
