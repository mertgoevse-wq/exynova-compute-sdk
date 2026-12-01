# ExyNova — Feature Matrix (SSOT)

Statuswerte: `VERIFIED` / `PARTIALLY VERIFIED` / `EXPERIMENTAL` / `UNSUPPORTED` / `BLOCKED` / `NOT TESTED` (bzw. `PLANNED`).

| Produktbereich / Feature | Aktueller Status | Belegte Evidenz / Lücken | Nächste Phase |
|---|---|---|---|
| **C++17 Compute SDK & Vulkan Backend** | `VERIFIED` (Host & Device Test-Suite) | `ctest` `6/6 PASS`, `exynova-kernels` `3/3 PASS`, 12 SPIR-V-Kernels | Phase 4 (Batched Prefill) |
| **`LlmEngine v3` (`.exyllm` Q4_0/Q8_0/FP16/F32)** | `PARTIALLY VERIFIED` (Hybrid) | Funktioniert stabil für Llama/Qwen2.5/SmolLM2; **aber** nur `MatVec` auf GPU (`1D-Ops` & `Attention` auf CPU); **kein** Qwen3.5 Gated DeltaNet / M-RoPE / Vision | Phase 4 |
| **Samsung ENN `2.3.30` NPU Runtime** | `PARTIALLY VERIFIED` | 5/5 Samsung `NCP v26` Bildmodelle auf physischer NPU (`/dev/vertex10`); eigene `valid_add_cpu_hw1.nnc` nur auf **ENN CPU (`TargetHw=1`)**; eigene LLMs auf NPU **BLOCKED (`BLK-05`)** | Phase 4 / Forschung |
| **Compiler IR (`compiler/`)** | `PARTIALLY VERIFIED` | 11 Basis-Ops; `VulkanSdkExecutor` deckt `RMSNorm`/`Conv2D` im IR noch nicht ab (CPU-Fallback) | Phase 4 |
| **`contracts/v1/` (Schemas & Security Guards)** | `VERIFIED` (Unit Tests) | 7 Schemas + Pfad-Containment + Secret-Redacting + Tool-Fingerprint + `manual/hybrid/autonomous` | Phase 1 (Integration) |
| **ExyNova Core Agent Loop & Checkpoints** | `NOT TESTED` (`PLANNED`) | noch nicht implementiert | Phase 1 |
| **Provider Engine (OpenRouter, NIM, Gemini, HF, BluesMinds)** | `NOT TESTED` (`legacy gateway` vorhanden) | Spezifikationen verifiziert; echte Adapter + OS Credential Store fehlen; **AgentRouter `401` (`BLOCKED` für direkte Clients)** | Phase 2 |
| **Windows Desktop (`windows/exynova_desktop.py`)** | `EXPERIMENTAL` | `--self-test` & HTTP UI laufen lokal, **aber** Phase-0-Security-Befunde (XSS, fehlendes Pfad-Containment, unauthentifiziert, `pull_report` Lücke) | Phase 3 / 5 |
| **Android Lab App v6 (`MainActivity.java`)** | `VERIFIED` (UI/NPU-Studio/Chat/Spiele) | APK läuft auf A56; **aber** eigene Hardcoded-Skills driften von `skills/builtin_skills.json`; Download ohne SHA-256; kein Agent-Core | Phase 5 |
| **Benchmark Chart Generator (`tools/generate_benchmark_charts.py`)** | `PARTIALLY VERIFIED` (Bug gefunden) | `build_llm_chart` enthält **hardcoded Fallback-Werte**, wenn JSON-Keys fehlen (`BLK-CHART-FALLBACK`) | Phase 5 (Sofort-Fix) |
| **GGUF / `llama.cpp` Adapter (inkl. Qwen3.5-4B)** | `NOT TESTED` (`PLANNED`) | Noch nicht eingebunden | Phase 4 |
| **SQLite + FTS5 Gedächtnis, MCP, `SKILL.md` Importer** | `EXPERIMENTAL` (`builtin_skills.json`) | Nur statische Skill-Prompts; kein SQLite-Speicher, kein MCP, kein `SKILL.md`-Loader | Phase 6 |
| **Multi-Agent Swarm & Git Worktrees** | `NOT TESTED` (`PLANNED`) | Nur Antigravity-Entwicklungs-Subagenten genutzt; kein Produkt-Swarm in ExyNova | Phase 7 |
| **Vision Bridge, Video (FFmpeg) & UI-Steuerung** | `PARTIALLY VERIFIED` | NPU Vision Chat (Bildklassifikation -> Textkontext) vorhanden; FFmpeg auf Host; kein Observe–Act–Verify UI-Agent | Phase 8 |
| **ExyNova Studio (MIDI, 24-Bit WAV Stems, Harmonora)** | `NOT TESTED` (`PLANNED`) | Noch nicht implementiert; No-GPL-Library-Matrix & FL-Studio-Specs erstellt | Phase 9 |
| **Cross-Device Pairing & SpreadWerk/TradeOra** | `NOT TESTED` (`PLANNED`) | TradeOra Control API (`127.0.0.1:8765`) & MCP verifiziert (`PAPER_ONLY`) | Phase 10 / 11 |
| **ExyNova Bench, Arena & Trajectory Training** | `PARTIALLY VERIFIED` | CLI Hardware-Truth-Ablation aktiv; Arena/SFT/DPO Export noch nicht gebaut | Phase 12 |
