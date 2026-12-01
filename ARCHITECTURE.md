# ExyNova — Modulare Plattform-Architektur (SSOT)

Dieses Dokument beschreibt den Phase-0-Architekturvorschlag für die Weiterentwicklung von **ExyNova** vom reinen Compute-SDK zu einer modellunabhängigen, multimodalen KI-Agentenplattform unter vollständiger Erhaltung des bestehenden funktionierenden Codes.

## 1. Leitprinzipien

1. **Ein gemeinsamer Kern, dünne Adapter:** Keine UI (weder Android noch Windows Desktop noch CLI) darf eigene Agentenlogik, Compaction oder Tool-Schleifen neu erfinden.
2. **Strikte Vertragstrennung (`contracts/v1/`):** Alle Bereiche kommunizieren über versionierte JSON-Verträge (`message`, `tool_spec`, `agent_event`, `checkpoint`, `provider_profile`, `hardware_telemetry`, `task_item`).
3. **Compute-SDK bleibt unabhängig:** Das bestehende C++17 Compute-SDK (`runtime/`, `backends/`, `compiler/`, `sdk/`) und das öffentliche [`exynova-kernels`](../exynova-kernels) bleiben ohne Bruch weiterentwickelbar.
4. **Cloud- und Remote-Modelle sind unabhängig von lokalem GPU/NPU-Status** sofort nutzbar.
5. **Keine GPL/AGPL-Abhängigkeiten** in Kern, Studio oder CLI.

## 2. Die 11 modularen Produktbereiche auf einem Kern

| Bereich | Aufgabe | Wiederverwendete Bestandsbasis | Zielmodul (Vorschlag, nicht-destruktiv) |
|---|---|---|---|
| **ExyNova Core** | 16-Schritte-Agent-Loop, Streaming, Cancellation, Pause/Resume, Budgets, Loop-Detection, Checkpoints, Event Bus | `contracts/v1/`, `.exynova/` | `harness/core/`, `harness/agent_loop/`, `harness/router/`, `harness/context/` |
| **ExyNova Compute** | C++17 Kernels (`LlmEngine v3`, Vulkan 12 SPIR-V, ENN `2.3.30`, IR/Partitioner), JNI & CLI | `runtime/`, `backends/`, `compiler/`, `sdk/`, `exynova-kernels` | Bestehende Verzeichnisse erhalten + über `inference/native/` angebunden |
| **ExyNova Chat** | Persönlicher Offline/Cloud-Assistent, Sessions, Dateianhänge, Sprach-/Bild-Eingabe | `android/.../ChatSessionStore.java`, `windows/exynova_desktop.py` | UI-Adapter über Core-API |
| **ExyNova Code** | Kontrolliertes Lesen/Suchen/Patchen, Git, Sandboxed Terminal, Test-Runner, Diff/Approval | `tests/`, `tools/` | `tools/coding/`, `tools/filesystem/`, `tools/terminal/` |
| **ExyNova Studio** | NPU-Bild-Studio (`SRIB`/`Midas`), Audioanalyse, Agentic MIDI + lizenzfreie 24-Bit WAV Stems für **FL Studio** / **Harmonora**, FFmpeg Video-Frames | `android/.../MainActivity.java` Bild-Studio, FFmpeg 9.0.2 | `tools/music/`, `tools/vision/`, `integrations/harmonora/` |
| **ExyNova Swarm** | Orchestrator, spezialisierte Subagenten, Task Board, Verifier, Git-Worktree-Isolation | `contracts/v1/task_item` | `harness/swarm/`, `harness/orchestrator/` |
| **ExyNova Research** | Wissenschaftliche Recherche (arXiv, PubMed, Crossref, OpenAlex) mit strikter Quellenverifikation | — | `tools/research/` |
| **ExyNova Models** | Lokale `llama.cpp`/GGUF + `.exyllm`-Verwaltung, Hardwareprofile (`speed`/`quality`/`battery`/`balanced`), Trajectory/SFT/DPO Export | `tools/download_hf_llm.py`, `HuggingFaceCatalog.java` | `inference/gguf/`, `inference/native/`, `training/` |
| **ExyNova Connect** | Adapter für OpenAI/Responses, Anthropic, Gemini, OpenRouter (+ PKCE), NIM, HF, Custom HTTP, MCP, `SKILL.md` | `skills/builtin_skills.json`, `PROVIDER_MATRIX.md` | `providers/adapters/`, `extensions/mcp/`, `extensions/skills/` |
| **ExyNova Bench** | Reproduzierbare Host & On-Device CPU/GPU/NPU Ablations, Model Arena, Agenten-Evaluation | `tests/`, `tools/phase0_hardware_audit.py`, `tools/generate_benchmark_charts.py` | `benchmarks/`, `harness/evaluator/` |
| **ExyNova Finance** | Sichere `PAPER_ONLY`-Brücke zur lokalen `TradeOra` API (`127.0.0.1:8765`) / MCP | `C:\Users\Win11 Pro\Projects\TradeOra` | `integrations/spreadwerk/` |

## 3. Technologiebewertung (Ist-Stand Host & Android)

| Sprache / Runtime | Verfügbarkeit auf Host | Eignung im ExyNova-Stack |
|---|---|---|
| **C++17 + Vulkan + JNI + Android NDK 27** | Bereit (`MSVC 2022` + `NDK 27.2`) | Bleibt unverändert für Compute-Kernels, `LlmEngine`, Oboe-nahe Android-Hotpaths & `exynova_cli` |
| **Python 3.14.7 + SQLite 3.50.6 + FFmpeg 9.0.2** | Sofort bereit | **Empfohlen für ExyNova Core (Phase 1–4)**: schnelle Iterationen, natives Provider-Streaming, `SQLite+FTS5`, CLI, lokaler HTTP/SSE-Server, Audio/MIDI (`mido`, `symusic`), Video (`ffmpeg`), Training (`QLoRA`/`TRL`). Geringster RAM-/SSD-Bedarf (aktuell 51 GB frei auf `C:`). |
| **Node.js v24.22.1 / TypeScript** | Bereit | Stark für spätere MCP/ACP/WebUI-Werkzeuge oder optionale TS-SDK-Bindung (`contracts/v1/` bleibt sprachneutral) |
| **Rust (`cargo` / `rustc`)** | `rustup` vorhanden, **aber keine Toolchain installiert** | Technisch hervorragend für einen späteren schlanken Daemon (`goose`-Vorbild), würde aber jetzt Toolchain-Download (mehrere GB bei nur 51 GB freier SSD) und längere Phase-1-Latenz erzwingen. Später durch `contracts/v1/` problemlos nachrüstbar. |
| **Kotlin / Java (Android) & WebView2/HTML5 (Desktop)** | Android SDK/NDK bereit | Dünne UI-Shells über lokalem Core-Protokoll (`127.0.0.1` mit Token + Origin-Prüfung), kein Electron-Bloat. |

## 4. Kern-Lebenszyklus (`ExyNova Core` 16-Schritte Agent Loop)

```text
[1 Aufgabe] ─▶ [2 Ziel & Berechtigung (manual/hybrid/autonomous)] ─▶ [3 Kontext & Gedächtnis]
     │
     ▼
[4 Komplexität] ─▶ [5 Adaptive Routing & Modellscore] ─▶ [6 Gefilterte Tools + Budget]
     │
     ▼
[7 Modellaufruf (Streaming + SSE/Native)] ──(Tool Call?)──▶ [9 Schema-Validierung + Pfad/Policy/Budget-Gate]
     │                                                             │
     │ (Antwort)                                                   ▼
     ▼                                                      [11 Tool-Ausführung (Cache/Dedupe)] ─▶ [12 Ergebnis] ─▶ [13 Rückgabe ans Modell]
[14 Checkpoint & Audit-Log (.exynova/)] ─▶ [15 Verifikation (Tests/Contract)] ─▶ [16 Abschluss / Weiter / Eskalation]
```
