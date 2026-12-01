# ExyNova — Ökosystem- & Companion-Kompatibilitätsmatrix (SSOT)

Verifiziert in Phase 0 anhand offizieller Spezifikationen, Open-Source-Repositories (ohne GPL/AGPL-Übernahme) sowie lokaler Companion-Projekte.

## 1. Agenten- & Protokollstandards

| Standard / Spezifikation | Lizenz / Offenheit | Kernkonzept | Geplante ExyNova-Integration | Status |
|---|---|---|---|---|
| **MCP** (`modelcontextprotocol.io`) | Offener Standard (MIT SDKs) | JSON-RPC 2.0 (`stdio` & `Streamable HTTP`): `tools/*`, `resources/*`, `prompts/*`, `elicitation/*` | **Implementiert (`apps/node_bridge/exynova-mcp-server.mjs`, Phase 2–6):** Pure Node v24 ESM stdio MCP-Server (`exynova_list_providers`, `exynova_validate_path`, `exynova_hardware_summary`) verifiziert; externer MCP-Client folgt in Phase 6 | `PARTIALLY_VERIFIED` (ExyNova MCP-Server getestet) |
| **`SKILL.md`** (`agentskills.io`) | Offener Standard | Verzeichnis je Skill mit YAML-Frontmatter (`name`, `description`, `allowed-tools`) + Progressive Disclosure | **Phase 6:** Importer/Exporter für externe `SKILL.md`-Pakete; Vereinheitlichung von `skills/builtin_skills.json` und Android `BUILTIN_SKILLS` | `PARTIALLY_VERIFIED` (`builtin_skills.json` aktiv, Drift zu Android) |
| **`AGENTS.md` / `CLAUDE.md`** | Offene Repo-Konventionen | Verbindliche Build-, Test- und Verhaltensregeln im Repo-Root | **Aktiv (`Phase 0`):** Zentrales SSOT-Regelwerk im Root (`AGENTS.md`, `CLAUDE.md` Thin-Referenz) | `VERIFIED` |
| **Cursor Rules (`.cursor/rules/*.mdc`)** | IDE-Konvention | YAML-Frontmatter (`description`, `globs`, `alwaysApply`) | **Phase 6:** Optionaler Regel-Importer für pfadbezogene Shader-/C++/Android-Regeln | `planned` |
| **ACP** (`agentclientprotocol.com`) | Offener Standard | „LSP für Coding-Agenten“ (line-delimited JSON-RPC über `stdio`, Logs auf `stderr`) | **Phase 6:** `exynova --acp` zur Einbindung in Zed, JetBrains, Neovim | `planned` |
| **A2A** (`a2a-protocol.org`) | Offener Standard (Linux Foundation / Google) | Asynchrone Cross-Agent-Delegation (`/.well-known/agent-card.json`, HTTP + JSON-RPC + SSE) | **Phase 10+:** Geräteübergreifende Worker-Cards (PC ↔ Smartphone ↔ Pi) | `planned` |

## 2. Ausgewählte Open-Source-Referenzarchitekturen (Lizenzgeprüft)

Alle untersuchten Repositories stehen unter **MIT** oder **Apache-2.0** (0 GPL/AGPL-Blocker):

| Projekt | Lizenz | Wichtigste übernehmbare Idee für ExyNova (Eigenentwicklung) |
|---|---|---|
| **`badlogic/pi-mono`** | MIT | Stark typisierte `AppMessage`-Verträge zwischen Core, Providern & UI (verhindert verlustbehaftete Übersetzungen) + `.jsonl` Session-Trees |
| **`anomalyco/opencode`** | MIT *(Cloud-Add-on separate ToS)* | 3-stufiges Regelwerk (`allow` / `ask` / `deny`), `Plan` vs `Build` Modi, Token-Reserve-Compaction (`keep.tokens` + Overflow-Recovery) |
| **`block/goose`** | Apache-2.0 | Klarer MCP-nativer Core mit *Always Allow / Ask Before / Never Allow*-Tool-Tiers und ACP-Unterstützung |
| **`anthropics/claude-agent-sdk-python`** | MIT *(Wrapper; CLI-Binary proprietäre ToS)* | 6-stufige Permission-Pipeline + Lifecycle-Hooks (`PreToolUse`, `PostToolUse`) – ExyNova implementiert das Muster **ohne** proprietäres CLI-Bundling |
| **`QwenLM/qwen-code` & `Qwen-Agent`** | Apache-2.0 | Hierarchische Compaction unter Erhalt wörtlicher Nutzervorgaben/Anhänge + ReAct-Loop |
| **Anthropic *Effective Harnesses*** & **`walkinglabs/learn-harness-engineering`** | Fachartikel / MIT | Strukturiertes JSON (`tasks.json` / `state.json`) + deterministische Verification-Gates vor Commits lösen „Shift-Change-Amnesie“ |

## 3. Lokale Companion-Projekte (`C:\Users\Win11 Pro\Projects\`)

| Projekt | Pfad & Technik | Verifizierter IST-Stand | Sichere ExyNova-Integrationsstrategie |
|---|---|---|---|
| **Harmonora (`HarmonoraAI`)** | `...\Harmonora\HarmonoraAI`<br>Kotlin/Compose + C++ NDK/Oboe + LiteRT + Python (`uv`); **No-GPL** | Sprint 0 (Foundation) abgeschlossen; Sprint 1 (Oboe Audio-Engine + Canvas Waveform) als Nächstes | **Keine Doppelentwicklung:** ExyNova liefert KI-Komposition (`mido`/`pretty_midi`), lizenzfreie SoundFont-WAVs (`TinySoundFont`/`symusic`), 24-Bit WAV Stems für **FL Studio** und Exynos-Benchmarks; Austausch über Standard-SMF-Type-1 `.mid` + 24-Bit PCM `.wav` + JSON-Manifeste |
| **TradeOra (`SpreadWerk`-Domäne)** | `...\TradeOra`<br>Python (`uv`) Desktop-App, SQLite, **Strikt `PAPER_ONLY`** | Loopback Control API (`127.0.0.1:8765–8775`, Bearer-Token `~/.tradeora/control_token`) + MCP-Server (`app.mcp.server`) implementiert; `LIVE` über `POST /v1/execution` per `403` gesperrt | **Phase 11 `ExyNova Finance`:** Anbindung über den bestehenden `TradeOra` MCP-Server / Loopback-API **ausschließlich** für Read/Paper-Endpoints (`allow_costs=false`, `execution_authority="NONE"`, harte Blockade aller `/v1/broker/*`-Schreibaufrufe) |
| **`cc-commands`** | `...\cc-commands`<br>Persönliche CLI-Wrapper (`cc-nim`, `cc-blues`, `cc-kilo`, `codex-omni`, `cc-agent`) | Dokumentiert lokales `ccr`-Bridging (`127.0.0.1:3456`), `omniroute` (`20128`) und AgentRouter `401` | Rein als Verhaltensreferenz für `max_tokens=1` Live-Probes (`✓/!/✗/?`) und NIM 40-RPM-Pacing genutzt; Schlüsseldateien bleiben streng außerhalb von ExyNova |

## 4. Modell- & Format-Kompatibilität (`exynova-compile`, Phase 3.5)

| Quelle / Format | Unterstützte Varianten | Status | Einschränkung |
|---|---|---|---|
| **HuggingFace `safetensors`** | `llama`, `qwen2`, `mistral`, `smollm2`; BF16/F16/F32; sharded index; tied embeddings; Qwen2-QKV-Bias | `VERIFIED` (SmolLM2-135M real; synthetische Fixtures) | nur Decoder-only + RMSNorm + RoPE + GQA + SwiGLU; `tokenizer.json` muss byte-level BPE sein (Unigram/WordPiece werden klar abgelehnt) |
| **GGUF v2/v3** | F32/F16/BF16/Q8_0/Q4_0/Q5_0/Q4_K/Q6_K; gesplittete `-0000N-of-0000M`-Familien | `VERIFIED` (reale Qwen 0.5B/1.5B/3B/7B) | Q2_K/Q3_K/Q5_K/Q8_K werden **explizit abgelehnt**; kein Qwen3-QK-Norm/MoE |
| **`.exyllm v3`** | bestehende Native-Modelle | `VERIFIED` (`repack`, byte-identischer CORE) | Tokenizer muss als `.tok` mitgegeben werden, falls nicht eingebettet |
| **`.exyllm v4`** | CORE + TOK + PLAN + `NPU0..9` + Manifest | `VERIFIED` (Host + SM-A566B Vulkan) | NPU-Payloads nur paketiert; Ausführung blockiert (BLK-05) |
| **Samsung ENN `.nnc` (ENNC/TFL3)** | vorcompilierte Segmente | `IMPLEMENTED` (Magic-Check + Paketierung) | kein Transformer-Codegen ohne NCP-v26-Vendor-Compiler |
