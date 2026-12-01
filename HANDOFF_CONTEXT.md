# HANDOFF_CONTEXT.md — ExyNova (Universal Agent Harness & Compute SDK)

**Datum:** `2026-12-01T18:17+01:00`  
**Status:** `Phase 0 done · Phase 1–3 Kernbasis implementiert & verifiziert · Wave64 Tiled4 Kernel auf Galaxy A56 & exynova-kernels verifiziert · Bereit für Phase 4 (lokale Inferenz / Qwen3.5-4B / llama.cpp)`  
**Repos:**
- Hauptprojekt: `c:\Users\Win11 Pro\Projects\ExyNova` (`main`)
- Öffentliches Kernel-SDK: `C:\Users\Win11 Pro\Projects\exynova-kernels` (`main`)

---

## 1. Schnelle Weiterarbeit für Claude Code, Codex & Freebuff

Egal welcher Agent oder welches CLI übernimmt — starte immer mit diesen Fakten & Prüfbefehlen (PowerShell, **NIEMALS** MSVC und NDK parallel bauen!):

1. **Pflichtlektüre im Repo:** [`AGENTS.md`](AGENTS.md) -> [`PROJECT_STATE.md`](PROJECT_STATE.md) -> [`DECISIONS.md`](DECISIONS.md) -> [`.exynova/tasks.json`](.exynova/tasks.json).
2. **Schnell-Gesundheitscheck:**
   ```powershell
   python apps/cli/exynova_cli.py doctor
   python -m unittest discover -s tests -p "test_*.py" -v
   cargo test --manifest-path harness/rust/Cargo.toml
   ctest --test-dir build-host -C Release --output-on-failure
   ctest --test-dir "C:\Users\Win11 Pro\Projects\exynova-kernels\build-host" -C Release --output-on-failure
   ```
3. **Modell-Katalog & Provider sofort prüfen (alle 16 registriert):**
   ```powershell
   python apps/cli/exynova_cli.py providers list
   python apps/cli/exynova_cli.py providers fetch openrouter
   python apps/cli/exynova_cli.py providers set-key <provider_id>   # verschlüsselt via Windows DPAPI in .exynova/secrets.dpapi.json
   ```
4. **Sicherheits- & Lizenzregeln (strikt):**
   - Niemals Keys aus `~/.cc-providers`, `~/.bluesminds`, `~/.tradeora` oder `.env` lesen/loggen/committen.
   - Niemals Header/Client-IDs spoofen (AgentRouter `401` bleibt ehrlich `BLOCKED`).
   - Niemals ADB-Seriennummern, `.apk`, `.exyllm`, `.nnc`, `.secrets*` oder `harness/rust/target/` committen.
   - Strikte **No-GPL/AGPL**-Regel.

---

## 2. Was in dieser Session verifiziert wurde

- **Rust global:** `rustc 1.100.1`, `cargo 1.100.1`, `clippy`, `rustfmt` eingerichtet; `harness/rust/target/release/exynova-guard.exe` (`8/8 cargo test`, SHA-256 Parität).
- **Phase 1–3 Software-Stack (`17/17` Python Unit/E2E/Provider Tests PASS):**
  - `harness/`: 16-Schritte `ExyNovaAgent`, SQLite+FTS5, `PolicyEngine`, `ContextCompactor`, `symbol_lookup`, `AdaptiveRouter`.
  - `providers/`: 16 Provider, DPAPI `CredentialStore`, OpenRouter PKCE `S256`, Live-`/models`-Abruf getestet (`openrouter` 469, `kilo` 461, `orcarouter` 214, `bazaarlink` 139, `huggingface` 98, `llm7` 87, `bynara` 47, `nvidia-nim` 30, `antigravity-cli` 20, `exynova-native` 6).
  - `apps/node_bridge/exynova-mcp-server.mjs`: Node v24 MCP stdio Server (`0` npm deps).
  - `api/server.py` & `apps/cli/exynova_cli.py`: Gehärteter `127.0.0.1` Control-Server (`401`/`403`/`413`/CSP) + einheitliches CLI.
- **Galaxy A56 (`SM-A566B`) Vulkan Wave64 Kernel #13 (`matvec_q4_0_tiled4`):**
  - `test_vulkan_compute`: **`0 failure(s)`** (`4096×1536` FFN **`2.79×`** faster `306.64 µs` vs `856.91 µs`; `256×512` `1.35×`; Vocab `1552.19 µs`).
  - Auto-Dispatch sauber auf `M >= 1536` begrenzt; `Qwen2.5-0.5B Q4_0` GPU Hybrid `4.54 tok/s` (`2.142×` vs CPU `2.12 tok/s`, `TTFT 3930 ms vs 9560 ms`, `exact_match=true`).
  - Kernel + Chart-Fix (`tools/generate_benchmark_charts.py` ohne Fake-Fallbacks) sauber in `exynova-kernels` synchronisiert (`3/3 ctest PASS`).

---

## 3. Offener nächster Schritt (Phase 4 & 5)

- **Phase 4 (`TASK-004`):** `llama.cpp` / GGUF-Adapter in `inference/gguf/` anbinden, **Qwen3.5-4B** (Gated DeltaNet + Partial M-RoPE + Vision `mmproj`) testen und Vulkan Batched Prefill evaluieren (wartet ggf. auf `DEC-004` bezüglich GGUF-Downloadgröße / UI-Standardmodus).
- **Phase 5 (`TASK-005`):** Legacy-Desktop (`windows/exynova_desktop.py`) & Android-App (`MainActivity.java`) über gehärtete `api/server.py` / Unified Core verbinden und SHA-256-Download-Prüfung + `skills/builtin_skills.json`-Vereinheitlichung umsetzen.
