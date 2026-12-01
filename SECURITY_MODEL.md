# ExyNova — Sicherheitsmodell & Audit-Befunde (SSOT)

Dieses Dokument definiert das verbindliche Berechtigungs-, Sandbox- und Sicherheitsmodell für ExyNova (Phase 0 Audit + Zielarchitektur). Verifiziert über [`contracts/v1/contract_validator.py`](contracts/v1/contract_validator.py) und [`tests/test_phase0_contracts.py`](tests/test_phase0_contracts.py).

## 1. Verbindliche Autonomie-Modi

Implementiert und getestet in `evaluate_permission(autonomy_mode, permission_tier, inside_authorized_sandbox, requires_confirmation_in_hybrid)`:

| Autonomie-Modus | `read_only` | `network_read` | `workspace_write` | `terminal_exec` / `network_mutating` / `device_ui` | `destructive` |
|---|---|---|---|---|---|
| **`manual`** | Erlaubt | Rückfrage (`require_approval`) | Rückfrage (`require_approval`) | Rückfrage (`require_approval`) | Rückfrage (`require_approval`) |
| **`hybrid`** (Standard) | Erlaubt | Erlaubt | Rückfrage (oder vorab genehmigt, wenn `requires_confirmation_in_hybrid=false`) | Rückfrage (`require_approval`) | Rückfrage (`require_approval`) |
| **`autonomous`** | Erlaubt | Erlaubt (im autorisierten Sandbox-Kontext; sonst Rückfrage) | Erlaubt (im autorisierten Sandbox-Kontext; sonst Rückfrage) | Erlaubt **nur** im autorisierten Sandbox-Kontext; außerhalb Rückfrage | **Immer** Rückfrage (`destructive_always_gated`) |

## 2. Hard Guards (Nicht abschaltbar)

1. **Workspace-Pfad-Containment (`check_workspace_path_safe`)**:
   - Blockiert leere Pfade, NUL-Bytes (`\x00`), UNC-/Device-Pfade (`\\...`, `//...`), Laufwerkswechsel, `..`-Traversals, Symlink-Ausbrüche (`os.path.realpath`) und Präfix-Kollisionen (z. B. `ExyNova_evil`).
2. **Secret-Schutz (`redact_secrets`)**:
   - API-Keys (`sk-...`, `sk-or-v1-...`, `sk-ant-...`, `nvapi-...`, `AIza...`, `hf_...`, `ghp_...`, `github_pat_...`), `Bearer`-Tokens und übergebene Geräteseriennummern werden vor Logs, Checkpoints und Trainings-Exporten automatisch maskiert.
   - Niemals automatisches Lesen fremder Key-Dateien (`~/.cc-providers`, `~/.bluesminds`, `~/.tradeora`, `.env`) ohne explizite Bereitstellung durch den Credential Store; keine Secrets im Klartext im Git.
3. **Compliance-, Lizenz- & Netzwerk-Grenzen**:
   - **Keine** Umgehung von Authentifizierung, Paywalls, Rate-Limits, CAPTCHAs/Bot-Checks, Client-Fingerprints (kein Header-Spoofing für AgentRouter `401`) oder OS-/SELinux-Schranken.
   - **TradeOra / SpreadWerk** ausschließlich im `PAPER_ONLY`-Modus ohne Order-Ausführungsbefugnis (`allow_costs=false`, `execution_authority="NONE"`).
   - Strenge **No-GPL/AGPL-Policy** für alle neuen Python-/C++/Kotlin-/TS-Abhängigkeiten.

## 3. Forensische Audit-Befunde am Bestandscode (Phase 0)

Diese realen Schwachstellen wurden im Phase-0-Audit gefunden und werden vor Produktivschaltung in Phase 1–5 systematisch geschlossen:

| Komponente | Befund (verifiziert im Code) | Risiko | Behebungsphase |
|---|---|---|---|
| `windows/exynova_desktop.py` | Unauthentifizierter HTTP-Server (`_read_json_body` ohne Größenlimit, `--host` konfigurierbar ohne Token/Origin-Check; CSRF via fehlendem JSON-Content-Type-Zwang) | Mittel–Hoch (lokal) | Phase 1 / Phase 3 |
| `windows/exynova_desktop.py` | `_resolve_repo_path` (`L341-345`) prüft kein Containment in `ROOT_DIR`; Gateway-URL ohne Host-Allowlist (SSRF-Risiko); `innerHTML`-Interpolation in `renderSkills`/`renderTelemetry`; API-Key in `localStorage`; gemeinsames `_desktop_prompt_tmp.txt` Race | Hoch (lokal/XSS) | Phase 3 / Phase 5 |
| `sdk/src/exynova_jni.cpp` | JNI-Pfade ohne Pfad-Containment; direkte `<|im_start|>`-Interpolation (ChatML-Tag-Injection); `NewStringUTF` auf rohe Modellbytes (`llm_engine.cpp#L1435`); fehlende Header-Größenlimits in `load_exyllm_file` | Mittel | Phase 4 / Phase 5 |
| `android/.../MainActivity.java` & `AndroidManifest.xml` | `MainActivity` `android:exported="true"` akzeptiert unsanierte `auto_model`/`auto_nnc`-Intent-Pfade; Modell-Downloads ohne SHA-256-Prüfung/Byte-Limit; `usesCleartextTraffic="false"` nicht explizit; `ChatSessionStore` ohne ChatML-Sanitizing | Mittel | Phase 5 |
