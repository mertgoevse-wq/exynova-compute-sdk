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

## 3. Forensische Audit-Befunde am Bestandscode & Schließungsstatus

Diese Befunde wurden im Phase-0-Audit entdeckt. Der neue Core (`api/`, `harness/`, `providers/`) setzt die Korrekturen bereits um; Legacy-UIs werden in Phase 5 umgestellt:

| Komponente | Befund (verifiziert im Code) | Risiko | Status / Phase |
|---|---|---|---|
| `api/server.py` (Neu Phase 3) | Abgesicherte Alternative: strikt `127.0.0.1`, zufälliger Bearer-Token (`401`), CSRF-`Origin`-Block (`403`), `2 MiB` Limit (`413`), CSP-Sandboxed Artifact Viewer | Niedrig (gehärtet) | **`VERIFIED` (`Phase 3`, getestet in `test_phase1_e2e_harness.py`)** |
| `providers/auth/credential_store.py` & `harness/rust` (Neu Phase 1–2) | Windows DPAPI (`CryptProtectData`), env-Overrides, `exynova-guard.exe` Pfad-/NTFS-Junction-Schutz & Secret-Redacting | Niedrig (gehärtet) | **`VERIFIED` (`8/8 cargo test`, `7/7 test_phase2_providers.py`)** |
| `windows/exynova_desktop.py` (Legacy UI) | Unauthentifizierter HTTP-Server, fehlendes Pfad-Containment in `_resolve_repo_path`, SSRF-Risiko im Legacy-Gateway, `innerHTML` XSS in Skills/Telemetry, Key in `localStorage` | Mittel–Hoch (lokal) | Migration auf `api/server.py` in Phase 5 |
| `sdk/src/exynova_jni.cpp` & `android/.../MainActivity.java` | JNI-/Intent-Pfade ohne Pfad-Containment, ChatML-Tag-Injection, Modell-Downloads ohne SHA-256/Byte-Limit, `usesCleartextTraffic="false"` explizit setzen | Mittel | Phase 4 / Phase 5 |
