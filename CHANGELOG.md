# ExyNova — Changelog

## Unreleased / Phase 0 (`2026-12-01`)

### Added
- **Versionierte Plattformverträge (`contracts/v1/`):** 7 Draft-2020-12 JSON-Schemas (`message`, `tool_spec`, `agent_event`, `checkpoint`, `provider_profile`, `hardware_telemetry`, `task_item`) sowie `contract_validator.py` (Pfad-Traversal-/Symlink-Prüfung, Secret-Redacting, Tool-Call-Fingerprinting, `manual`/`hybrid`/`autonomous` Permission-Gates).
- **Phase-0 Contract & Security Testsuite (`tests/test_phase0_contracts.py`):** 7 Unit-Tests (7/7 PASS).
- **Hardware-Wahrheits-Audit (`tools/phase0_hardware_audit.py`):** Automatische Host + `SM-A566B` CPU-vs-GPU Cold/Warm-Ablation mit Seriennummer-Maskierung (`.exynova/benchmarks/phase0_hardware_audit.json`).
- **SSOT-Projektdokumentation:** `PROJECT_STATE.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `FEATURE_MATRIX.md`, `HARDWARE_CAPABILITIES.md`, `BENCHMARKS.md`, `PROVIDER_MATRIX.md`, `COMPATIBILITY_MATRIX.md`, `SECURITY_MODEL.md`, `USER_PREFERENCES.md`, `DECISIONS.md`, `OPEN_QUESTIONS.md` sowie `.exynova/tasks.json`, `.exynova/decisions/DEC-001..003.json`, `.exynova/handoff/phase0_handoff.json`.

### Changed
- **`tools/exynova_cli.cpp`:** Rückwärtskompatible `--backend auto|cpu|gpu` und `--warmup` Flags sowie Messfelder (`operator_placement`, `load_ms`, `ttft_ms`, `prefill_tok_s`, `decode_tok_s`, `peak_rss_mb`) ohne Änderung der `LlmEngine`-ABI ergänzt.
- **`AGENTS.md`, `CLAUDE.md`, `HANDOFF_CONTEXT.md`, `.gitignore`:** SSOT-Verweise und Laufzeit-Ausschlüsse (`.exynova/sessions/`, `.exynova/checkpoints/`, `.exynova/events.jsonl`) aktualisiert.
