# HANDOFF_CONTEXT.md — ExyNova (Universal Agent Harness & Compute SDK)

**Datum:** `2026-12-01T17:54+01:00`  
**Phase:** `Phase 0 abgeschlossen / wartet auf Interviewrunde 1 (DEC-001..003)`  
**Repos:**
- Haupt-SDK & Harness: `c:\Users\Win11 Pro\Projects\ExyNova` (`main`, Basis `5a48836`)
- Öffentliches Kernel-SDK: `C:\Users\Win11 Pro\Projects\exynova-kernels` (`main`, `ba8956d`)
- Lokale Companion-Projekte (gelesen, unverändert): `Harmonora` (`HarmonoraAI`), `TradeOra` (`127.0.0.1:8765`, `PAPER_ONLY` + MCP), `cc-commands`

## Phase-0-Ergebnis & Verifikation

1. **Host & Kernel Tests:**
   - `ctest --test-dir build-host -C Release --output-on-failure`: **`6/6 PASS`** (`0.15 s`)
   - `exynova-kernels` `ctest --test-dir build-host -C Release`: **`3/3 PASS`** (`0.25 s`)
   - `python -m unittest discover -s tests -p "test_*.py" -v`: **`7/7 PASS`** (`contracts/v1/` Schemas, `tasks.json`, Path-Traversal, Secret-Redaction, Duplicate-Fingerprint, `manual`/`hybrid`/`autonomous` Permissions)
2. **CLI Ablation Upgrade & Live Hardware-Audit (`SM-A566B`, `Android 17`, `SDK 37`):**
   - `tools/exynova_cli.cpp` unterstützt `--backend auto|cpu|gpu`, `--warmup`, `load_ms`, `ttft_ms`, `prefill_tok_s`, `decode_tok_s`, `peak_rss_mb` und `operator_placement`.
   - `test_vulkan_compute` auf `SM-A566B`: **`Summary: 0 failure(s)`** (`Q4_0 MatVec 256x512 = 26.68 µs`, `Batch 3x = 69.41 µs`).
   - Identische CPU-vs-GPU-Ablation (`.exynova/benchmarks/phase0_hardware_audit.json`, ΔTemp `0.0 °C`):
     - `SmolLM2-135M Q4_0`: CPU Warm `7.56 tok/s` vs GPU Hybrid Warm `7.21 tok/s` (`0.954×` — Sync-Submit-Overhead überwiegt bei kleinen Matrizen).
     - `Qwen2.5-0.5B Q4_0`: CPU Warm `2.19 tok/s` (`TTFT 9159.6 ms`) vs GPU Hybrid Warm **`5.18 tok/s` (`TTFT 3706.0 ms`)** -> **`2.365×` Decode-Speedup**, bit-identische Greedy-Ausgabe.
3. **SSOT-Dokumente & Architektur-Verträge (`contracts/v1/`):**
   - 7 Draft-2020-12 JSON-Schemas + `contract_validator.py` erstellt.
   - SSOT-Matrix vollständig erstellt: `PROJECT_STATE.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `FEATURE_MATRIX.md`, `HARDWARE_CAPABILITIES.md`, `BENCHMARKS.md`, `PROVIDER_MATRIX.md`, `COMPATIBILITY_MATRIX.md`, `SECURITY_MODEL.md`, `USER_PREFERENCES.md`, `DECISIONS.md`, `OPEN_QUESTIONS.md`, `CHANGELOG.md`.

## Nächster Schritt (Phase 1 Start)

Sobald `DEC-001`, `DEC-002` und `DEC-003` bestätigt sind, startet **`TASK-001` (Phase 1 — Funktionierender Minimal-Harness `ExyNova Core`)**: 16-Schritte-Agent-Loop, Streaming, kontrollierte Coding-Tools (`read_file`, `list_files`, `search`, `patch_file`, `run_tests`), Checkpoints und End-to-End-Verifikation anhand einer echten Coding-Aufgabe.
Details zu offenen Entscheidungen: [`.exynova/decisions/`](.exynova/decisions/) und [`OPEN_QUESTIONS.md`](OPEN_QUESTIONS.md).
