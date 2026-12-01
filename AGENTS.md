# ExyNova Agenten

## Rollen

| Agent | Verantwortung |
|-------|--------------|
| Hardware Reconnaissance | ADB, Geräteinventur, Kernel, Treiber |
| NPU Reverse Engineering | ENN, NNAPI, LiteCore,Kernel-Quellen |
| GPU & Vulkan Engineering | Xclipse 540, SPIR-V, Compute-Kernels |
| Compiler & Runtime | IR, Lowering, Partitionierung |
| Testing & Benchmarking | Tests, Reproduzierbarkeit, Releases |

## Koordination

Der Hauptagent fungiert als Principal Engineer und koordiniert die Rollen sequenziell oder parallel je nach Abhängigkeiten.

## Arbeitsprinzipien

- Evidence-driven Development
- Keine Fake-Ergebnisse (keine hartcodierten Fallback-Messwerte oder stillen CPU-Fallbacks)
- Keine GPL/AGPL-Abhängigkeiten; keine Umgehung von Authentifizierung, Bot-Checks oder Client-Identitäten
- Status: Geplant / In Entwicklung / Implementiert / Host-getestet / Kompiliert / Auf Gerät ausgeführt / Hardwareverifiziert / Blockiert
- Regelmäßige Git-Commits mit aussagekräftigen Messages
- Kontextsicherung bei ~10% Restkontingent

## SSOT-Dokumentationskarte (Phase 0+)

- Projektstand & Roadmap: [`PROJECT_STATE.md`](PROJECT_STATE.md), [`ROADMAP.md`](ROADMAP.md), [`.exynova/tasks.json`](.exynova/tasks.json)
- Architektur & Verträge: [`ARCHITECTURE.md`](ARCHITECTURE.md), [`contracts/v1/`](contracts/v1/)
- Hardware & Benchmarks: [`HARDWARE_CAPABILITIES.md`](HARDWARE_CAPABILITIES.md), [`BENCHMARKS.md`](BENCHMARKS.md)
- Provider, Kompatibilität & Sicherheit: [`PROVIDER_MATRIX.md`](PROVIDER_MATRIX.md), [`COMPATIBILITY_MATRIX.md`](COMPATIBILITY_MATRIX.md), [`SECURITY_MODEL.md`](SECURITY_MODEL.md)
- Entscheidungen & Handoff: [`USER_PREFERENCES.md`](USER_PREFERENCES.md), [`DECISIONS.md`](DECISIONS.md), [`OPEN_QUESTIONS.md`](OPEN_QUESTIONS.md), [`HANDOFF_CONTEXT.md`](HANDOFF_CONTEXT.md)
