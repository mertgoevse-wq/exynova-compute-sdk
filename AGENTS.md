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
- Keine Fake-Ergebnisse
- Status: Geplant / In Entwicklung / Implementiert / Host-getestet / Kompiliert / Auf Gerät ausgeführt / Hardwareverifiziert / Blockiert
- Regelmäßige Git-Commits mit aussagekräftigen Messages
- Kontextsicherung bei ~10% Restkontingent
