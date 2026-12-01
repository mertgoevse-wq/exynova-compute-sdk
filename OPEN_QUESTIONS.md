# ExyNova — Offene Produktentscheidungen (OPEN_QUESTIONS.md)

## Aktive Interviewrunde 1 (Wartet auf Nutzerantwort)

Details und JSON-Tracking unter [`.exynova/decisions/`](.exynova/decisions/).

1. **`DEC-001`** — Projektstruktur & Kernsprache für den neuen ExyNova-Agentenkern (Empfehlung: **A** — Python 3.14 Core im `ExyNova`-Monorepo + bestehendes C++ Compute, `exynova-kernels` separat öffentlich).
2. **`DEC-002`** — Erster echter Arbeitsablauf & Start-Anbieter für Phase 1 (Empfehlung: **C** — Kombi-Start für OpenAI-kompatible Cloud-Routen + lokales `exynova_cli`/GGUF-Backend).
3. **`DEC-003`** — Zusammenspiel mit deinen lokalen Projekten `Harmonora` und `TradeOra` (Empfehlung: **A+C** — Saubere MIDI/24-Bit-WAV- & `PAPER_ONLY`-Brücken, Schwerpunkt Phase 1–4 zuerst auf Core, Coding, Provider & lokales Qwen).

## Vorgemerkte spätere Entscheidungen (noch nicht gefragt, um Runden kompakt zu halten)

- **Phase 5 (`UX`):** Bevorzugter Standard-Einstiegsmodus beim Öffnen der App (`Einfach` wie ChatGPT vs `Pro IDE` direkt mit Projektbaum & Terminal).
- **Phase 8 (`Gerätebedienung`):** Ob autorisierte UI-Bedienung zuerst auf Windows Desktop (`UIA` + Maus/Tastatur in Sandbox) oder Android (`ADB`/Accessibility-Service auf Galaxy A56) starten soll.
- **Phase 9 (`ExyNova Studio`):** Priorität innerhalb von FL Studio Exporten (zuerst mehrspurige MIDI-Arrangements + eigene Synth-Renderings oder direkt Audio-Analyse/Chord-Erkennung).
- **Phase 13 (`Hosting / Open-Source`):** Umfang der öffentlichen Veröffentlichung von ExyNova Harness vs `exynova-kernels`.
