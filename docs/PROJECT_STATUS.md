# Projektstatus – ExyNova Compute SDK

**Stand:** 2026-11-25  
**Phase:** 0 — Bootstrap & Bestandsaufnahme  
**Branch:** feat/exynova-hardware-research  
**Commit:** f63ba52 (initial)

## Abgeschlossene Aufgaben

- [x] Repository-Initialisierung auf GitHub
- [x] Basisverzeichnisstruktur angelegt
- [x] .gitignore erstellt
- [x] CLAUDE.md und AGENTS.md erstellt
- [x] Memory-System eingerichtet
- [x] Feature-Branch erstellt

## Offene Aufgaben Phase 0

- [ ] ADB-RSA-Autorisierung (Gerät: `<REDACTED_SERIAL>`, aktuell unauthorized)
- [ ] Toolchain-Vervollständigung (Ninja, vollständiger PATH)
- [ ] HOST_ENVIRONMENT.md finalisieren
- [ ] BUILD_REQUIREMENTS.md erstellen
- [ ] Quellenregister sources.json anlegen

## Geräte-Analyse (wartet auf ADB)

### Zielgerät: Samsung Galaxy A56 5G (SM-A566B)

| Eigenschaft | Behauptet | Verifiziert |
|-------------|-----------|-------------|
| SoC | Exynos 1580 (S5E8855) | ⏳ Ausstehend |
| GPU | Xclipse 540 (RDNA-basiert) | ⏳ Ausstehend |
| NPU | bis 14,7 TOPS | ⏳ Ausstehend |
| Betriebssystem | Android 17 | ⏳ Ausstehend |
| /dev/vertex10 | Vorhanden | ⏳ Zu prüfen |
| /vendor/etc/enn | Vorhanden | ⏳ Zu prüfen |
| dumpsys npu | Informationen verfügbar | ⏳ Zu prüfen |
| SELinux | Enforcing | ⏳ Zu prüfen |

## Third-Party Repositorys (geklont, nicht materialisiert)

| Repo | SHA | Dateien | Relevanz |
|------|-----|---------|----------|
| a56-kernel | abf5b0a | 0 | Kernel-Quellen A56 |
| a55-kernel | a12a590 | 0 | Vergleich A55 Kernel |
| a56-device | 0a4707a | 0 | Device Tree, Konfiguration |
| enn | 977585f | 0 | Samsung ENN Framework |
| litert | fc64b4d | 0 | Google AI LiteRT |
| executorch | 0c19c95 | 0 | PyTorch ExecuTorch |
| iree | 2bb62ac | 0 | IREE Compiler/Runtime |
| llama-cpp | 79c69f4 | 0 | GGUF/LLM Runtime |
| vulkan | 979aefa | 0 | Vulkan-Headers, Samples |
| perfetto | e6a2946 | 0 | Perfetto Tracing |
| skills | 55ea27a | 0 | LiteRT Samples |

## Nächste Schritte

1. **Sofort:** ADB autorisieren lassen → Gerätediagnose starten
2. **Parallel:** Quellenmaterialisierung (sparse checkout) für Kernel-Recherche
3. **Danach:** Device-Profil-Skript entwickeln und ausführen

## Bekannte Blocker

| Blocker | Schwere | Lösungsansatz |
|---------|---------|---------------|
| ADB unauthorized | Hoch | RSA-Bestätigung am Gerät |
| Ninja fehlt | Mittel | winget installieren |
| NPU-Zugriff unbekannt | Hoch | Research auf legitimen Pfaden |
