# HANDOFF_CONTEXT.md — ExyNova Compute SDK

**Datum:** 2026-11-27  
**Zielgerät:** Samsung Galaxy A56 5G (`SM-A566B`, Exynos 1580 / `s5e8855` / `Santa`, `Xclipse 540` GPU, `ENN 2.3.30` NPU `/dev/vertex10`) — aktuell USB **nicht angeschlossen**  
**Repos:**
- Haupt-SDK & App: `c:\Users\Win11 Pro\Projects\ExyNova` (`origin/main`)
- Public Kernel SDK: `C:\Users\Win11 Pro\Projects\exynova-kernels` (`origin/main`)

## Aktueller Stand (27.11.2026 — Offline-Weiterentwicklung abgeschlossen)
1. **Neue C++ LLM Engine & JNI Streaming (`Host-getestet`, `6/6` CTest + ARM64 APK kompiliert):**
   - `runtime/include/exynova/llm_engine.h` & `runtime/src/llm_engine.cpp`:
     - UTF-8-sicheres Token-Streaming (`StreamCallback on_token`), `stopped_early`, Multi-Turn KV-Cache-Prefix-Wiederverwendung (`cached_tokens_` -> `cached_prefix_tokens`) und direkter C++ Karpathy-`.bin` + `tokenizer.bin` -> `.exyllm v3` + `.tok` Konverter (`convert_karpathy_bin_to_exyllm`).
   - `sdk/src/exynova_jni.cpp` & `ExyNovaNative.java`:
     - Lock-freier Abbruch (`nativeCancelLlm`), KV-Reset (`nativeResetChatKvCache`), Live-Streaming (`nativeStreamLlmModelJson`, `nativeStreamNpuVisionChatJson` inkl. Galerie-Foto-Statistik & NPU `/dev/vertex10` Check) und `.bin` Konvertierung (`nativeConvertKarpathyBinToExyllmJson`).
2. **ChatGPT-Like Android UI Redesign (`Kompiliert` -> `local_artifacts\ExyNovaHardwareLab-debug.apk`, `9,339,360 B`):**
   - Neue Klassen: `ChatSessionStore.java` (persistenter Multi-Turn-Verlauf + begrenzter ChatML-Builder) + erweitertes `HuggingFaceCatalog.java`.
   - `MainActivity.java`: Minimalistische ChatGPT-Kopfzeile (`☰`, Modell-Pill, `✎`), linker Slide-Out-Sidebar-Drawer mit Chat-Verlauf, 5 Design-Themes (`ChatGPT / Codex` Standard `#212121`, `Claude`, `DeepSeek`, `Antigravity`, `Freebuff`), Center-Greeting mit 4 Startkarten, schwebender Pillen-Composer mit `+` Menü, `NPU`-Vision-Toggle und `↑` / `■` Streaming-/Stopp-Button, Code-Block- & `<think>`-Box-Rendering, PNG-Export im Bild-Studio, Skills-Toggles und direkter In-App TinyStories Downloader.
3. **Windows Desktop & Tooling (`Host-getestet`, `self_test = PASS`):**
   - `windows/exynova_desktop.py`: ChatGPT-Dark-Standard, echte lokale `.exyllm`-Inferenz über `exynova_cli.exe --prompt-file` (getestet mit `stories15m_q4_0.exyllm` @ `63.98 tok/s` Host CPU & `qwen25_05b_q8_0.exyllm` @ `2.07 tok/s`), Anzeige von `live_report.json`.
   - `tools/download_hf_llm.py`: Zusätzliche Presets (`smollm2-360m`, `qwen2.5-coder-0.5b`, `qwen2.5-0.5b-abliterated`, `qwen2.5-1.5b-abliterated`) und `max_seq_len = 1024`.
   - `scripts/install_when_connected.ps1`: 1-Klick-Installation sobald das Galaxy A56 wieder per USB verbunden wird.

## Nächste Schritte sobald Galaxy A56 wieder verbunden ist
1. `.\scripts\install_when_connected.ps1` ausführen -> installiert `ExyNovaHardwareLab-debug.apk` (`9.34 MB`) automatisch auf `SM-A566B`.
2. Optional Live-Verifikation mit Screenshots (`vision_chat_demo`, `studio_demo`, neuer ChatGPT-Startscreen + Sidebar-Drawer) und Status auf `Hardwareverifiziert` hochstufen.
3. Vorherige hardwareverifizierte A56-Werte bleiben unverändert gültig (`14/14` `test_vulkan_compute`, `6/6` `sister_probe`, `Qwen2.5-1.5B` `1.56 tok/s`).
