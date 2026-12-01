# HANDOFF_CONTEXT.md — ExyNova (Universal Agent Harness & Compute SDK)

**Datum:** `2026-12-01T19:05+01:00`
**Status:** `Phasen 0–3 done · Phase 3.5 Compiler (.exyllm v4) auf Host + A56-GPU hardware-verifiziert · Phase 4 GGUF/llama.cpp-Brücke implementiert · NPU-Inferenz BLOCKED (BLK-05)`
**Repos:**
- Hauptprojekt: `c:\Users\Win11 Pro\Projects\ExyNova` (`main`)
- Öffentliches Kernel-SDK: `C:\Users\Win11 Pro\Projects\exynova-kernels` (`main`)

---

## 1. Schnelle Weiterarbeit (Claude Code, Codex, Freebuff, Antigravity)

Pflichtlektüre: [`AGENTS.md`](AGENTS.md) → [`PROJECT_STATE.md`](PROJECT_STATE.md) →
[`ROADMAP.md`](ROADMAP.md) → [`DECISIONS.md`](DECISIONS.md) → [`.exynova/tasks.json`](.exynova/tasks.json).

```powershell
python apps/cli/exynova_cli.py doctor
python -m unittest discover -s tests -p "test_*.py" -v
cargo test --manifest-path harness/rust/Cargo.toml
ctest --test-dir build-host -C Release --output-on-failure
ctest --test-dir "C:\Users\Win11 Pro\Projects\exynova-kernels\build-host" -C Release --output-on-failure
```

**Compiler (neu, Phase 3.5):**

```powershell
# HF-Ordner -> eine .exyllm v4 (Gewichte + Tokenizer + Plan + Hashes)
python tools/exynova_compile.py compile <hf_dir> -o model.exyllm --quant mixed --max-seq-len 1024
# GGUF (F32/F16/BF16/Q8_0/Q4_0-Tensoren)
python tools/exynova_compile.py compile model.gguf -o model.exyllm
# bestehendes v3-Modell ohne Requantisierung migrieren
python tools/exynova_compile.py repack alt.exyllm -o neu.exyllm --tokenizer alt.exyllm.tok
python tools/exynova_compile.py inspect model.exyllm
python tools/exynova_compile.py verify model.exyllm
# Ausführen (v3/v4 werden automatisch erkannt)
build-host\Release\exynova_cli.exe llm model.exyllm "Hallo" 32 --backend gpu --json
build-host\Release\exynova_cli.exe package model.exyllm
```

## 2. Verifizierter Stand dieser Session

- **Compiler-Pipeline:** HF-safetensors (BF16/F16/F32, sharded, tied embeddings, Qwen2-Bias) und GGUF-Parser/Dequant (F32/F16/BF16/Q8_0/Q4_0; K-Quants werden **abgelehnt**) → IR (RMSNorm/RoPE/GQA/SwiGLU, Fusion, FLOP-Plan) → Backend-Plan → `.exyllm v4` (`CORE` + `TOK` + `PLAN` + optionale `NPU*` + Manifest + SHA-256/CRC32).
- **Ein echtes Modell kompiliert:** SmolLM2-135M-Instruct (BF16) → **148,61 MiB** eine Datei in 8 s, SHA-256 `357341…fee25`.
- **Parität:** synthetisches HF-Modell → v4 → C++-Runtime liefert exakt die numpy-Referenz-Token `[96,123,126,17,101,100]`; Host- und A56-GPU-Lauf erzeugen dieselben 24 Token-IDs.
- **A56-Messung:** v4 GPU **6,0–7,1 tok/s** über wiederholte 64-Token-Läufe (TTFT 700–870 ms, 274 MiB RSS, Load 1,27 s inkl. SHA-256); CPU 7,52 tok/s → GPU/CPU **0,8–0,94×**. Die v3-Baseline schwankte unter derselben thermischen Last zwischen 6,3 und 9,1 tok/s; ein v4-spezifischer Rückschritt ist daraus nicht ableitbar. Kein erfundener Speedup.
- **Integrität:** manipuliertes Byte wird per SHA-256 abgelehnt; `SOURCE_DATE_EPOCH` erzeugt byte-identische Pakete.
- **Tests:** Python **40/40** (23 Compiler-Tests inkl. GGUF-F32/Q4_0-E2E, Repack, CPU-/GPU-Kernel-Wahrheit), Host-CTest **7/7** (neu `test_exyllm_v4`), `cargo` **8/8**, `exynova-kernels` **3/3**, A56 `test_vulkan_compute` `0 failure(s)`.
- **Plan & Metadaten korrigiert (Audit-Runde 1):** FLOP-Formel (`2·tokens·in·out`, SmolLM2 = 269,0 MFLOP/token statt 63,3 GFLOP), Kernelnamen spiegeln den echten Dispatch (`matvec_q4_0_tiled4` nur bei `M>=1536`, sonst `matvec_q4_0`; `matvec_q8_0`; kein GPU-Anspruch für F32), Fused-SwiGLU nutzt `matvec_q4_0_batch`; Repack leitet die Quantisierung aus den v3-Flags ab; tied LM-Head wird nur bei `tie_word_embeddings=true` aliast und nicht doppelt gezählt.
- **Phase 4 ergänzt:** `inference/gguf/llamacpp_adapter.py` (Server-Lifecycle, `/completion`, `/v1/chat/completions`, JSON-Schema→GBNF), `model_manager.py` (kuratierte GGUF-Modelle, SHA-256, Disk-Check), `native.py` (`NativeBridge`, ehrlicher Vergleich). Qwen3.5-4B-Lauf steht noch aus.

## 3. NPU-Wahrheit (nicht überspringen)

- `.exyllm v4` **kann** vorcompilierte ENN-Segmente paketieren (`--npu-segments`, `NPU0…`, `plan.npu.status=packaged`). `--npu require` bricht ohne Segmente ab.
- **Kein Transformer-Lowering auf die NPU:** echte NPU-Ausführung (`TargetHw=4`) benötigt ein NCP-v26-Programm (`cmdq isa`, DMA/LLC) aus Samsungs nicht-öffentlichem Offline-Compiler; ohne ihn existiert kein ausführbares NPU-Programm.
- **A56-Messung (Shell):** `EnnInitialize` → `ENN_RET_FAILED (1)`, `/dev/vertex10` `rw=NO`; NNAPI nur `nnapi-reference` (CPU), `accelerator_count=0`.
- Der Compiler schreibt `npu.status=blocked` samt Begründung in jedes Paket und platziert **keine** Ops auf `NPU_ENN`. GPU-Arbeit wird nie als NPU bezeichnet.
- Nächste Schritte: NPU-1 (ENN im APK-Kontext), NPU-2 (Vendor-Compiler/NCP-Emitter), NPU-3 (Segment-Lowering + numerische Prüfung). Siehe [`ROADMAP.md`](ROADMAP.md#npu-inferenz-track-blk-05-parallel-zu-phase-354).

## 4. Sicherheits- & Lizenzregeln (strikt)

- Niemals Keys aus `~/.cc-providers`, `~/.bluesminds`, `~/.tradeora` oder `.env` lesen/loggen/committen.
- Niemals Header/Client-IDs spoofen (AgentRouter `401` bleibt ehrlich `BLOCKED`).
- Niemals ADB-Seriennummern, `.apk`, `.exyllm`, `.nnc`, `.secrets*` oder `harness/rust/target/` committen.
- Strikte **No-GPL/AGPL**-Regel; llama.cpp wird nur als separater Prozess (MIT) angebunden, nicht gelinkt.
- `.exyllm`-Dateien sind Build-Artefakte und bleiben in `local_artifacts/` (gitignored).
