# Wertvollste Follow-ups (Rangfolge, Stand 2026-12-02)

Diese Liste ist bewusst ehrlich: ein Punkt ist erst erledigt, wenn ein Lauf auf
Host **und** A56 bzw. ein reproduzierbarer Test ihn belegt. Keine geplante
Fähigkeit wird als vorhanden bezeichnet.

## Erledigt in dieser Runde

| Erledigt | Beleg |
|---|---|
| **A56-Streaming-Messung (file-backed CORE + mmap)** | 0.5B und 3B mit v5-Paketen (`manifest.core_emitter.file_backed=true`) und 16 Tokens auf `SM-A566B`: 0.5B `5,45 tok/s` (`random`, 451,73 MB) / `2,64 tok/s` (`sequential`, 280,29 MB); 3B `0,47 tok/s` (`sequential`, 1845,16 MB) / `0,31 tok/s` (`random`, 1814,56 MB). Evidenz: `local_artifacts/evidence/qwen25_0*_filecore_16tok*.json`, `.telemetry.json`. |
| **7B auf der A56-GPU** | 8 Tokens, `0,24 tok/s`, Peak-RSS 1567,66 MB, TTFT 24,5 s, Q8-KV (1.849.344 B), 256 MB GPU-Cache, `--mmap-advice sequential`, Text „ Paris. The capital of Spain is Madrid“. 4-Token-Lauf bestätigt (`0,28 tok/s`). Evidenz: `qwen25_7b_a56_gpu_seq_8tok.{json,telemetry.json}`. |
| **Ursache des 7B-I/O-Thrashings** | `MADV_RANDOM` deaktivierte Read-Ahead bei 5,4 GiB mmap. `MADV_SEQUENTIAL` + `POSIX_FADV_SEQUENTIAL` machten aus 45 min ohne Token einen 62-s-Lauf mit 8 Tokens. `--mmap-advice random\|normal\|sequential` ist in CLI und Runtime verdrahtet. |
| **Q8-KV-Cache** | int8 + eine Scale pro Position im C++-Runtime; Host-Parität (FP32 884.736 B vs. Q8 224.256 B, identische Token), C++-Tests 27/27. A56: 7B 1.849.344 B, 3B 2.396.160 B, 0.5B 811.008 B; `kv_cache_quant: Q8_0` im CLI-JSON. |
| **Desktop-Split** | `/api/status`, `/api/adb`, `/api/convert-nnc` in `device_controller.py`/`converter_controller.py`, `INDEX_HTML` in `windows/static/index.html`; Desktop ist 354-Zeilen-Composition-Root. 18 neue Controller-/UI-Tests, Suite **128/128**, Self-Test PASS. |
| **UI/App geschmeidiger** | Ehrlicher „working… m:ss“-Indikator statt Fake-Streaming, Markdown, Copy, Export, Provider-Modus, Live-Telemetrie, Toasts, Shortcuts; neue Endpunkte `/api/health`, `/api/telemetry`. |

| **Prefix-/KV-Reuse über Turns** | Host (`smollm2` **`9,05×`**) & **A56 Vulkan GPU** (`Qwen2.5-0.5B`: `9392,52 → 479,24 ms`, `35` gecacht = **`19,60×`**; `Qwen2.5-3B`: `85835,90 → 4001,90 ms`, `33` gecacht = **`21,45×`**) verifiziert. Evidenz: `local_artifacts/evidence/a56_prefix_kv_reuse_{05b,3b}.json`, CTest `test_multiturn_prefix_kv_reuse`. |
| **Hybrid-NPU+GPU Single-File v4 (`npu-bundle` + APK)** | `npu-bundle` bettet validierte `.nnc`/`TFL3`-Payloads als `NPU0` in `.exyllm v4` ein (`6` Python-Tests + CTest `test_v4_npu_segment_extraction_and_overlap`). Live in der APK auf A56: `NPU0` extrahiert, `/dev/vertex10` (`16,34 ms`, `nonzero=true`) + Vulkan GPU (`prefill 785,1 ms`, `decode 2225,7 ms`, ehrlich `0,902×` Overlap; `a56_apk_hybrid_v4_npu_gpu.json`). |
| **Clean-Room NCP-v26 Structural Emitter (`ncp_v26.py`)** | Emittiert 200B `NCP v26` + `ENNC v211` (`TargetHw=4`). Live auf A56 `/dev/vertex10` bis `VS4L S_GRAPH` vorgedrungen; Kernel liefert `RequestUniqueId v5 Failed, errno(14)` (`BLK-05` exakt bis zum ioctl belegt, `a56_ncp26_cleanroom_probe.json`). |
| **A56-GPU-Autotuning (`Wave64` vs `Wave128`)** | `matvec_q4_0_tiled4_w128.comp` + `autotune_q4_workgroup()` auf A56: `Wave64` (`313,98 µs`) schlägt `Wave128` (`395,39 µs`) bei `4096×1536`, `0 failures` (`a56_vulkan_wave64_vs_128.log`). |
| **`.exyllm` → GGUF v3 Export (`gguf_export.py`)** | `export-gguf` schreibt GGUF v3 inkl. F32/F16/Q8_0/Q4_0 & Tokenizer; Roundtrip-Tests über `frontends/gguf.py` grün (`test_ncp_v26_and_gguf_export.py`). |
| **Thermik-/Leistungstelemetrie auf A56** | `exynova_cli` `--json` liefert echte sysfs-Takte & Auslastung (`cpu0/4/7_freq_khz`, `gpu_clock=544 MHz`, `gpu_busy=83%`; `a56_thermal_autotune_05b.json`). |
| **Fuzzing Container-Reader (1.000 Fälle)** | `tests/test_container_fuzz.py` (1.000 deterministische Header/Manifest/CRC-Mutationen) — nur `ContainerError`, 0 Abstürze. |
| **Echte Multi-Provider-HTTP- & CivitAI-Adapter** | Paralleler HTTP-Fan-out über 2 Loopback-OpenAI-Endpoints inkl. Timeout/Cancel-Isolation (`test_followups_platform.py`) + CivitAI `Range`-Resume + ehrliches `download_and_inspect_only`. |
| **REA-Workflow (`rea_inspect.py`, `rea` CLI)** | JSON + Markdown Reports für `.gguf`, `.safetensors`, `.exyllm v4`, `.nnc` (inkl. NCP-v26). |
| **Reproduzierbare Builds (`SOURCE_DATE_EPOCH`)** | Normalisierte `source.path`-Basenames + deterministischer Timestamp → byte-identische SHA-256 über verschiedene Verzeichnisse. |
| **Modell-Downloads mit HTTP `Range`-Resume** | `206 Partial Content` / `416` Resume + Streaming-SHA-256 in `model_manager.py` & `civitai_adapter.py` (`test_followups_platform.py`). |
| **Kontextverschiebung (Sliding-Window KV-Shift)** | `shift_kv_cache()` in FP32 & Q8 (`80` Tokens bei `max_seq_len=64` Host-CTest; **live A56 GPU**: `48` Tokens bei `max_seq_len=32`, `kv_shifts=2`, `6,11 tok/s`, `a56_kv_shift_05b.json`). |

## Verbleibende Rangfolge

| Rang | Follow-up | Warum jetzt | Akzeptanz |
|---:|---|---|---|
| **1** | **Lizenzierter S5E8855 NCP-v26 Codegen (`BLK-05`)** | Clean-Room-`ENNC v211` + `TargetHw=4` erreicht auf `/dev/vertex10` bereits `VS4L S_GRAPH` und scheitert erst dort an `RequestUniqueId v5 Failed, errno(14)`. Für ausführbare NPU-LLM-Blobs fehlt nur S5E8855-`cmdq isa`-Mikrocode aus Samsungs geschlossenem `nncontainer-gen`. | Lizenzierter `nncontainer-gen`-Lauf (NCP v26) läuft mit `EnnOpenModel == ENN_RET_SUCCESS` und numerischer Parität gegen FP32/GPU. |

## Bewusst nicht als Follow-up geführt

- **7B-GPU-Erfolg erzwingen:** Erledigt. Die beiden fehlgeschlagenen Versuche
  bleiben als Evidenz dokumentiert; der erfolgreiche Sequential-Lauf ist die
  neue, reproduzierbare Messung (4 und 8 Tokens).
- **NPU-LLM ohne NCP v26:** Punkt 1 baut den Plan; ein ausführbares Blob ist
  ohne lizenzierten Compiler nicht möglich und wird nicht vorgetäuscht.
- **Fake-Streaming im Chat:** Die UI zeigt einen ehrlichen Arbeitsindikator,
  keine erfundenen Token. Echte Token-Streaming-Ausgabe braucht zuerst eine
  Streaming-API in der Runtime.
