# Wertvollste Follow-ups (Rangfolge, Stand 2026-12-02)

Diese Liste ist bewusst ehrlich: ein Punkt ist erst erledigt, wenn ein Lauf auf
Host **und** A56 bzw. ein reproduzierbarer Test ihn belegt. Keine geplante
Fähigkeit wird als vorhanden bezeichnet.

| Rang | Follow-up | Warum jetzt | Akzeptanz |
|---:|---|---|---|
| **1** | **A56-Streaming-Messung (file-backed CORE + mmap)** | **Der Emitter ist fertig:** `compiler/exynova_compile/pipeline.py:325-366` schreibt CORE tensorweise in `*.core.tmp`, `write_container()` streamt die Section per `path=` aus der Datei (kein 5-GB-`bytes`-Objekt), und `test_streaming_core_matches_buffered_and_cleans_temp` belegt Byte-Gleichheit plus Temp-Aufräumen. **Offen:** die ehrliche Messung auf dem A56, dass die Gewichte pro Token aus der Datei statt aus dem Page-Cache kommen. | Ein 3B-Lauf auf `SM-A566B` mit `--backend cpu` + CORE-Datei schreibt `proxy.<backend>.json` mit `peak_rss_mb`, `tok/s` und `wall_seconds`; die Werte werden als Telemetrie unter `local_artifacts/evidence/` abgelegt und in `benchmarks/ssot_metrics.json` verlinkt. |
| **2** | **NPU-Lowering-Compiler (`npu_lowering.py`)** | **Neue Messung (2026-12-02):** ein synthetisches
FULLY_CONNECTED/MLP-ENNC (`--target-hw 2`) läuft **nicht** über `exynova_npu_probe` aus der Shell:
`/dev/vertex10 rw=NO`, `EnnInitialize = ENN_RET_FAILED (1)` (Evidenz `local_artifacts/evidence/npu_fc_ennc_shell_probe.log`);
nur im signierten APK-Kontext läuft der Vendor-HumanSeg (7,03 ms). Damit ist bestätigt: ein Nutzer-ENNC
kann ohne NCP v26/App-Signatur nicht auf der NPU initialisieren — der Plan bleibt ehrlich `vendor_required`. **Im Compiler verdrahtet (`--npu-plan`):** der Planer zerlegt `RMSNORM` (MUL/MEAN/ADD/RSQRT/MUL), `ROPE` (SLICE/NEG/CONCAT/MUL/ADD), `SwiGLU` (LOGISTIC/MUL ×2) und `EMBED` (GATHER) in Standard-TFLite-Builtins mit exakten Op-IDs, schreibt `manifest.npu_lowering`, und `read_npu_plan()` lehnt einen Plan mit `executable: true` ab; `LINEAR`/`LM_HEAD`/`ATTENTION` bleiben `vendor_required`, `require_executable=True` wirft ehrlich; Op-IDs per Test gegen `tools/model_to_nnc.py` geparitet. | Ein lizenzierter `nncontainer-gen`-Lauf (NCP v26) wird gegen den Plan gediffed: gleiche Ops, gleiche Shapes; erst dann darf `executable` auf `true` wechseln. Bis dahin bleibt `ENN_NPU` für LLMs `BLOCKED`. |
| **3** | **Desktop-Split (Chat/Studio in Controller)** | **Weitgehend erledigt (2026-12-02):** `windows/exynova_desktop.py` delegiert Chat an `chat_controller.handle_desktop_chat()` und Skills an `studio_controller.skills_state()`/`save_user_skills_action()`; 8 neue Controller-Tests, Suite 109/109. **Offen:** `/api/status`, `/api/adb`, `/api/convert-nnc` und das 1.000-Zeilen-`INDEX_HTML` liegen weiter im Desktop. | Eigene `device_controller.py`/`ui_controller.py` mit Tests; der Desktop enthält nur noch Routing und die Composition Root. |
| **4** | **Kleinere Modelle zuerst auf dem A56** | **Weitgehend erledigt (2026-12-02):** 0.5B (`7,69 tok/s`, RSS 454 MB), 1.5B (`2,16 tok/s`, RSS 1130 MB) und 3B (`1,24 tok/s`, RSS 1885 MB) laufen echt auf der A56-Vulkan-GPU. | 7B mit demselben Pfad erneut versuchen (kürzere Sequenz, KV-Quant), Telemetrie ehrlich; danach den NPU-Plan gegen `nncontainer-gen` diffen. |
| **5** | **4-Bit-/Q8-KV-Cache** | 7B passt nur knapp in 8 GB; KV-Cache und Aktivierungen sind der nächste Hebel, nicht die Gewichte allein. | Konfigurierbarer KV-Quant, kleine Perplexity-/Textabweichung dokumentiert, RSS und tok/s auf der A56. |
| **6** | **A56-GPU-Autotuning (Subgroup 128/64)** | Der Vulkan-Kernel läuft (2,79× vs. Scalar), aber die Workgroup-Größe ist fest. | Beide Subgroup-Größen gemessen, die bessere als Default, Telemetrie mit Wave64/128. |
| **7** | **Prefix-/KV-Reuse über Turns** (neue Idee) | Jeder Chat-Turn berechnet den Prompt erneut; bei 7B sind das Minuten. Ein Prefix-Cache spart echte Zeit. | Zwei aufeinanderfolgende Turns mit gleichem System-Prompt: zweiter Turn < 50 % der Prompt-Zeit, Text identisch. |
| **8** | **`.exyllm` → GGUF-Export** (neue Idee) | Der Container ist ein Einbahnweg; ein Export macht Modelle in llama.cpp/ollama nutzbar und prüfbar. | `exynova_cli export-gguf` schreibt eine valide GGUF, die llama.cpp lädt; Roundtrip-Test mit Tiny-Modell. |
| **9** | **Thermik-/Leistungstelemetrie auf dem A56** (neue Idee) | 45-min-GPU-Lauf ohne Output könnte an Drosselung liegen; niemand hat es gemessen. | `thermal`-Feld in der Telemetrie (Akku-Temperatur, GPU-Frequenz), ein Lauf mit/ohne Kühlung verglichen. |
| **10** | **Fuzzing des Container-Readers** (neue Idee) | `read_container()` ist Sicherheitsgrenze; ein kaputter Header darf keinen Crash auslösen. | `tests`/Fuzz-Lauf mit 1.000 mutierten Headern: nur `ContainerError`, kein Traceback/Absturz. |
| **11** | **Echte Provider-Adapter** | `MultiProviderCoordinator` ist getestet, aber nur mit Callables. | Eine echte Anfrage auf zwei konfigurierte Provider verteilt, Timeout/Cancel und Fehlerisolierung sichtbar. |
| **12** | **CivitAI-/Bildmodell-Provider** | CivitAI liefert Checkpoints (SDXL/Flux), keine LLM-`.exyllm`. | Provider-Metadaten + legaler Download + echter Bild-Backend-Pfad mit Latenz; sonst klar als „nur Download“ markiert. |
| **13** | **REA-Workflow** | „Reverse Engineer Anything“ braucht Graph, Tokenizer, Tensor-Rollen und einen Bericht. | `rea`-Kommando erzeugt einen reproduzierbaren Analysebericht für GGUF, SafeTensors und `.nnc`. |
| **14** | **Reproduzierbare Builds** | `created_utc` und Host-Pfade müssen kontrolliert sein. | Zwei Builds mit `SOURCE_DATE_EPOCH` sind byte-identisch, inklusive Datei-SHA. |

## Bewusst nicht als Follow-up geführt

- **7B-GPU-Erfolg erzwingen:** Zwei Versuche sind ehrlich als Telemetrie
  dokumentiert (45 min ohne Output, `VmRSS ≈ 0,9 GiB`; mmap 42 min, 1,38 GiB).
  Erst Punkt 1/4 liefern die Datenbasis für einen dritten Versuch.
- **NPU-LLM ohne NCP v26:** Punkt 2 baut den Plan; ein ausführbares Blob ist
  ohne lizenzierten Compiler nicht möglich und wird nicht vorgetäuscht.
