# ExyNova Multimodal Mesh — Screenshot-Verstehen auf dem A56

**Status:** `host_tested` (Python-Mesh, Verifier, prozedurale Kunst) · **Gerätepfad:** JNI/Android unverändert angebunden, Mesh läuft hostseitig
**Ziel:** ExyNova soll sich wie ChatGPT/Gemini bedienen lassen — Screenshot oder Foto einwerfen, auf eine Stelle zeigen, eine Frage stellen — und die Antwort aus **mehreren kleinen Modellen plus dem lokalen LLM** entsteht, verteilt über CPU, GPU und NPU.

## 1. Das ehrliche Design: Evidenz statt Halluzination

Ein 4B-LLM auf einem Telefon kann ein Bild nicht „sehen“. Ein Caption-, OCR- oder Detektor-Modell ist in diesem Build **nicht installiert**. Deshalb ist der Mesh bewusst *evidenzbasiert*:

```
Bild → perceive (NumPy-Messung) → proposals (Regionen) → route (Frage→Experten)
     → describe (Caption nur aus Messwerten) → reason (Evidenz-Prompt fürs LLM)
     → verify (unabhängige Prüfung gegen dieselben Messwerte)
```

Jede Stufe meldet `backend`, `status` (`executed` / `unavailable` / `configured`) und `reason`. Es gibt **keine erfundenen Confidence-Werte**. Semantische Labels („Hund“, „Überschrift: …“) werden ohne Modell **nicht** erfunden — der Prompt sagt dem LLM ausdrücklich, welche Fähigkeiten fehlen.

### Gemessene Merkmale (`harness/multimodal/vision_features.py`)

| Merkmal | Verfahren | Skala |
|---|---|---|
| Helligkeit / Kontrast | BT.601-Luma, Mittelwert / Standardabweichung | 0…1 |
| Farbigkeit | Hasler-Süsstrunk, auf 100 normiert | 0…1 |
| Kantendichte | 3×3-Sobel auf Luma, Schwelle 0,12 | Anteil 0…1 |
| Palette | deterministisches k-Means (Luma-Quantile, 12 Iterationen) | bis 6 Farben + Anteil |
| Layout | 4×4-Luma-Raster | 16 Werte |
| Salienz | Sobel-Energie: Centroid + BBox der Top-10 % | normiert |
| Fokus-Crop | 26 % der kurzen Seite um den Tap, geklemmt und markiert | Palette/Helligkeit/Kanten |
| Text-Struktur | Hinweis aus Zeilenkanten-Wechseln | **kein OCR** |

Der Report ist byte-stabil: gleiche Datei → gleicher `fingerprint_sha256`, gleiche Zahlen. Große Screenshots werden für die Analyse auf max. 512 px skaliert; die Originalmaße bleiben im Report.

## 2. Modell-Slots und ihr wahrer Status

| Slot | Backend (geplant) | Status in diesem Build | Begründung |
|---|---|---|---|
| Caption | NPU | `unavailable` | kein Caption-ONNX-Modell vorhanden |
| OCR | NPU | `unavailable` | kein OCR-Modell vorhanden |
| Detektor | GPU | `unavailable` | kein Detektor-Modell vorhanden |
| Segmenter | NPU | `unavailable` | kein Segmenter-Modell vorhanden |
| Router | CPU | `executed` | deterministische Keyword-Zuordnung |
| LLM | GPU/CPU | `configured` nur mit Callable | sonst `evidence_only`-Antwort |

Wird ein echtes `.onnx` übergeben (`SmallModelMesh(expert_models={"ocr": "..."})`), wechselt der Slot auf **`configured`** — nicht auf `executed`. Ausführung setzt eine ONNX-Runtime voraus und wird von diesem Modul nie behauptet.

## 3. Der Evidenz-Prompt für das LLM

`report["evidence_prompt"]` ist ein kompakter deutscher Text mit:

- Bildmaßen, Analyseauflösung
- Helligkeit, Kontrast, Farbigkeit, Kantendichte, dunkle/helle Flächenanteile
- vollständiger Palette mit Anteilen
- 4×4-Luma-Raster
- Regionen (Salienz, Tap-Crop, kontrastreichste Zelle) mit BBox und Begründung
- **immer** einer Zeile `NICHT VERFÜGBAR in diesem Build: Objekterkennung, OCR/Textlesung, Szenen-/Caption-Semantik.`
- der Frage und der Anweisung, mindestens einen Messwert zu zitieren

Damit kann ein lokales Qwen-Modell eine *belegte* Antwort formulieren, ohne Bildinhalte zu erfinden. Ohne LLM-Callable liefert der Mesh eine `evidence_only`-Antwort, die nur Messwerte enthält.

## 4. Unabhängige Antwortprüfung (`verify.py`)

Der Verifier fragt **nie** das antwortende Modell. Er prüft:

1. **non_empty** — Antwort vorhanden und nicht leer.
2. **measured_anchor** — mindestens ein gemessener Wert (Farbe, Maß, Prozent) kommt vor.
3. **supported_claims** — OCR-Zitate/Objekt-/Szenenbehauptungen, obwohl das Modell nicht lief, sind ein harter Fehler.
4. **numeric_consistency** — jede `#rrggbb`-Farbe muss in der Palette liegen; Prozente müssen zu Palette/Messwerten passen (±6 Punkte); Bildmaße müssen stimmen.
5. **determinism** — Perception wird erneut ausgeführt; Fingerprint und Globalwerte müssen identisch sein.

Urteil: `fail` bei hartem Widerspruch, `warn` bei fehlendem Beleg, `pass` nur wenn alles stimmt. Das ist bewusst konservativ und kein semantischer Judge.

## 5. Prozedurale Kunst + Animation (`tools/art/`)

Das ist **kein Diffusionsmodell**. Es ist ein deterministischer Generator:

- SHA-256 von `(prompt, style, seed)` → Seed
- Wertrauschen/fBm-Flow-Feld, Domain-Warping, radiales Licht, Horizont-Silhouetten, Sterne, Vignette, Grain
- Stile: `aurora`, `ember`, `ocean`, `mono`
- gleiche Eingaben → **byte-identische PNGs**
- `synth_frames()` verschiebt nur die Flow-Phase → kohärente Animation statt Flackern

```powershell
python tools/art/animate.py --prompt "ExyNova aurora over a silicon skyline" `
  --out local_artifacts/art/exynova_aurora.gif --frames 32 --size 384 --style aurora --video
```

Erzeugt GIF (32 Frames, 384×384, 41 ms/Frame) und — falls `ffmpeg` im PATH liegt — H.264-MP4. Fehlt ffmpeg, meldet das Ergebnis ehrlich `status: unavailable` statt einer Scheindatei.

## 6. Gemessener Teststand

```
python -m unittest tests.test_multimodal_mesh tests.test_art_synth -v
Ran 20 tests in 2.4s — OK
```

Enthalten: Schema/Determinismus, Tap-Crop + Clamping, 1×1-Bild, `unavailable`-Semantik, konfigurierte ONNX-Modelle ohne Ausführungsbehauptung, LLM-Fabrikation → `fail`, LLM-Ausnahme → `evidence_only`, Zahlen-/Farbwiderspruch, leere Antwort, GIF-Framecount, MP4-Fallback.

**Realer Lauf auf einem A56-Screenshot** (`local_artifacts/evidence/ui_after_tab_0.png`, 1080×2340):

- Helligkeit 0,16 · Kontrast 0,12 · Kantendichte 17 % · Palette `#1f1e1b` (58 %), `#302d29` (18 %), `#171614` (9 %)
- Antwort: `Gemessen: 1080×2340 px, Helligkeit 0.16, …` (`answer_source: evidence_only`)
- Verifier: **`pass`**, keine fehlgeschlagenen Checks
- Trace: `perceive 200,6 ms · proposals 0,02 ms · route 0,01 ms · describe 0,01 ms · reason 0,007 ms (unavailable) · verify 170,3 ms`

Die Kunst-Evidenz liegt unter `local_artifacts/art/exynova_aurora.gif` (3,47 MB) und `.mp4` (189,8 KB).

## 7. Grenzen (nicht überspringen)

- **Keine semantische Bilderkennung** in diesem Build. Objektnamen, OCR-Text und Szenenlabels sind ausdrücklich nicht verfügbar und werden nicht erfunden.
- Die Perception läuft hier auf der **CPU** (NumPy). GPU-/NPU-Ausführung der Bildmodelle existiert separat im Android-JNI-Pfad (`nativeRunNpuImageStudioJson`), nicht in diesem Python-Modul.
- Der Mesh liefert dem LLM Evidenz; die Qualität der finalen Formulierung hängt vom gewählten lokalen Modell ab und wird separat geprüft.
- Ein echtes Caption-/OCR-/Detektor-Modell muss als ONNX-Graph vorliegen **und** von einer Runtime ausgeführt werden; `configured` ist kein Beweis für Ausführung.
