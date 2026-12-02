"""ExyNova multimodal small-model mesh (screenshot understanding on the A56).

The mesh is deliberately *evidence-grounded*: small perception models measure
the pixels, the measured evidence is handed to the on-device LLM, and a separate
verifier checks the resulting answer against those measurements. No stage is
allowed to claim that a model ran when it did not, and no semantic label is
fabricated when a caption/OCR/detector model is absent.

Typical use::

    mesh = SmallModelMesh()
    report = mesh.ask("screenshot.png", "Wie dunkel ist die Oberfläche?", tap=(0.5, 0.3))
    print(report["answer"])
    print(report["verification"]["verdict"])

With real ONNX models available, pass them as ``expert_models``. They are marked
``configured``; execution still requires an ONNX runtime and is never claimed by
this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Sequence

from harness.multimodal.verify import AnswerVerifier
from harness.multimodal.vision_features import analyze_image

SCHEMA_VERSION = "exynova.multimodal.mesh/1"

_ROUTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "color": ("farbe", "farben", "palette", "color", "colour", "bunt", "hex"),
    "text": ("text", "schrift", "lesen", "beschriftung", "ocr", "überschrift", "ueberschrift"),
    "layout": ("layout", "aufbau", "anordnung", "struktur", "wo ", "position", "rechts", "links"),
    "brightness": ("hell", "dunkel", "kontrast", "beleuchtung", "bright", "dark", "contrast"),
    "object": ("objekt", "gegenstand", "was ist", "wer ist", "erkenn", "object", "thing"),
    "chart": ("diagramm", "chart", "grafik", "tabelle", "verlauf", "graph"),
    "detail": ("detail", "scharf", "kante", "textur", "edge", "sharp"),
}


@dataclass(frozen=True)
class ExpertSlot:
    """A model slot in the mesh, with its honest execution status."""

    name: str
    kind: str  # caption | ocr | detector | segmenter | router | llm
    backend: str  # cpu | gpu | npu | llm
    status: str  # unavailable | configured
    reason: str
    model_path: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _now_ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 3)


def _hex_list(palette: Sequence[dict[str, Any]], limit: int = 3) -> str:
    return ", ".join(f"{p['hex']} ({p['share'] * 100:.0f}%)" for p in palette[:limit])


def _bbox_area(bbox: Sequence[float]) -> float:
    return max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))


class SmallModelMesh:
    """Orchestrate perception experts and an optional on-device LLM.

    Parameters
    ----------
    expert_models:
        Optional mapping ``kind -> path`` of real ONNX model files. Supplying a
        path marks that slot ``configured``; it does not execute it.
    llm:
        Optional callable ``(evidence_prompt, question) -> str``. When omitted,
        the mesh answers from measured evidence only (``answer_source`` says so).
    """

    def __init__(
        self,
        expert_models: dict[str, str] | None = None,
        llm: Callable[[str, str], str] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.expert_models = {k: str(v) for k, v in (expert_models or {}).items()}
        self.llm = llm
        self._clock = clock
        self.slots = self._build_slots()

    # -- slots -------------------------------------------------------------
    def _build_slots(self) -> list[ExpertSlot]:
        slots: list[ExpertSlot] = []
        defaults = (
            ("caption", "npu", "no caption ONNX model present in this build"),
            ("ocr", "npu", "no OCR ONNX model present in this build"),
            ("detector", "gpu", "no object-detector ONNX model present in this build"),
            ("segmenter", "npu", "no segmenter ONNX model present in this build"),
        )
        for kind, backend, missing in defaults:
            path = self.expert_models.get(kind)
            if path:
                slots.append(
                    ExpertSlot(
                        name=f"{kind}-onnx",
                        kind=kind,
                        backend=backend,
                        status="configured",
                        reason="model file configured; ONNX runtime is not linked into this build, so execution is not claimed",
                        model_path=path,
                    )
                )
            else:
                slots.append(ExpertSlot(f"{kind}-slot", kind, backend, "unavailable", missing))
        slots.append(
            ExpertSlot(
                name="evidence-router",
                kind="router",
                backend="cpu",
                status="executed",
                reason="deterministic keyword routing over measured features",
            )
        )
        slots.append(
            ExpertSlot(
                name="on-device-llm",
                kind="llm",
                backend="llm",
                status="configured" if self.llm is not None else "unavailable",
                reason="LLM callable supplied" if self.llm is not None else "no LLM callable supplied; evidence-only answer",
            )
        )
        return slots

    def _slot(self, kind: str) -> ExpertSlot | None:
        for slot in self.slots:
            if slot.kind == kind:
                return slot
        return None

    def _models_block(self) -> dict[str, Any]:
        return {
            "caption": self._slot("caption").status if self._slot("caption") else "unavailable",
            "ocr": self._slot("ocr").status if self._slot("ocr") else "unavailable",
            "detector": self._slot("detector").status if self._slot("detector") else "unavailable",
            "segmenter": self._slot("segmenter").status if self._slot("segmenter") else "unavailable",
            "ocr_executed": False,
            "detector_executed": False,
            "caption_executed": False,
            "note": "status 'configured' means a model file exists; it does not mean the graph ran.",
        }

    # -- stages ------------------------------------------------------------
    def _perceive(self, image: Any, tap: tuple[float, float] | None) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = self._clock()
        features = analyze_image(image, tap=tap)
        features["models"] = self._models_block()
        return features, {
            "stage": "perceive",
            "backend": "cpu",
            "status": "executed",
            "reason": "numpy pixel measurements (no learned model)",
            "ms": _now_ms(t0),
            "summary": f"{features['source']['width']}x{features['source']['height']}, brightness {features['global']['brightness']}",
        }

    def _propose(self, features: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t0 = self._clock()
        proposals: list[dict[str, Any]] = []
        sal = features["saliency"]
        if _bbox_area(sal["bbox"]) >= 0.01:
            proposals.append(
                {
                    "id": "p-salient",
                    "kind": "salient_region",
                    "bbox": list(sal["bbox"]),
                    "basis": "top-decile Sobel energy bounding box",
                }
            )
        focus = features.get("focus")
        if focus:
            proposals.append(
                {
                    "id": "p-focus",
                    "kind": "focus_region",
                    "bbox": list(focus["box"]),
                    "basis": "user tap crop",
                    "stats": {
                        "brightness": focus["brightness"],
                        "edge_density": focus["edge_density"],
                        "palette": focus["palette"][:3],
                    },
                }
            )

        # High-contrast grid cell: measured luma deviation from the image mean.
        grid = features["layout"]["luma_grid"]
        mean_luma = features["global"]["brightness"]
        best: tuple[float, int, int] | None = None
        for gy, row in enumerate(grid):
            for gx, value in enumerate(row):
                score = abs(float(value) - float(mean_luma))
                if best is None or score > best[0]:
                    best = (score, gx, gy)
        if best is not None:
            _, gx, gy = best
            rows, cols = features["layout"]["grid"]
            proposals.append(
                {
                    "id": "p-grid",
                    "kind": "high_contrast_cell",
                    "bbox": [gx / cols, gy / rows, (gx + 1) / cols, (gy + 1) / rows],
                    "basis": f"luma deviates {best[0]:.3f} from mean",
                }
            )
        return proposals, {
            "stage": "proposals",
            "backend": "cpu",
            "status": "executed",
            "reason": "deterministic saliency/grid proposal rules",
            "ms": _now_ms(t0),
            "summary": f"{len(proposals)} regions",
        }

    def _route(self, question: str, features: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = self._clock()
        text = (question or "").lower()
        topics = [topic for topic, words in _ROUTE_KEYWORDS.items() if any(w in text for w in words)]
        if not topics:
            topics = ["brightness", "color", "layout"]
        # Object questions need a detector; say so instead of guessing.
        unmet = [t for t in topics if t == "object" and not features["models"]["detector_executed"]]
        text_needs = [t for t in topics if t == "text" and not features["models"]["ocr_executed"]]
        return {
            "topics": topics,
            "unmet_topics": unmet,
            "text_unavailable": bool(text_needs),
            "experts": ["perception"] + (["detector"] if "object" in topics else []) + (["ocr"] if "text" in topics else []),
        }, {
            "stage": "route",
            "backend": "cpu",
            "status": "executed",
            "reason": "keyword router",
            "ms": _now_ms(t0),
            "summary": ",".join(topics),
        }

    def _describe(self, features: dict[str, Any], route: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        t0 = self._clock()
        g = features["global"]
        src = features["source"]
        orientation = "hochkant" if src["height"] > src["width"] else ("quer" if src["width"] > src["height"] else "quadratisch")
        tone = "sehr dunkel" if g["brightness"] < 0.18 else "dunkel" if g["brightness"] < 0.38 else "mittelhell" if g["brightness"] < 0.65 else "hell"
        detail = "sehr viele Kanten" if g["edge_density"] > 0.30 else "viele Kanten" if g["edge_density"] > 0.15 else "wenige Kanten"
        parts = [
            f"{src['width']}x{src['height']} px, {orientation}",
            f"Tonalität {tone} (Helligkeit {g['brightness']:.2f}, Kontrast {g['contrast']:.2f})",
            f"Palette {_hex_list(g['palette'])}",
            f"{detail} (Kantendichte {g['edge_density']:.2f})",
            f"Farbigkeit {g['colorfulness']:.2f}",
        ]
        if features.get("focus"):
            f = features["focus"]
            parts.append(f"Fokusbereich bei ({f['tap'][0]:.2f}, {f['tap'][1]:.2f}) mit Helligkeit {f['brightness']:.2f}")
        caption = "; ".join(parts) + ". Semantische Objekt- oder Textbeschreibung ist ohne caption/OCR-Modell nicht gemessen."
        return caption, {
            "stage": "describe",
            "backend": "cpu",
            "status": "executed",
            "reason": "template assembled exclusively from measured values",
            "ms": _now_ms(t0),
            "summary": f"{len(parts)} measured clauses",
        }

    def _evidence_prompt(self, features: dict[str, Any], proposals: list[dict[str, Any]], route: dict[str, Any], question: str) -> str:
        g = features["global"]
        src = features["source"]
        lines = [
            "Du bist ExyNova auf einem Galaxy A56. Antworte NUR mit den folgenden gemessenen Werten.",
            "Wenn eine Frage nach Objekten, Text oder Szenen fragt und dafür kein Modell gelaufen ist, sage das ausdrücklich.",
            "",
            f"Bild: {src['width']}x{src['height']} px, Analyse {src['analyzed_width']}x{src['analyzed_height']}.",
            f"Helligkeit {g['brightness']:.3f}, Kontrast {g['contrast']:.3f}, Farbigkeit {g['colorfulness']:.3f}, Kantendichte {g['edge_density']:.3f}.",
            f"Dunkle Flächen {g['dark_fraction'] * 100:.1f}%, helle Flächen {g['bright_fraction'] * 100:.1f}%.",
            f"Palette: {_hex_list(g['palette'], 6)}.",
            f"Raster {features['layout']['grid'][0]}x{features['layout']['grid'][1]} Luma: "
            + json.dumps(features["layout"]["luma_grid"]),
        ]
        for p in proposals:
            lines.append(f"Region {p['id']} ({p['kind']}): bbox={p['bbox']} basis={p['basis']}")
        if features.get("focus"):
            f = features["focus"]
            lines.append(
                f"Fokus-Crop: bbox={f['box']} Helligkeit {f['brightness']:.3f}, Kantendichte {f['edge_density']:.3f}, "
                f"Palette {_hex_list(f['palette'], 3)}"
            )
        # Always declare the semantic gap, even when the question does not ask
        # for it: the LLM must never fill it with an invented label.
        gaps = ["Objekterkennung", "OCR/Textlesung", "Szenen-/Caption-Semantik"]
        lines.append("NICHT VERFÜGBAR in diesem Build: " + ", ".join(gaps) + ".")
        if route.get("unmet_topics"):
            lines.append("Die Frage verlangt Objekterkennung; dafür ist kein Detektor-Modell ausgeführt.")
        if route.get("text_unavailable"):
            lines.append("Die Frage verlangt Textlesung; dafür ist kein OCR-Modell ausgeführt.")
        lines.append(f"Frage: {question}")
        lines.append("Antworte knapp auf Deutsch und zitiere mindestens einen Messwert.")
        return "\n".join(lines)

    def _evidence_answer(self, features: dict[str, Any], question: str, route: dict[str, Any]) -> str:
        g = features["global"]
        src = features["source"]
        answer = (
            f"Gemessen: {src['width']}×{src['height']} px, Helligkeit {g['brightness']:.2f}, "
            f"Kontrast {g['contrast']:.2f}, Kantendichte {g['edge_density'] * 100:.0f}%, "
            f"Palette {_hex_list(g['palette'])}."
        )
        if features.get("focus"):
            f = features["focus"]
            answer += f" Im Fokusbereich: Helligkeit {f['brightness']:.2f}, Kantendichte {f['edge_density'] * 100:.0f}%."
        if route.get("unmet_topics"):
            answer += " Objektnamen kann ich nicht messen, weil kein Detektor-Modell in diesem Build läuft."
        if route.get("text_unavailable"):
            answer += " Text kann ich nicht lesen, weil kein OCR-Modell in diesem Build läuft."
        return answer

    # -- public API --------------------------------------------------------
    def ask(
        self,
        image: str | Path | Any,
        question: str,
        tap: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        """Run the mesh and return a JSON-serialisable report."""
        started = self._clock()
        features, perceive_trace = self._perceive(image, tap)
        proposals, proposals_trace = self._propose(features)
        route, route_trace = self._route(question, features)
        caption, describe_trace = self._describe(features, route)
        evidence_prompt = self._evidence_prompt(features, proposals, route, question)

        t0 = self._clock()
        if self.llm is not None:
            try:
                answer = str(self.llm(evidence_prompt, question))
                answer_source = "llm"
                llm_reason = "on-device LLM callable"
                llm_status = "executed"
            except Exception as exc:  # noqa: BLE001 - surfaced, never hidden
                answer = self._evidence_answer(features, question, route)
                answer_source = "evidence_only"
                llm_reason = f"LLM callable failed: {type(exc).__name__}: {exc}"
                llm_status = "unavailable"
        else:
            answer = self._evidence_answer(features, question, route)
            answer_source = "evidence_only"
            llm_reason = "no LLM callable supplied"
            llm_status = "unavailable"
        reason_trace = {
            "stage": "reason",
            "backend": "llm" if answer_source == "llm" else "cpu",
            "status": llm_status,
            "reason": llm_reason,
            "ms": _now_ms(t0),
            "summary": f"answer_source={answer_source}",
        }

        t0 = self._clock()
        verification = AnswerVerifier(features, image=image if isinstance(image, (str, Path)) else None).verify(answer, question)
        verify_trace = {
            "stage": "verify",
            "backend": "cpu",
            "status": "executed",
            "reason": "independent rule-based checks against measured pixels",
            "ms": _now_ms(t0),
            "summary": verification["verdict"],
        }

        return {
            "schema": SCHEMA_VERSION,
            "question": question,
            "tap": list(tap) if tap else None,
            "measured": {
                "source": features["source"],
                "global": features["global"],
                "layout": features["layout"],
                "saliency": features["saliency"],
                "heuristics": features["heuristics"],
                "focus": features.get("focus"),
            },
            "proposals": proposals,
            "route": route,
            "caption": caption,
            "evidence_prompt": evidence_prompt,
            "answer": answer,
            "answer_source": answer_source,
            "verification": verification,
            "semantic_models": self._models_block(),
            "slots": [s.as_dict() for s in self.slots],
            "trace": [perceive_trace, proposals_trace, route_trace, describe_trace, reason_trace, verify_trace],
            "total_ms": _now_ms(started),
        }

    def to_json(self, report: dict[str, Any]) -> str:
        return json.dumps(report, ensure_ascii=False, sort_keys=True)


__all__ = ["ExpertSlot", "SCHEMA_VERSION", "SmallModelMesh"]
