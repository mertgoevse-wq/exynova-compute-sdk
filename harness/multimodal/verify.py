"""Independent, conservative verification of multimodal answers.

The verifier never asks the model that produced the answer whether it was right.
It re-derives facts from the image and checks the answer against them:

* claims about content that was never measured (OCR, object labels, scene text)
* numeric/colour claims that contradict the measured palette or dimensions
* empty or non-committal answers
* determinism of the underlying perception pass

The overall verdict is conservative: any hard contradiction fails, and an
answer without a single measured anchor is only a warning, never a pass with
confidence.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from harness.multimodal.vision_features import analyze_image

_HEX_RE = re.compile(r"#[0-9a-fA-F]{6}\b")
_PERCENT_RE = re.compile(r"(\d{1,3}(?:[.,]\d+)?)\s*%")
_DIM_RE = re.compile(r"(\d{2,5})\s*[x×]\s*(\d{2,5})")

# Claims that require a model this build does not run.
_OCR_CLAIMS = (
    "der text lautet",
    "die überschrift",
    "steht geschrieben",
    "text says",
    "the text reads",
    "reads:",
    "beschriftung lautet",
    "schriftzug",
)
_OBJECT_CLAIMS = (
    "das bild zeigt einen",
    "das bild zeigt eine",
    "zu sehen ist ein",
    "zu sehen ist eine",
    "this is a photo of",
    "the image shows a",
    "das ist ein hund",
    "das ist eine katze",
    "erkennt man einen",
)
_SCENE_CLAIMS = (
    "am strand",
    "im wald",
    "auf einer straße",
    "im büro",
    "at the beach",
    "in the forest",
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower().replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss"))


def _contains_any(text: str, needles: Iterable[str]) -> str | None:
    for needle in needles:
        if needle in text:
            return needle
    return None


class AnswerVerifier:
    """Check an answer against measured image evidence.

    Parameters
    ----------
    features:
        Output of :func:`harness.multimodal.vision_features.analyze_image`.
    image:
        Optional image source; when provided, the perception pass is re-run to
        prove determinism rather than trusting the first measurement.
    """

    def __init__(self, features: dict[str, Any], image: Any | None = None) -> None:
        self.features = features
        self.image = image

    # -- individual checks -------------------------------------------------
    def check_non_empty(self, answer: str) -> dict[str, Any]:
        text = (answer or "").strip()
        ok = len(text) >= 12
        return {
            "check": "non_empty",
            "passed": ok,
            "detail": "answer is present" if ok else "answer is empty or too short to verify",
        }

    def check_measured_anchor(self, answer: str) -> dict[str, Any]:
        """The answer must cite at least one number/colour that we measured."""
        g = self.features.get("global", {})
        src = self.features.get("source", {})
        anchors: list[str] = []
        anchors.extend(p["hex"] for p in g.get("palette", [])[:4])
        if src:
            anchors.append(f"{src.get('width')}")
            anchors.append(f"{src.get('height')}")
        anchors.extend([f"{round(float(g.get('brightness', 0.0)) * 100):d}%", f"{round(float(g.get('edge_density', 0.0)) * 100):d}%"])
        lowered = _norm(answer)
        found = [a for a in anchors if a and a.lower() in lowered]
        return {
            "check": "measured_anchor",
            "passed": bool(found),
            "detail": f"anchors={found[:6]}" if found else "no measured value appears in the answer",
        }

    def check_unsupported_claims(self, answer: str) -> dict[str, Any]:
        text = _norm(answer)
        hits: list[str] = []
        if not self.features.get("models", {}).get("ocr_executed", False):
            marker = _contains_any(text, _OCR_CLAIMS)
            if marker:
                hits.append(f"ocr_claim:{marker}")
            # A quoted string is almost always presented as read text.
            if re.search(r"[\"„“][^\"„“]{3,}[\"”“]", answer or ""):
                hits.append("quoted_text_without_ocr")
        if not self.features.get("models", {}).get("detector_executed", False):
            marker = _contains_any(text, _OBJECT_CLAIMS) or _contains_any(text, _SCENE_CLAIMS)
            if marker:
                hits.append(f"object_claim:{marker}")
        ok = not hits
        return {
            "check": "supported_claims",
            "passed": ok,
            "detail": "no unsupported semantic claims" if ok else "; ".join(hits),
        }

    def check_numbers(self, answer: str) -> dict[str, Any]:
        g = self.features.get("global", {})
        src = self.features.get("source", {})
        palette = {p["hex"].lower(): float(p["share"]) for p in g.get("palette", [])}
        focus = self.features.get("focus") or {}
        if focus.get("palette"):
            for p in focus["palette"]:
                palette.setdefault(p["hex"].lower(), float(p["share"]))

        problems: list[str] = []
        for hexval in _HEX_RE.findall(answer or ""):
            if hexval.lower() not in palette:
                problems.append(f"colour {hexval} not in measured palette")

        for raw in _PERCENT_RE.findall(answer or ""):
            try:
                value = float(raw.replace(",", ".")) / 100.0
            except ValueError:
                continue
            if value > 1.0:
                continue
            # Accept percentages that match a palette share or a headline metric
            # within 6 points; reject clearly invented ones.
            candidates = list(palette.values()) + [
                float(g.get("brightness", 0.0)),
                float(g.get("edge_density", 0.0)),
                float(g.get("dark_fraction", 0.0)),
                float(g.get("colorfulness", 0.0)),
            ]
            if not any(abs(value - c) <= 0.06 for c in candidates):
                problems.append(f"{raw}% matches no measured share")

        for w_raw, h_raw in _DIM_RE.findall(answer or ""):
            w, h = int(w_raw), int(h_raw)
            actual = (int(src.get("width", 0)), int(src.get("height", 0)))
            if actual[0] and (w, h) not in (actual, (actual[1], actual[0])):
                problems.append(f"{w}x{h} contradicts measured {actual[0]}x{actual[1]}")

        ok = not problems
        return {
            "check": "numeric_consistency",
            "passed": ok,
            "detail": "numbers consistent with measurements" if ok else "; ".join(problems[:4]),
        }

    def check_determinism(self, answer: str) -> dict[str, Any]:
        if self.image is None:
            return {
                "check": "determinism",
                "passed": True,
                "detail": "skipped (no image handle supplied)",
            }
        again = analyze_image(self.image, tap=tuple(self.features["focus"]["tap"]) if self.features.get("focus") else None)
        fp_a = self.features.get("source", {}).get("fingerprint_sha256")
        fp_b = again.get("source", {}).get("fingerprint_sha256")
        same = fp_a == fp_b and again.get("global") == self.features.get("global")
        return {
            "check": "determinism",
            "passed": bool(same),
            "detail": "perception reproducible" if same else "perception differs between runs",
        }

    # -- aggregate ---------------------------------------------------------
    def verify(self, answer: str, question: str = "") -> dict[str, Any]:
        checks = [
            self.check_non_empty(answer),
            self.check_measured_anchor(answer),
            self.check_unsupported_claims(answer),
            self.check_numbers(answer),
            self.check_determinism(answer),
        ]
        failed = [c for c in checks if not c["passed"]]
        hard_fail = [c for c in failed if c["check"] in {"non_empty", "supported_claims", "numeric_consistency"}]
        if hard_fail:
            verdict = "fail"
        elif failed:
            verdict = "warn"
        else:
            verdict = "pass"
        return {
            "schema": "exynova.vision.verification/1",
            "question": question,
            "verdict": verdict,
            "checks": checks,
            "failed_checks": [c["check"] for c in failed],
            "note": "Conservative rule-based verification against measured pixels; not a semantic judge.",
        }


__all__ = ["AnswerVerifier"]
