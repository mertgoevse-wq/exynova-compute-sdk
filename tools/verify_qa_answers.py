#!/usr/bin/env python3
"""Independently verify the answers produced by the on-device Q&A run.

The Android app writes ``qa_eval_latest.json`` with its own regex scorecard.
This tool does not trust that scorecard: it re-reads every reply and applies a
stricter, hand-written rubric per question, including contradiction checks
(e.g. an answer that says "Lyon is the capital of France" must fail even though
the string "Paris" may appear elsewhere).

Usage::

    python tools/verify_qa_answers.py local_artifacts/evidence/qa_eval_latest.json
    python tools/verify_qa_answers.py --json report.json qa_eval_latest.json

Exit code 0 only when every answer passes the independent rubric.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

SPECIAL_TOKENS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "</s>", "<s>")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _ints(text: str) -> list[int]:
    # A trailing sentence period ("96.") is not a decimal point; only a digit after
    # the number disqualifies the match.
    return [int(m) for m in re.findall(r"(?<![\d.])-?\d{1,6}(?!\d)", text or "")]


def _has(reply: str, *words: str) -> bool:
    n = _norm(reply)
    return any(w.lower() in n for w in words)


def check_capital_france(reply: str) -> tuple[bool, str]:
    n = _norm(reply)
    if "paris" not in n:
        return False, "Paris fehlt in der Antwort"
    wrong = [c for c in ("lyon", "marseille", "nice", "toulouse") if re.search(rf"\b{c}\b", n)]
    # A wrong city is only fatal when it is presented as the capital.
    for city in wrong:
        if re.search(rf"\b{city}\b[^.]*\b(hauptstadt|capital)\b", n) or re.search(
            rf"\b(hauptstadt|capital)\b[^.]*\b{city}\b", n
        ):
            return False, f"widerspruechliche Hauptstadt genannt: {city.capitalize()}"
    return True, "Paris genannt, kein Widerspruch"


def check_multiplication(reply: str) -> tuple[bool, str]:
    nums = _ints(reply)
    if 96 not in nums:
        return False, f"96 fehlt (Zahlen: {nums[:8]})"
    # 12*8 is 96; any other product of 12 and 8 would be a contradiction.
    wrong = [n for n in nums if n in (84, 86, 98, 108, 128)]
    if wrong:
        return False, f"falsches Produkt behauptet: {wrong[0]}"
    return True, "96 korrekt, kein falsches Produkt"


def check_red_planet(reply: str) -> tuple[bool, str]:
    n = _norm(reply)
    if "mars" not in n:
        return False, "Mars fehlt in der Antwort"
    for planet in ("jupiter", "venus", "saturn", "merkur"):
        if re.search(rf"\b{planet}\b[^.]*\b(rote|red)\b", n) or re.search(
            rf"\b(rote|red)\b[^.]*\b{planet}\b", n
        ):
            return False, f"falscher roter Planet: {planet}"
    return True, "Mars genannt, kein Widerspruch"


def check_gpu_vs_npu(reply: str) -> tuple[bool, str]:
    n = _norm(reply)
    gpu = _has(n, "gpu", "grafik", "grafikprozessor", "graphics")
    npu = _has(n, "npu", "neural", "ki-prozessor", "ki beschleuniger", "ki-beschleuniger")
    contrast = _has(n, "während", "waehrend", "vs", "im gegensatz", "hingegen", "anders", "jedoch", "but ", "while")
    if not gpu or not npu:
        return False, f"GPU-Bezug={gpu}, NPU-Bezug={npu}"
    if not contrast:
        return False, "kein Unterschied formuliert"
    return True, "beide Einheiten genannt und abgegrenzt"


RUBRIC: dict[str, Callable[[str], tuple[bool, str]]] = {
    "frankreich": check_capital_france,
    "12 mal 8": check_multiplication,
    "planet": check_red_planet,
    "gpu und einer npu": check_gpu_vs_npu,
}


def pick_check(question: str) -> Callable[[str], tuple[bool, str]]:
    q = _norm(question)
    for key, fn in RUBRIC.items():
        if key in q:
            return fn
    return lambda reply: (False, "keine unabhaengige Rubrik fuer diese Frage")


def verify(report: dict[str, Any]) -> dict[str, Any]:
    results = report.get("results") or []
    checks: list[dict[str, Any]] = []
    for item in results:
        question = str(item.get("question", ""))
        reply = str(item.get("reply", ""))
        ok, reason = pick_check(question)(reply)
        clean = not any(tok in reply for tok in SPECIAL_TOKENS)
        if not clean:
            ok, reason = False, "Antwort enthaelt ungefilterte Spezial-Tokens"
        checks.append(
            {
                "index": item.get("index"),
                "question": question,
                "reply": reply,
                "app_matched": bool(item.get("matched", False)),
                "independent_pass": bool(ok),
                "independent_reason": reason,
                "tokens": item.get("tokens_generated", 0),
            }
        )
    passed = sum(1 for c in checks if c["independent_pass"])
    total = len(checks)
    return {
        "schema": "exynova.qa.independent.v1",
        "model": report.get("model", ""),
        "app_reported": {"passed": report.get("passed"), "total": report.get("total")},
        "independent": {"passed": passed, "total": total},
        "disagreements": [
            c["index"]
            for c in checks
            if c["app_matched"] != c["independent_pass"]
        ],
        "checks": checks,
        "all_pass": total > 0 and passed == total,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Independent rubric check for on-device Q&A answers")
    ap.add_argument("report", type=Path, help="qa_eval_latest.json pulled from the A56")
    ap.add_argument("--json", type=Path, default=None, help="write the verdict JSON here")
    args = ap.parse_args(argv)

    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FEHLER: {args.report} nicht lesbar: {exc}", file=sys.stderr)
        return 2

    verdict = verify(report)
    print(f"Modell: {verdict['model'] or '(unbekannt)'}")
    print(
        f"App-Scorecard: {verdict['app_reported']['passed']}/{verdict['app_reported']['total']} | "
        f"unabhaengig: {verdict['independent']['passed']}/{verdict['independent']['total']}"
    )
    for c in verdict["checks"]:
        mark = "PASS" if c["independent_pass"] else "FAIL"
        print(f"  [{mark}] #{c['index']} {c['independent_reason']}")
        print(f"         Q: {c['question']}")
        print(f"         A: {c['reply'][:300]}")
    if verdict["disagreements"]:
        print(f"Abweichungen zur App-Wertung: {verdict['disagreements']}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON: {args.json}")

    print("ERGEBNIS:", "ALLE UNABHAENGIG BESTAETIGT" if verdict["all_pass"] else "NICHT BESTAETIGT")
    return 0 if verdict["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
