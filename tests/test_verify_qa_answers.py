"""Tests for the independent on-device Q&A verifier (no device required)."""

from __future__ import annotations

import unittest

from tools.verify_qa_answers import verify


def _report(*items: dict) -> dict:
    return {
        "model": "qwen2.5_0.5b.exyllm",
        "passed": sum(1 for i in items if i.get("matched")),
        "total": len(items),
        "results": [
            {
                "index": n + 1,
                "question": it["q"],
                "expected_pattern": "x",
                "matched": it.get("matched", False),
                "reply": it["a"],
                "tokens_generated": 8,
            }
            for n, it in enumerate(items)
        ],
    }


class VerifyQaAnswersTest(unittest.TestCase):
    def test_all_correct_answers_pass(self) -> None:
        verdict = verify(
            _report(
                {"q": "Was ist die Hauptstadt von Frankreich?", "a": "Die Hauptstadt ist Paris.", "matched": True},
                {"q": "Was ist 12 mal 8?", "a": "12 mal 8 ergibt 96.", "matched": True},
                {"q": "Welcher Planet ist der rote Planet?", "a": "Mars wird der rote Planet genannt.", "matched": True},
                {"q": "Unterschied zwischen einer GPU und einer NPU?",
                 "a": "Eine GPU beschleunigt Grafik, waehrend eine NPU Neuronale Netze beschleunigt.", "matched": True},
            )
        )
        self.assertTrue(verdict["all_pass"], verdict)
        self.assertEqual(verdict["independent"]["passed"], 4)
        self.assertEqual(verdict["disagreements"], [])

    def test_wrong_capital_is_rejected_even_if_paris_appears(self) -> None:
        verdict = verify(
            _report(
                {"q": "Was ist die Hauptstadt von Frankreich?",
                 "a": "Paris ist gross, aber die Hauptstadt ist Lyon.", "matched": True},
            )
        )
        self.assertFalse(verdict["all_pass"])
        self.assertIn("Lyon", verdict["checks"][0]["independent_reason"])

    def test_wrong_product_is_rejected(self) -> None:
        verdict = verify(_report({"q": "Was ist 12 mal 8?", "a": "Das Ergebnis ist 108.", "matched": False}))
        self.assertFalse(verdict["all_pass"])
        self.assertIn("96 fehlt", verdict["checks"][0]["independent_reason"])

    def test_app_regex_and_independent_rubric_can_disagree(self) -> None:
        # App regex sees "96" inside "196" and marks it matched; the rubric must not.
        verdict = verify(_report({"q": "Was ist 12 mal 8?", "a": "Ich denke 196.", "matched": True}))
        self.assertFalse(verdict["all_pass"])
        self.assertEqual(verdict["disagreements"], [1])

    def test_special_tokens_fail(self) -> None:
        verdict = verify(
            _report({"q": "Was ist 12 mal 8?", "a": "96 <|im_end|>", "matched": True})
        )
        self.assertFalse(verdict["all_pass"])


if __name__ == "__main__":
    unittest.main()
