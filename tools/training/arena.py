"""Deterministic A/B Model Arena with real wall-clock timing and rubric accuracy."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


@dataclass
class ArenaCase:
    """Single deterministic evaluation prompt and rubric."""

    case_id: str
    prompt: str
    expected_substrings: tuple[str, ...] | list[str] = ()
    expected_exact: str | None = None
    forbidden_substrings: tuple[str, ...] | list[str] = ()
    case_sensitive: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ArenaCandidate:
    """Named callable candidate evaluated in the Arena."""

    name: str
    fn: Callable[[str], Any]
    model_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _coerce_output_text(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        for key in ("text", "output", "response", "content"):
            if key in raw and raw[key] is not None:
                return str(raw[key])
    return "" if raw is None else str(raw)


def _score_case(case: ArenaCase, output_text: str, error: str | None) -> dict[str, Any]:
    if error is not None:
        sub_total = len(case.expected_substrings)
        return {
            "accuracy": 0.0,
            "exact_match": False if case.expected_exact is not None else None,
            "substring_hits": 0,
            "substring_total": sub_total,
            "forbidden_hit": False,
            "passed": False,
        }

    haystack = output_text if case.case_sensitive else output_text.lower()

    forbidden_hit = False
    for bad in case.forbidden_substrings:
        needle = bad if case.case_sensitive else bad.lower()
        if needle and needle in haystack:
            forbidden_hit = True
            break

    exact_match: bool | None = None
    if case.expected_exact is not None:
        exp = case.expected_exact if case.case_sensitive else case.expected_exact.lower()
        exact_match = haystack.strip() == exp.strip()

    sub_list = list(case.expected_substrings)
    sub_total = len(sub_list)
    sub_hits = 0
    for sub in sub_list:
        needle = sub if case.case_sensitive else sub.lower()
        if needle in haystack:
            sub_hits += 1

    if forbidden_hit:
        accuracy: float | None = 0.0
    elif exact_match is not None and sub_total > 0:
        accuracy = 0.5 * (1.0 if exact_match else 0.0) + 0.5 * (sub_hits / sub_total)
    elif exact_match is not None:
        accuracy = 1.0 if exact_match else 0.0
    elif sub_total > 0:
        accuracy = sub_hits / sub_total
    else:
        accuracy = None

    passed = (
        not forbidden_hit
        and (exact_match if exact_match is not None else True)
        and (sub_hits == sub_total)
    )
    if exact_match is None and sub_total == 0:
        passed = bool(output_text.strip()) and not forbidden_hit

    return {
        "accuracy": round(accuracy, 6) if accuracy is not None else None,
        "exact_match": exact_match,
        "substring_hits": sub_hits,
        "substring_total": sub_total,
        "forbidden_hit": forbidden_hit,
        "passed": passed,
    }


def _compare_pair(eval_a: dict[str, Any], eval_b: dict[str, Any]) -> int:
    """Return 1 if A beats B, -1 if B beats A, 0 if honest tie."""
    acc_a = eval_a["accuracy"]
    acc_b = eval_b["accuracy"]
    if acc_a is not None and acc_b is not None:
        if acc_a > acc_b:
            return 1
        if acc_b > acc_a:
            return -1
    if eval_a["passed"] != eval_b["passed"]:
        return 1 if eval_a["passed"] else -1
    return 0


def run_arena(
    cases: Sequence[ArenaCase],
    candidates: Sequence[ArenaCandidate],
) -> dict[str, Any]:
    """Run deterministic A/B evaluation across cases and candidates using real wall-clock timings."""
    if not candidates:
        raise ValueError("run_arena requires at least one ArenaCandidate")
    names = [c.name for c in candidates]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate ArenaCandidate names: {names}")

    per_candidate_acc: dict[str, list[float]] = {c.name: [] for c in candidates}
    per_candidate_exact: dict[str, list[bool]] = {c.name: [] for c in candidates}
    per_candidate_lat: dict[str, list[float]] = {c.name: [] for c in candidates}
    per_candidate_chars: dict[str, list[int]] = {c.name: [] for c in candidates}
    per_candidate_tokens: dict[str, list[int]] = {c.name: [] for c in candidates}
    per_candidate_passed: dict[str, int] = {c.name: 0 for c in candidates}
    per_candidate_errors: dict[str, int] = {c.name: 0 for c in candidates}
    wins: dict[str, int] = {c.name: 0 for c in candidates}
    losses: dict[str, int] = {c.name: 0 for c in candidates}
    ties: dict[str, int] = {c.name: 0 for c in candidates}

    case_results: list[dict[str, Any]] = []

    for case in cases:
        evals: dict[str, dict[str, Any]] = {}
        for cand in candidates:
            error_msg: str | None = None
            output_text = ""
            t0 = time.perf_counter_ns()
            try:
                raw_out = cand.fn(case.prompt)
                output_text = _coerce_output_text(raw_out)
            except Exception as exc:  # noqa: BLE001
                error_msg = f"{type(exc).__name__}: {exc}"
            t1 = time.perf_counter_ns()

            latency_ms = round((t1 - t0) / 1_000_000.0, 4)
            char_count = len(output_text)
            token_count = len(output_text.split())
            rubric = _score_case(case, output_text, error_msg)

            eval_entry = {
                "output": output_text,
                "latency_ms": latency_ms,
                "char_count": char_count,
                "token_count": token_count,
                "error": error_msg,
                **rubric,
            }
            evals[cand.name] = eval_entry

            per_candidate_lat[cand.name].append(latency_ms)
            per_candidate_chars[cand.name].append(char_count)
            per_candidate_tokens[cand.name].append(token_count)
            if rubric["accuracy"] is not None:
                per_candidate_acc[cand.name].append(float(rubric["accuracy"]))
            if rubric["exact_match"] is not None:
                per_candidate_exact[cand.name].append(bool(rubric["exact_match"]))
            if rubric["passed"]:
                per_candidate_passed[cand.name] += 1
            if error_msg is not None:
                per_candidate_errors[cand.name] += 1

        # Pairwise win/loss/tie updates
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                na = candidates[i].name
                nb = candidates[j].name
                cmp_res = _compare_pair(evals[na], evals[nb])
                if cmp_res > 0:
                    wins[na] += 1
                    losses[nb] += 1
                elif cmp_res < 0:
                    wins[nb] += 1
                    losses[na] += 1
                else:
                    ties[na] += 1
                    ties[nb] += 1

        case_winner: str | None = None
        if len(candidates) == 2:
            na, nb = candidates[0].name, candidates[1].name
            cmp_ab = _compare_pair(evals[na], evals[nb])
            case_winner = na if cmp_ab > 0 else (nb if cmp_ab < 0 else "tie")

        case_results.append(
            {
                "case_id": case.case_id,
                "prompt": case.prompt,
                "winner": case_winner,
                "evaluations": evals,
            }
        )

    case_count = len(cases)
    candidate_summaries: list[dict[str, Any]] = []
    for cand in candidates:
        n = cand.name
        lats = per_candidate_lat[n]
        accs = per_candidate_acc[n]
        exacts = per_candidate_exact[n]
        chars = per_candidate_chars[n]
        toks = per_candidate_tokens[n]
        candidate_summaries.append(
            {
                "name": n,
                "model_id": cand.model_id,
                "cases_run": case_count,
                "passed_count": per_candidate_passed[n],
                "pass_rate": round(per_candidate_passed[n] / case_count, 6) if case_count else 0.0,
                "mean_accuracy": round(sum(accs) / len(accs), 6) if accs else None,
                "exact_match_rate": round(sum(1 for e in exacts if e) / len(exacts), 6) if exacts else None,
                "total_latency_ms": round(sum(lats), 4),
                "mean_latency_ms": round(sum(lats) / len(lats), 4) if lats else 0.0,
                "min_latency_ms": round(min(lats), 4) if lats else 0.0,
                "max_latency_ms": round(max(lats), 4) if lats else 0.0,
                "total_chars": sum(chars),
                "mean_chars": round(sum(chars) / len(chars), 2) if chars else 0.0,
                "total_tokens": sum(toks),
                "mean_tokens": round(sum(toks) / len(toks), 2) if toks else 0.0,
                "wins": wins[n],
                "losses": losses[n],
                "ties": ties[n],
                "error_count": per_candidate_errors[n],
            }
        )

    ab_summary: dict[str, Any] | None = None
    if len(candidates) == 2:
        a_sum, b_sum = candidate_summaries[0], candidate_summaries[1]
        if a_sum["wins"] > b_sum["wins"]:
            overall_winner = a_sum["name"]
        elif b_sum["wins"] > a_sum["wins"]:
            overall_winner = b_sum["name"]
        else:
            overall_winner = "tie"
        ab_summary = {
            "candidate_a": a_sum["name"],
            "candidate_b": b_sum["name"],
            "a_wins": a_sum["wins"],
            "b_wins": b_sum["wins"],
            "ties": a_sum["ties"],
            "winner": overall_winner,
            "mean_latency_delta_ms": round(a_sum["mean_latency_ms"] - b_sum["mean_latency_ms"], 4),
        }

    return {
        "schema_version": "1.0.0",
        "case_count": case_count,
        "candidate_count": len(candidates),
        "candidates": candidate_summaries,
        "ab_summary": ab_summary,
        "results": case_results,
    }


def format_arena_markdown(report: dict[str, Any]) -> str:
    """Format an Arena report dictionary as honest GitHub-flavored Markdown."""
    lines: list[str] = [
        "# ExyNova Model Arena Report",
        "",
        f"- Cases evaluated: **{report.get('case_count', 0)}**",
        f"- Candidates: **{report.get('candidate_count', 0)}**",
        "",
        "## Candidate Summary",
        "",
        "| Candidate | Pass Rate | Mean Accuracy | Mean Latency (ms) | Mean Chars | Mean Tokens | W / L / T |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in report.get("candidates", []):
        acc_str = f"{c['mean_accuracy']:.3f}" if c.get("mean_accuracy") is not None else "n/a"
        lines.append(
            f"| {c['name']} | {c['passed_count']}/{c['cases_run']} ({c['pass_rate']:.1%}) | "
            f"{acc_str} | {c['mean_latency_ms']:.3f} | {c['mean_chars']:.1f} | "
            f"{c['mean_tokens']:.1f} | {c['wins']} / {c['losses']} / {c['ties']} |"
        )

    ab = report.get("ab_summary")
    if isinstance(ab, dict):
        lines.extend(
            [
                "",
                "## A/B Head-to-Head",
                "",
                f"- **{ab['candidate_a']}** vs **{ab['candidate_b']}**",
                f"- Result: **{ab['a_wins']}** wins ({ab['candidate_a']}), "
                f"**{ab['b_wins']}** wins ({ab['candidate_b']}), **{ab['ties']}** ties",
                f"- Overall winner: **{ab['winner']}**",
                f"- Mean latency delta (`A - B`): `{ab['mean_latency_delta_ms']:+.3f} ms`",
            ]
        )

    results = report.get("results", [])
    if results:
        lines.extend(["", "## Per-Case Breakdown", ""])
        cand_names = [c["name"] for c in report.get("candidates", [])]
        header = "| Case ID | Winner | " + " | ".join(cand_names) + " |"
        sep = "|---|---|" + "|".join(["---"] * len(cand_names)) + "|"
        lines.extend([header, sep])
        for r in results:
            evals = r.get("evaluations", {})
            cells: list[str] = []
            for name in cand_names:
                ev = evals.get(name, {})
                status = "PASS" if ev.get("passed") else "FAIL"
                acc = ev.get("accuracy")
                acc_s = f"{acc:.2f}" if acc is not None else "n/a"
                cells.append(f"{status} (acc={acc_s}, {ev.get('latency_ms', 0.0):.2f} ms)")
            lines.append(f"| {r['case_id']} | {r.get('winner') or 'n/a'} | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"
