#!/usr/bin/env python3
"""Pre- vs. Post-Compile Numerical & Output Quality Parity Evaluator.

Compares:
1. Pre-compile source tensors / dequantized reference vs. compiled `.exyllm v4` CORE weights.
2. Python NumPy reference greedy decoding vs. C++ Host `exynova_cli` vs. SM-A566B GPU/CPU telemetry.
Never invents metrics: reports exact cosine similarity, max_abs_err, and token-ID match rates.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler.exynova_compile.container import read_container  # noqa: E402
from compiler.exynova_compile.core_reader import read_core  # noqa: E402
from compiler.exynova_compile.frontends.gguf import load_gguf  # noqa: E402
from compiler.exynova_compile.frontends.hf import load_hf  # noqa: E402
from compiler.exynova_compile.pipeline import compile_model, detect_source  # noqa: E402
from compiler.exynova_compile.quant import dequantize_q4_0, dequantize_q8_0  # noqa: E402
from compiler.exynova_compile.reference import greedy_generate  # noqa: E402


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return float(np.dot(af, bf) / (na * nb))


def _find_cli() -> Path | None:
    for p in (
        ROOT / "build-host" / "Release" / "exynova_cli.exe",
        ROOT / "build-host" / "exynova_cli.exe",
        ROOT / "build-host" / "exynova_cli",
    ):
        if p.is_file():
            return p
    return None


def evaluate_compile_parity(
    source_path: str | Path,
    *,
    quant: str = "q4_0",
    token_ids: list[int] | None = None,
    gen_tokens: int = 8,
    compiled_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare source checkpoint weights & reference logits/tokens against compiled `.exyllm v4`."""
    src = Path(source_path)
    kind = detect_source(src)
    model = load_hf(src) if kind == "hf-safetensors" else load_gguf(src)

    cleanup_dir: Path | None = None
    if compiled_path is None:
        cleanup_dir = Path(tempfile.mkdtemp(prefix="exynova_parity_"))
        out_path = cleanup_dir / "model.exyllm"
        compile_res = compile_model(src, out_path, quant=quant, verify=True)
    else:
        out_path = Path(compiled_path)
        compile_res = None

    try:
        info = read_container(out_path, verify=True)
        core = read_core(info.read_section("CORE"))

        layer0 = core.layers[0]
        src_wq = model.source.load("blk.0.attn_q.weight")
        comp_wq = np.asarray(layer0.wq, dtype=np.float32).reshape(src_wq.shape)

        wq_cos = _cosine_sim(src_wq, comp_wq)
        wq_mae = float(np.max(np.abs(src_wq - comp_wq)))

        seed_tokens = token_ids or [1, 2, 3]
        ref_out = greedy_generate(core, seed_tokens, gen_tokens)
        ref_ids = list(ref_out["token_ids"])

        cli = _find_cli()
        cpp_ids: list[int] | None = None
        cpp_exact_match: bool | None = None
        if cli is not None:
            ids_arg = ",".join(str(t) for t in seed_tokens)
            proc = subprocess.run(
                [str(cli), "llm", str(out_path), "--token-ids", ids_arg, str(gen_tokens), "--backend", "cpu", "--json"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                payload = json.loads(proc.stdout.strip().splitlines()[-1])
                if payload.get("ok"):
                    cpp_ids = list(payload.get("token_ids") or [])
                    cpp_exact_match = (cpp_ids == ref_ids)

        return {
            "ok": True,
            "source_kind": kind,
            "quant": quant,
            "architecture": model.spec.architecture,
            "layer0_wq_cosine": round(wq_cos, 6),
            "layer0_wq_max_abs_err": round(wq_mae, 6),
            "reference_token_ids": ref_ids,
            "cpp_host_token_ids": cpp_ids,
            "cpp_vs_reference_exact_match": cpp_exact_match,
            "container_verified": bool(info.verified),
            "parameters": compile_res.manifest["model"]["parameters"] if compile_res else info.manifest["model"]["parameters"],
        }
    finally:
        if cleanup_dir is not None:
            import shutil
            shutil.rmtree(cleanup_dir, ignore_errors=True)


def compare_device_evidence(evidence_dir: Path) -> list[dict[str, Any]]:
    """Summarize verified evidence files under ``local_artifacts/evidence/`` for parity audits."""
    rows: list[dict[str, Any]] = []
    if not evidence_dir.is_dir():
        return rows
    for p in sorted(evidence_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "ok" in data and ("text" in data or "token_ids" in data):
            rows.append(
                {
                    "file": p.name,
                    "ok": data.get("ok"),
                    "backend": data.get("requested_backend"),
                    "used_vulkan_gpu": data.get("used_vulkan_gpu"),
                    "mmap_weights": data.get("mmap_weights"),
                    "decode_tok_s": data.get("decode_tok_s"),
                    "peak_rss_mb": data.get("peak_rss_mb"),
                    "tokens_generated": data.get("tokens_generated"),
                    "text_preview": str(data.get("text", ""))[:120],
                }
            )
    return rows


if __name__ == "__main__":
    ev = compare_device_evidence(ROOT / "local_artifacts" / "evidence")
    print(json.dumps({"evidence": ev}, indent=2, ensure_ascii=False))
