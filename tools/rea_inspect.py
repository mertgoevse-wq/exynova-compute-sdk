#!/usr/bin/env python3
"""ExyNova REA ('Reverse Engineer Anything') Structural Model & Container Inspector.

Zero-GPL, pure-Python read-only structural analyzer for user-owned artifacts:
  - ``.exyllm`` v4 / v3 single-file packages (manifest, sections, PLAN, CORE config)
  - ``.gguf`` v2/v3 checkpoints & numbered shard families (KV metadata, tensor roles, dtypes)
  - ``.safetensors`` directories or files (header shape/dtype inventory, parameter count)
  - ``.nnc`` Samsung ENN FlatBuffer containers (delegates safely to ``tools/nnc_inspect.py``)

Produces reproducible JSON and clean Markdown analysis reports without executing untrusted binaries.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler.exynova_compile.container import read_container  # noqa: E402
from compiler.exynova_compile.core_reader import read_core_config  # noqa: E402
from compiler.exynova_compile.frontends.gguf import _shard_paths  # noqa: E402
from inference.gguf.gguf_parser import parse_gguf_file  # noqa: E402
from tools import nnc_inspect  # noqa: E402

_GGML_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    6: "Q5_0",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    30: "BF16",
}


def _classify_tensor_role(name: str) -> str:
    low = name.lower()
    if "embed" in low:
        return "embedding"
    if "lm_head" in low or low == "output.weight":
        return "lm_head"
    if "norm" in low:
        return "norm"
    if any(k in low for k in ("q_proj", "k_proj", "v_proj", "o_proj", "attn_q", "attn_k", "attn_v", "attn_output")):
        return "attention"
    if any(k in low for k in ("gate_proj", "up_proj", "down_proj", "ffn_gate", "ffn_up", "ffn_down", "mlp")):
        return "ffn"
    if "bias" in low:
        return "bias"
    return "other"


def _inspect_safetensors_file(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
        if hdr_len > 64 * 1024 * 1024:
            raise ValueError(f"{path}: unreasonable safetensors header length {hdr_len}")
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    dtypes: Counter[str] = Counter()
    roles: Counter[str] = Counter()
    total_params = 0
    tensors: list[dict[str, Any]] = []
    for name, info in header.items():
        if name == "__metadata__" or not isinstance(info, dict):
            continue
        shape = list(info.get("shape") or [])
        dtype = str(info.get("dtype") or "UNKNOWN")
        elems = 1
        for d in shape:
            elems *= int(d)
        total_params += elems
        dtypes[dtype] += 1
        roles[_classify_tensor_role(name)] += 1
        tensors.append({"name": name, "dtype": dtype, "shape": shape, "elements": elems})
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "tensor_count": len(tensors),
        "total_elements": total_params,
        "dtypes": dict(dtypes),
        "roles": dict(roles),
        "sample_tensors": tensors[:16],
    }


def inspect_artifact(target: str | Path, *, verify: bool = False) -> dict[str, Any]:
    """Inspect a GGUF, SafeTensors, .exyllm v3/v4, or Samsung .nnc artifact."""
    path = Path(target)
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {path}")

    if path.is_dir():
        st_files = sorted(path.glob("*.safetensors"))
        if st_files:
            shards = [_inspect_safetensors_file(sf) for sf in st_files]
            cfg = None
            cfg_path = path / "config.json"
            if cfg_path.is_file():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            return {
                "format": "safetensors_dir",
                "name": path.name,
                "shard_count": len(shards),
                "total_bytes": sum(s["bytes"] for s in shards),
                "total_elements": sum(s["total_elements"] for s in shards),
                "has_tokenizer_json": (path / "tokenizer.json").is_file(),
                "config_summary": {
                    k: cfg.get(k)
                    for k in ("model_type", "architectures", "hidden_size", "num_hidden_layers", "vocab_size")
                    if cfg and k in cfg
                },
                "shards": shards,
            }
        gguf_splits = sorted(path.glob("*-of-*.gguf"))
        if gguf_splits:
            path = gguf_splits[0]
        else:
            raise ValueError(f"Unsupported directory artifact: {path}")

    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        rep = _inspect_safetensors_file(path)
        rep["format"] = "safetensors"
        return rep

    if suffix == ".gguf":
        shards = _shard_paths(path)
        dtypes: Counter[str] = Counter()
        roles: Counter[str] = Counter()
        sample_tensors: list[dict[str, Any]] = []
        first_meta = None
        total_tensors = 0
        total_bytes = 0
        for sp in shards:
            total_bytes += sp.stat().st_size
            meta = parse_gguf_file(sp)
            if first_meta is None:
                first_meta = meta
            total_tensors += meta.tensor_count
            for t in meta.tensors:
                dtypes[_GGML_TYPE_NAMES.get(t.ggml_type, f"type_{t.ggml_type}")] += 1
                roles[_classify_tensor_role(t.name)] += 1
                if len(sample_tensors) < 16:
                    sample_tensors.append(
                        {
                            "name": t.name,
                            "dims": list(t.dimensions),
                            "dtype": _GGML_TYPE_NAMES.get(t.ggml_type, f"type_{t.ggml_type}"),
                            "shard": sp.name,
                        }
                    )
        assert first_meta is not None
        return {
            "format": "gguf",
            "name": path.name,
            "gguf_version": first_meta.version,
            "shards": [sp.name for sp in shards],
            "total_bytes": total_bytes,
            "architecture": first_meta.architecture,
            "context_length": first_meta.context_length,
            "block_count": first_meta.block_count,
            "embedding_length": first_meta.embedding_length,
            "tensor_count": total_tensors,
            "dtypes": dict(dtypes),
            "roles": dict(roles),
            "sample_tensors": sample_tensors,
        }

    if suffix == ".exyllm":
        with path.open("rb") as f:
            head = f.read(128)
        if head[:4] != b"ELLM":
            raise ValueError(f"{path}: bad magic (expected ELLM)")
        ver = struct.unpack_from("<I", head, 4)[0]
        if ver == 4:
            info = read_container(path, verify=verify)
            return {
                "format": "exyllm-v4",
                "name": path.name,
                "bytes": info.file_size,
                "verified": info.verified if verify else None,
                "problems": info.problems,
                "sections": [{"name": s.name, "offset": s.offset, "bytes": s.length, "crc32": f"{s.crc32:08x}"} for s in info.sections],
                "model": info.manifest.get("model", {}),
                "quant": info.manifest.get("quant", {}),
                "tokenizer": info.manifest.get("tokenizer", {}),
                "plan_summary": info.manifest.get("plan", {}).get("summary"),
                "npu": info.manifest.get("plan", {}).get("npu"),
            }
        cfg = read_core_config(head)
        return {
            "format": f"exyllm-v{cfg.version}",
            "name": path.name,
            "bytes": path.stat().st_size,
            "config": cfg.__dict__ if hasattr(cfg, "__dict__") else repr(cfg),
        }

    if suffix in (".nnc", ".bin"):
        rep = nnc_inspect.parse_nnc(path)
        rep["format"] = "samsung_ennc"
        rep["name"] = path.name
        rep["bytes"] = path.stat().st_size
        return rep

    raise ValueError(f"Unsupported artifact extension: {path.suffix!r}")


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render a deterministic Markdown inspection summary from ``inspect_artifact`` output."""
    lines = [
        f"# ExyNova REA Inspection Report — `{report.get('name') or report.get('file')}`",
        "",
        f"- **Format:** `{report.get('format')}`",
    ]
    if "total_bytes" in report or "bytes" in report:
        b = int(report.get("total_bytes", report.get("bytes", 0)))
        lines.append(f"- **Size:** {b:,} bytes ({b / (1024 * 1024):.2f} MiB)")
    for key in ("architecture", "gguf_version", "tensor_count", "block_count", "embedding_length", "context_length"):
        if report.get(key) is not None:
            lines.append(f"- **{key}:** `{report[key]}`")
    if report.get("dtypes"):
        lines.append(f"- **DTypes:** `{json.dumps(report['dtypes'])}`")
    if report.get("roles"):
        lines.append(f"- **Tensor Roles:** `{json.dumps(report['roles'])}`")
    if report.get("sections"):
        lines.extend(["", "## Container Sections", ""])
        for sec in report["sections"]:
            lines.append(f"- `{sec['name']}`: {sec['bytes']:,} bytes (offset `{sec['offset']}`, crc32 `{sec['crc32']}`)")
    if report.get("npu"):
        lines.extend(["", "## NPU Placement", "", f"```json\n{json.dumps(report['npu'], indent=2)}\n```"])
    return "\n".join(lines) + "\n"


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ExyNova REA structural inspector")
    parser.add_argument("path", help="Model/container file or directory (.exyllm, .gguf, .safetensors, .nnc)")
    parser.add_argument("--verify", action="store_true", help="Run full container digest check on .exyllm v4")
    parser.add_argument("--markdown", action="store_true", help="Output Markdown summary instead of JSON")
    args = parser.parse_args(argv)
    rep = inspect_artifact(args.path, verify=args.verify)
    if args.markdown:
        print(format_markdown_report(rep))
    else:
        print(json.dumps(rep, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
