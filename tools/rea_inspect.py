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
    raw_meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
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
        "name": path.name,
        "bytes": path.stat().st_size,
        "tensor_count": len(tensors),
        "total_elements": total_params,
        "dtypes": dict(dtypes),
        "roles": dict(roles),
        "metadata": raw_meta,
        "sample_tensors": tensors[:16],
    }


def _summarize_hf_tokenizer(directory: Path) -> dict[str, Any]:
    tok_json = directory / "tokenizer.json"
    tok_cfg = directory / "tokenizer_config.json"
    if not tok_json.is_file() and not tok_cfg.is_file():
        return {"present": False}
    summary: dict[str, Any] = {
        "present": True,
        "has_tokenizer_json": tok_json.is_file(),
        "has_tokenizer_config": tok_cfg.is_file(),
    }
    if tok_json.is_file():
        try:
            tdata = json.loads(tok_json.read_text(encoding="utf-8"))
            model_obj = tdata.get("model") if isinstance(tdata.get("model"), dict) else {}
            if model_obj.get("type"):
                summary["model"] = model_obj["type"]
            vocab = model_obj.get("vocab")
            added = tdata.get("added_tokens") or []
            if isinstance(vocab, dict):
                summary["vocab_size"] = len(vocab) + (len(added) if isinstance(added, list) else 0)
        except Exception:
            pass
    if tok_cfg.is_file():
        try:
            cdata = json.loads(tok_cfg.read_text(encoding="utf-8"))
            for k in ("tokenizer_class", "bos_token", "eos_token", "model_max_length"):
                if k in cdata:
                    summary[k] = cdata[k]
        except Exception:
            pass
    return summary


def _summarize_gguf_tokenizer(kv: dict[str, Any]) -> dict[str, Any]:
    tok_model = kv.get("tokenizer.ggml.model")
    tokens = kv.get("tokenizer.ggml.tokens")
    vocab_size = len(tokens) if isinstance(tokens, list) else None
    present = tok_model is not None or vocab_size is not None
    if not present:
        return {"present": False}
    return {
        "present": True,
        "model": tok_model,
        "vocab_size": vocab_size,
        "bos_id": kv.get("tokenizer.ggml.bos_token_id"),
        "eos_id": kv.get("tokenizer.ggml.eos_token_id"),
        "padding_id": kv.get("tokenizer.ggml.padding_token_id"),
        "has_chat_template": "tokenizer.chat_template" in kv,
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
            agg_dtypes: Counter[str] = Counter()
            agg_roles: Counter[str] = Counter()
            for sh in shards:
                agg_dtypes.update(sh.get("dtypes", {}))
                agg_roles.update(sh.get("roles", {}))
            archs = (cfg or {}).get("architectures") if isinstance((cfg or {}).get("architectures"), list) else []
            arch = (cfg or {}).get("model_type") or (archs[0] if archs else None)
            tok_summary = _summarize_hf_tokenizer(path)
            return {
                "format": "safetensors_dir",
                "name": path.name,
                "architecture": arch,
                "shard_count": len(shards),
                "total_bytes": sum(s["bytes"] for s in shards),
                "tensor_count": sum(s["tensor_count"] for s in shards),
                "total_elements": sum(s["total_elements"] for s in shards),
                "dtypes": dict(agg_dtypes),
                "roles": dict(agg_roles),
                "has_tokenizer_json": (path / "tokenizer.json").is_file(),
                "tokenizer": tok_summary,
                "graph": {
                    k: cfg.get(k)
                    for k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "intermediate_size", "vocab_size", "max_position_embeddings")
                    if cfg and k in cfg
                },
                "npu": {"status": "none", "ncp_present": False},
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
        cfg_path = path.parent / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        meta = rep.get("metadata") or {}
        rep["architecture"] = cfg.get("model_type") or meta.get("architecture") or meta.get("format")
        rep["tokenizer"] = _summarize_hf_tokenizer(path.parent)
        rep["npu"] = {"status": "none", "ncp_present": False}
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
        arch = first_meta.architecture
        kv = first_meta.kv
        graph = {
            "architecture": arch,
            "block_count": first_meta.block_count,
            "embedding_length": first_meta.embedding_length,
            "context_length": first_meta.context_length,
            "head_count": kv.get(f"{arch}.attention.head_count") if arch else None,
            "head_count_kv": kv.get(f"{arch}.attention.head_count_kv") if arch else None,
            "feed_forward_length": kv.get(f"{arch}.feed_forward_length") if arch else None,
            "rope_dimension_sections": list(first_meta.rope_dimension_sections) if first_meta.rope_dimension_sections else None,
        }
        return {
            "format": "gguf",
            "name": path.name,
            "gguf_version": first_meta.version,
            "shards": [sp.name for sp in shards],
            "total_bytes": total_bytes,
            "architecture": arch,
            "context_length": first_meta.context_length,
            "block_count": first_meta.block_count,
            "embedding_length": first_meta.embedding_length,
            "tensor_count": total_tensors,
            "dtypes": dict(dtypes),
            "roles": dict(roles),
            "graph": {k: v for k, v in graph.items() if v is not None},
            "tokenizer": _summarize_gguf_tokenizer(kv),
            "npu": {"status": "none", "ncp_present": False},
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
            model_info = info.manifest.get("model", {})
            quant_info = info.manifest.get("quant", {})
            plan_info = info.manifest.get("plan", {})
            npu_info = dict(plan_info.get("npu") or {}) if isinstance(plan_info.get("npu"), dict) else {}
            npu_secs = [s for s in info.sections if s.name.startswith("NPU")]
            if npu_secs and "ncp_present" not in npu_info:
                npu_info["npu_section_count"] = len(npu_secs)
            dtypes_summary = {
                k: quant_info.get(k)
                for k in ("body", "embedding", "lm_head", "norms")
                if quant_info.get(k) is not None
            }
            n_layers = int(model_info.get("n_layers") or 0)
            roles_summary = {
                "embedding": 1,
                "norm": n_layers * 2 + 1 if n_layers else 1,
                "attention": n_layers * 4 if n_layers else 0,
                "ffn": n_layers * 3 if n_layers else 0,
                "lm_head": 0 if model_info.get("tie_embeddings") else 1,
            }
            return {
                "format": "exyllm-v4",
                "name": path.name,
                "bytes": info.file_size,
                "verified": info.verified if verify else None,
                "problems": info.problems,
                "architecture": model_info.get("arch") or model_info.get("architecture"),
                "sections": [{"name": s.name, "offset": s.offset, "bytes": s.length, "crc32": f"{s.crc32:08x}"} for s in info.sections],
                "model": model_info,
                "quant": quant_info,
                "tensor_count": quant_info.get("tensor_count"),
                "dtypes": dtypes_summary,
                "roles": roles_summary,
                "graph": info.manifest.get("graph", {}),
                "tokenizer": info.manifest.get("tokenizer", {}),
                "plan_summary": plan_info.get("summary"),
                "npu": npu_info,
                "hybrid_pipeline": info.manifest.get("hybrid_pipeline"),
                "npu_lowering": info.manifest.get("npu_lowering"),
            }
        cfg = read_core_config(head)
        return {
            "format": f"exyllm-v{cfg.version}",
            "name": path.name,
            "bytes": path.stat().st_size,
            "architecture": getattr(cfg, "arch", None),
            "config": cfg.__dict__ if hasattr(cfg, "__dict__") else repr(cfg),
            "npu": {"status": "none", "ncp_present": False},
        }

    if suffix in (".nnc", ".bin"):
        raw_head = path.read_bytes()[:8] if suffix == ".bin" else b""
        if suffix == ".bin" and len(raw_head) >= 4 and struct.unpack_from("<I", raw_head, 0)[0] == nnc_inspect.NCP_MAGIC1:
            data = path.read_bytes()
            ncp = nnc_inspect.parse_ncp_header(data, 0, len(data))
            if ncp is None:
                raise ValueError(f"{path}: truncated NCP header")
            return {
                "format": "samsung_ncp",
                "name": path.name,
                "bytes": len(data),
                "architecture": ncp.get("model_name") or "Samsung NCP",
                "ncp_sections": [ncp],
                "tokenizer": {"present": False, "note": "Raw Samsung NCP binary"},
                "npu": {
                    "status": "compiled_ncp",
                    "ncp_present": True,
                    "ncp_count": 1,
                    "ncp_versions": [ncp.get("hdr_version")],
                    "ncp_magic2_valid": bool(ncp.get("magic2_valid")),
                    "ncp_sections": [ncp],
                },
            }

        rep = nnc_inspect.parse_nnc(path)
        dtypes = Counter()
        roles = Counter()
        total_tensors = 0
        sg_summaries = []
        op_count = 0
        for sg in rep.get("subgraphs", []):
            tensors = sg.get("tensors", [])
            total_tensors += len(tensors)
            for t in tensors:
                dtypes[str(t.get("type") or "UNKNOWN")] += 1
                t_name = str(t.get("name") or "")
                role = "ncp_binary" if ("BINARY" in t_name.upper() or int(t.get("buffer_size") or 0) >= 0xC8) else _classify_tensor_role(t_name)
                roles[role] += 1
            ops = sg.get("operators", [])
            op_count += len(ops)
            sg_summaries.append(
                {
                    "name": sg.get("name"),
                    "inputs": len(sg.get("inputs", [])),
                    "outputs": len(sg.get("outputs", [])),
                    "operators": [op.get("opcode") for op in ops],
                }
            )
        ncp_secs = rep.get("ncp_sections") or []
        cmeta = rep.get("compiler_metadata") or {}
        rep["format"] = "samsung_ennc"
        rep["name"] = path.name
        rep["bytes"] = path.stat().st_size
        rep["architecture"] = cmeta.get("SOC_TYPE") or rep.get("description") or "Samsung ENN"
        rep["tensor_count"] = total_tensors
        rep["dtypes"] = dict(dtypes)
        rep["roles"] = dict(roles)
        rep["graph"] = {
            "subgraph_count": len(sg_summaries),
            "operator_count": op_count,
            "opcodes": [oc.get("name") for oc in rep.get("operator_codes", [])],
            "subgraphs": sg_summaries,
        }
        rep["tokenizer"] = {"present": False, "note": "NPU compiled graph container"}
        rep["npu"] = {
            "status": "compiled_ennc_ncp" if ncp_secs else "compiled_ennc",
            "ncp_present": bool(ncp_secs),
            "ncp_count": len(ncp_secs),
            "ncp_versions": [n.get("hdr_version") for n in ncp_secs],
            "ncp_magic2_valid": all(bool(n.get("magic2_valid")) for n in ncp_secs) if ncp_secs else False,
            "soc_type": cmeta.get("SOC_TYPE"),
            "compiler_metadata": cmeta,
            "ncp_sections": ncp_secs,
        }
        return rep

    raise ValueError(f"Unsupported artifact extension: {path.suffix!r}")


def format_rea_markdown(report: dict[str, Any]) -> str:
    """Render a structured Markdown reverse-engineering report from ``inspect_artifact`` output."""
    name = report.get("name") or report.get("file") or "unknown"
    lines = [
        f"# ExyNova REA Inspection Report — `{name}`",
        "",
        "## Overview",
        "",
        f"- **Format:** `{report.get('format')}`",
    ]
    if "total_bytes" in report or "bytes" in report:
        b = int(report.get("total_bytes", report.get("bytes", 0)))
        lines.append(f"- **Size:** {b:,} bytes ({b / (1024 * 1024):.2f} MiB)")
    if report.get("verified") is not None:
        lines.append(f"- **Container Verified:** `{report.get('verified')}`")
    for key in ("architecture", "gguf_version", "tensor_count", "total_elements", "block_count", "embedding_length", "context_length"):
        if report.get(key) is not None:
            lines.append(f"- **{key}:** `{report[key]}`")

    if report.get("graph"):
        lines.extend(["", "## Architecture & Graph", "", f"```json\n{json.dumps(report['graph'], indent=2)}\n```"])

    if report.get("dtypes") or report.get("roles") or report.get("quant"):
        lines.extend(["", "## Tensor Roles & DTypes", ""])
        if report.get("dtypes"):
            lines.append(f"- **DTypes:** `{json.dumps(report['dtypes'])}`")
        if report.get("roles"):
            lines.append(f"- **Tensor Roles:** `{json.dumps(report['roles'])}`")
        if report.get("quant"):
            lines.append(f"- **Quant Policy:** `{json.dumps(report['quant'])}`")

    if report.get("tokenizer"):
        lines.extend(["", "## Tokenizer Summary", "", f"```json\n{json.dumps(report['tokenizer'], indent=2)}\n```"])

    if report.get("sections"):
        lines.extend(["", "## Container Sections", ""])
        for sec in report["sections"]:
            lines.append(f"- `{sec['name']}`: {sec['bytes']:,} bytes (offset `{sec['offset']}`, crc32 `{sec['crc32']}`)")

    if report.get("npu") or report.get("ncp_sections"):
        npu_payload = report.get("npu") or {"ncp_sections": report.get("ncp_sections")}
        lines.extend(["", "## NPU / NCP Status", "", f"```json\n{json.dumps(npu_payload, indent=2)}\n```"])

    if report.get("hybrid_pipeline"):
        lines.extend(["", "## Hybrid Pipeline", "", f"```json\n{json.dumps(report['hybrid_pipeline'], indent=2)}\n```"])

    return "\n".join(lines) + "\n"


def format_markdown_report(report: dict[str, Any]) -> str:
    """Backwards-compatible alias for :func:`format_rea_markdown`."""
    return format_rea_markdown(report)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ExyNova REA structural inspector")
    parser.add_argument("path", help="Model/container file or directory (.exyllm, .gguf, .safetensors, .nnc)")
    parser.add_argument("--verify", action="store_true", help="Run full container digest check on .exyllm v4")
    parser.add_argument("--markdown", action="store_true", help="Output Markdown summary instead of JSON")
    parser.add_argument("--format", dest="out_format", choices=["json", "markdown"], default=None, help="Output format")
    parser.add_argument("-o", "--out", default=None, help="Optional output file path")
    args = parser.parse_args(argv)
    rep = inspect_artifact(args.path, verify=args.verify)
    fmt = args.out_format or ("markdown" if args.markdown else "json")
    rendered = format_rea_markdown(rep) if fmt == "markdown" else json.dumps(rep, indent=2, default=str)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
