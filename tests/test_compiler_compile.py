"""Compiler tests: HF -> IR -> plan -> single-file v4, integrity, parity, NPU packaging.

The parity test is deliberately cross-language: the container is produced by the
Python compiler, executed by the C++ runtime, and compared against an independent
numpy reference.  If the C++ binary is absent the test skips with a reason (it
never silently passes).
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler.exynova_compile.container import read_container  # noqa: E402
from compiler.exynova_compile.core_reader import read_core  # noqa: E402
from compiler.exynova_compile.frontends.gguf import FrontendError, dequant_ggml  # noqa: E402
from compiler.exynova_compile.pipeline import CompileError, compile_model  # noqa: E402
from compiler.exynova_compile.quant import QuantKind, dequantize_q4_0, quantize_q4_0  # noqa: E402
from compiler.exynova_compile.reference import greedy_generate  # noqa: E402
from compiler.exynova_compile.tokenizer import from_hf_tokenizer_json  # noqa: E402

VOCAB, DIM, HIDDEN, LAYERS, HEADS, KV_HEADS, SEQ = 128, 64, 128, 2, 4, 2, 64


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, object] = {}
    offset = 0
    blobs: list[bytes] = []
    for name, arr in tensors.items():
        data = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        blobs.append(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for blob in blobs:
            f.write(blob)


def build_tiny_hf(directory: Path, seed: int = 1234) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    weights = {
        "model.embed_tokens.weight": rng.normal(0, 0.05, (VOCAB, DIM)),
        "model.norm.weight": np.ones(DIM, dtype=np.float32),
        "lm_head.weight": rng.normal(0, 0.05, (VOCAB, DIM)),
    }
    kv_dim = KV_HEADS * (DIM // HEADS)
    for layer in range(LAYERS):
        p = f"model.layers.{layer}"
        weights[f"{p}.input_layernorm.weight"] = np.ones(DIM, dtype=np.float32)
        weights[f"{p}.self_attn.q_proj.weight"] = rng.normal(0, 0.05, (DIM, DIM))
        weights[f"{p}.self_attn.k_proj.weight"] = rng.normal(0, 0.05, (kv_dim, DIM))
        weights[f"{p}.self_attn.v_proj.weight"] = rng.normal(0, 0.05, (kv_dim, DIM))
        weights[f"{p}.self_attn.o_proj.weight"] = rng.normal(0, 0.05, (DIM, DIM))
        weights[f"{p}.post_attention_layernorm.weight"] = np.ones(DIM, dtype=np.float32)
        weights[f"{p}.mlp.gate_proj.weight"] = rng.normal(0, 0.05, (HIDDEN, DIM))
        weights[f"{p}.mlp.up_proj.weight"] = rng.normal(0, 0.05, (HIDDEN, DIM))
        weights[f"{p}.mlp.down_proj.weight"] = rng.normal(0, 0.05, (DIM, HIDDEN))
    (directory / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": DIM,
                "intermediate_size": HIDDEN,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": HEADS,
                "num_key_value_heads": KV_HEADS,
                "vocab_size": VOCAB,
                "max_position_embeddings": SEQ,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "hidden_act": "silu",
                "bos_token_id": 1,
                "eos_token_id": 2,
                "tie_word_embeddings": False,
            }
        )
    )
    vocab_map = {f"<{i}>": i for i in range(VOCAB)}
    (directory / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "BPE", "vocab": vocab_map, "merges": []}})
    )
    _write_safetensors(directory / "model.safetensors", weights)
    return directory


def find_cli() -> Path | None:
    for candidate in (
        ROOT / "build-host" / "Release" / "exynova_cli.exe",
        ROOT / "build-host" / "Release" / "exynova_cli",
        ROOT / "build-host" / "exynova_cli",
    ):
        if candidate.is_file():
            return candidate
    return None


class CompilerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="exynova_compiler_test_"))
        cls.source = build_tiny_hf(cls.tmp / "tiny_hf")
        cls.model = cls.tmp / "tiny.exyllm"
        cls.result = compile_model(cls.source, cls.model, quant="q4_0", target="sm-a566b")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_container_manifest_and_integrity(self) -> None:
        info = read_container(self.model)
        self.assertTrue(info.verified, msg=str(info.problems))
        self.assertEqual(info.manifest["format"], "exyllm-v4")
        self.assertEqual(info.manifest["quant"]["body"], "q4_0")
        self.assertEqual(info.manifest["quant"]["embedding"], "f16")
        self.assertEqual(info.manifest["quant"]["lm_head"], "q8_0")
        self.assertEqual(info.manifest["model"]["layers"], LAYERS)
        self.assertEqual(self.result.graph.nodes[0].op.value if self.result.graph.nodes else "", "embed")
        self.assertGreater(len(self.result.graph.nodes), 0)
        names = [s.name for s in info.sections]
        self.assertEqual(names[-1], "CORE")
        self.assertIn("TOK", names)
        self.assertIn("PLAN", names)

    def test_embedded_core_is_fully_consumed(self) -> None:
        info = read_container(self.model)
        core_bytes = info.read_section("CORE")
        core = read_core(core_bytes)
        self.assertEqual(core.consumed, len(core_bytes))
        self.assertEqual(core.config.vocab_size, VOCAB)
        self.assertEqual(core.config.n_layers, LAYERS)
        self.assertEqual(core.config.quant, QuantKind.Q4_0)

    def test_npu_status_is_explicit_not_faked(self) -> None:
        plan = self.result.manifest["plan"]
        self.assertEqual(plan["npu"]["status"], "blocked")
        self.assertIn("NCP v26", plan["npu"]["reason"])
        self.assertEqual(plan["npu"]["packaged_segments"], [])
        # The plan must not claim NPU placement without payloads.
        self.assertFalse(any(seg["backend"] == "NPU_ENN" for seg in plan["segments"]))

    def test_reference_generation_is_deterministic(self) -> None:
        core = read_core(read_container(self.model).read_section("CORE"))
        first = greedy_generate(core, [1, 5, 9], 6)
        second = greedy_generate(core, [1, 5, 9], 6)
        self.assertEqual(first["token_ids"], second["token_ids"])
        self.assertEqual(len(first["token_ids"]), 6)
        self.assertTrue(all(0 <= t < VOCAB for t in first["token_ids"]))

    def test_cpp_runtime_matches_reference(self) -> None:
        cli = find_cli()
        if cli is None:
            self.skipTest("exynova_cli host binary not built; run the CMake host build")
        core = read_core(read_container(self.model).read_section("CORE"))
        expected = greedy_generate(core, [1, 5, 9], 6)["token_ids"]
        proc = subprocess.run(
            [str(cli), "llm", str(self.model), "--token-ids", "1,5,9", "6", "--backend", "cpu", "--json"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload.get("ok"))
        self.assertTrue(payload.get("package_v4"))
        self.assertEqual(payload.get("token_ids"), expected)

    def test_reproducible_packaging_with_source_date_epoch(self) -> None:
        old = os.environ.get("SOURCE_DATE_EPOCH")
        os.environ["SOURCE_DATE_EPOCH"] = "1700000000"
        try:
            a = self.tmp / "a.exyllm"
            b = self.tmp / "b.exyllm"
            ra = compile_model(self.source, a, quant="q4_0")
            rb = compile_model(self.source, b, quant="q4_0")
            self.assertEqual(ra.stats["sha256"], rb.stats["sha256"])
        finally:
            if old is None:
                os.environ.pop("SOURCE_DATE_EPOCH", None)
            else:
                os.environ["SOURCE_DATE_EPOCH"] = old

    def test_npu_segment_packaging_and_require_mode(self) -> None:
        npu_dir = self.tmp / "npu"
        npu_dir.mkdir(exist_ok=True)
        blob = b"\x00\x00\x00\x00ENNC" + b"\x00" * 128
        (npu_dir / "ffn_l0.nnc").write_bytes(blob)
        (npu_dir / "npu_segments.json").write_text(
            json.dumps({"segments": [{"name": "ffn_l0", "file": "ffn_l0.nnc", "layer": 0, "ops": "ffn"}]})
        )
        out = self.tmp / "with_npu.exyllm"
        result = compile_model(self.source, out, quant="q4_0", npu_dir=npu_dir)
        manifest = result.manifest
        self.assertEqual(manifest["plan"]["npu"]["status"], "packaged")
        self.assertEqual(len(manifest["plan"]["npu"]["packaged_segments"]), 1)
        info = read_container(out)
        self.assertIsNotNone(info.section("NPU0"))
        self.assertTrue(info.verified)
        with self.assertRaises(CompileError):
            compile_model(self.source, self.tmp / "no_npu.exyllm", quant="q4_0", npu="require")

    def test_tampering_is_detected(self) -> None:
        copy = self.tmp / "tampered.exyllm"
        shutil.copyfile(self.model, copy)
        raw = bytearray(copy.read_bytes())
        raw[len(raw) // 2] ^= 0x5A
        copy.write_bytes(bytes(raw))
        info = read_container(copy, verify=True)
        self.assertFalse(info.verified)
        self.assertTrue(any("SHA-256" in p or "CRC32" in p for p in info.problems))


class QuantizationTest(unittest.TestCase):
    def test_q4_0_layout_matches_runtime(self) -> None:
        rng = np.random.default_rng(7)
        mat = rng.normal(0, 0.1, (8, 96)).astype(np.float32)
        packed, scales = quantize_q4_0(mat)
        decoded = dequantize_q4_0(packed, scales, 8, 96)
        self.assertEqual(decoded.shape, mat.shape)
        self.assertLess(float(np.max(np.abs(decoded - mat))), 0.1)

    def test_gguf_dequant_supported_types(self) -> None:
        q8 = struct.pack("<e", 0.5) + np.arange(1, 33, dtype=np.int8).tobytes()
        decoded = dequant_ggml(q8, 8, 32)
        np.testing.assert_allclose(decoded, 0.5 * np.arange(1, 33), rtol=0, atol=1e-6)

        q4 = struct.pack("<e", 1.0) + b"\x00" * 16  # every nibble 0 -> value -8
        decoded = dequant_ggml(q4, 2, 32)
        np.testing.assert_allclose(decoded, np.full(32, -8.0), rtol=0, atol=1e-6)

        bf16 = struct.pack("<H", 0x3F80) * 4  # 1.0, 1.0
        np.testing.assert_allclose(dequant_ggml(bf16, 30, 4), [1.0, 1.0, 1.0, 1.0])

        with self.assertRaises(FrontendError):
            dequant_ggml(b"\x00" * 18, 12, 32)  # Q4_K is intentionally unsupported

    def test_tokenizer_etok_roundtrip(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="exynova_tok_test_"))
        try:
            path = tmp / "tokenizer.json"
            path.write_text(
                json.dumps(
                    {
                        "model": {
                            "type": "BPE",
                            "vocab": {"a": 0, "b": 1, "ab": 2, "Ġc": 3},
                            "merges": [["a", "b"]],
                        },
                        "added_tokens": [{"content": "<|im_end|>", "id": 4}],
                    }
                )
            )
            vocab = from_hf_tokenizer_json(path, 5, 0, 4)
            self.assertEqual(vocab.style, 2)
            self.assertEqual(vocab.pieces[2], b"ab")
            self.assertEqual(vocab.pieces[3], b" c")
            self.assertEqual(vocab.pieces[4], b"<|im_end|>")
            etok = vocab.to_etok()
            self.assertEqual(etok[:4], b"ETOK")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
