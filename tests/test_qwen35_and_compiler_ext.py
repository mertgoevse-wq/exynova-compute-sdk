"""Tests for Qwen3.5 Hybrid compiler/runtime, Tokenizer expansion, and Mixed-Quant CORE v3 streams."""

from __future__ import annotations

import io
import json
import shutil
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from compiler.exynova_compile.cli import main as cli_main
from compiler.exynova_compile.container import read_container
from compiler.exynova_compile.core_reader import read_core
from compiler.exynova_compile.frontends.gguf import FrontendError, load_gguf
from compiler.exynova_compile.frontends.hf import from_hf_config, load_hf
from compiler.exynova_compile.gguf_export import export_exyllm_to_gguf
from compiler.exynova_compile.ir import Op
from compiler.exynova_compile.pipeline import compile_model
from compiler.exynova_compile.quant import FLAG_PER_MATRIX_QUANT, QuantKind, QuantPolicy
from compiler.exynova_compile.qwen35_runtime import (
    Q35H_MAGIC,
    Qwen35State,
    _partial_rope,
    benchmark_qwen35_host,
    build_synthetic_qwen35_hf,
    load_qwen35_exyllm,
    parse_q35h_section,
    qwen35_greedy_generate,
)
from compiler.exynova_compile.spec import ModelSpec, build_core_stream, build_graph
from compiler.exynova_compile.tokenizer import (
    build_sentencepiece_model_bytes,
    from_hf_tokenizer_json,
    from_sentencepiece_model,
)
from inference.gguf.gguf_parser import build_minimal_gguf_bytes, parse_gguf_file
from tests.test_compiler_compile import build_tiny_hf


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.astype(np.float64).ravel()
    fb = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    if denom == 0.0:
        return 1.0 if np.allclose(fa, fb) else 0.0
    return float(np.dot(fa, fb) / denom)


class Qwen35HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="exynova_qwen35_test_"))
        cls.hf_dir = build_synthetic_qwen35_hf(cls.tmp / "qwen35_hf", nested_text_config=True)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_from_hf_config_flattens_text_config_and_keeps_qwen3_rejected(self) -> None:
        nested = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "tie_word_embeddings": False,
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 256,
                "max_position_embeddings": 1024,
                "layer_types": [
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention",
                ],
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "attn_output_gate": True,
                "partial_rotary_factor": 0.25,
                "qk_norm": True,
            },
        }
        spec = from_hf_config(nested)
        self.assertEqual(spec.architecture, "qwen3_5")
        self.assertTrue(spec.is_hybrid)
        self.assertEqual(spec.n_linear_layers, 3)
        self.assertEqual(spec.n_full_layers, 1)
        self.assertEqual(spec.linear_conv_kernel_dim, 4)
        self.assertEqual(spec.linear_num_key_heads, 2)
        self.assertEqual(spec.linear_num_value_heads, 4)
        self.assertEqual(spec.linear_key_head_dim, 32)
        self.assertEqual(spec.linear_value_head_dim, 32)
        self.assertTrue(spec.attn_output_gate)
        self.assertAlmostEqual(spec.partial_rotary_factor, 0.25)
        self.assertTrue(spec.qk_norm)
        # O(1) DeltaNet state elements = 3 * 4 * 32 * 32 = 12288
        self.assertEqual(spec.deltanet_state_elements, 3 * 4 * 32 * 32)

        # Plain Qwen3 must remain rejected
        with self.assertRaises(FrontendError):
            from_hf_config(
                {
                    "architectures": ["Qwen3ForCausalLM"],
                    "model_type": "qwen3",
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "vocab_size": 256,
                }
            )

    def test_ir_hybrid_lowering_and_memory_tracking(self) -> None:
        hf = load_hf(self.hf_dir)
        g = build_graph(hf.spec, QuantPolicy.parse("q4_0"))
        g.validate()
        summary = g.summary()
        ops = summary["ops"]
        self.assertEqual(ops.get(Op.GATED_DELTANET.value), 3)
        self.assertEqual(ops.get(Op.GATED_ATTENTION.value), 1)
        mem = summary["state_memory"]
        self.assertEqual(mem["n_linear_layers"], 3)
        self.assertEqual(mem["n_full_attention_layers"], 1)
        self.assertEqual(mem["deltanet_state_elements"], 3 * 4 * 32 * 32)
        self.assertEqual(mem["deltanet_state_bytes"], 3 * 4 * 32 * 32 * 4)
        # KV cache only grows for the 1 full_attention layer (2 * 32 * 2 * 4 = 512 B/tok)
        self.assertEqual(mem["kv_cache_bytes_per_token"], 2 * 32 * 2 * 4)

    def test_partial_rope_and_conv1d_deltanet_math(self) -> None:
        # Partial RoPE with factor=0.25 on head_dim=16 rotates only first 4 dims!
        x = np.arange(32, dtype=np.float32).reshape(2, 16)
        rot = _partial_rope(x, pos=5, head_dim=16, theta=10000.0, partial_factor=0.25)
        self.assertFalse(np.allclose(rot[:, :4], x[:, :4]))
        np.testing.assert_allclose(rot[:, 4:], x[:, 4:], rtol=0.0, atol=0.0)

        # Verify causal conv1d + DeltaNet state updates across steps
        model = parse_q35h_section(
            self._compile_q35_bytes("f32"),
            name="unit_q35",
        )
        state = Qwen35State(model)
        mem0 = state.state_memory_bytes(seq_len=0)
        mem1k = state.state_memory_bytes(seq_len=1024)
        self.assertEqual(mem0["recurrent_o1_bytes"], mem1k["recurrent_o1_bytes"])
        self.assertGreater(mem1k["kv_cache_bytes_at_seq"], 0)
        logits0 = state.forward(1, 0)
        logits1 = state.forward(7, 1)
        self.assertEqual(logits0.shape, (256,))
        self.assertTrue(np.all(np.isfinite(logits1)))
        self.assertGreater(float(np.linalg.norm(state.delta_states[0])), 0.0)

    def _compile_q35_bytes(self, quant: str) -> bytes:
        out = self.tmp / f"unit_{quant}.exyllm"
        compile_model(self.hf_dir, out, quant=quant, target="host")
        info = read_container(out, verify=True)
        self.assertTrue(info.verified)
        self.assertIsNotNone(info.section("Q35H"))
        q35h = info.read_section("Q35H")
        self.assertEqual(q35h[:4], Q35H_MAGIC)
        return q35h

    def test_qwen35_compile_verify_cli_and_fp32_vs_quant_parity(self) -> None:
        out_f32 = self.tmp / "q35_f32.exyllm"
        out_q8 = self.tmp / "q35_q8.exyllm"
        out_q4 = self.tmp / "q35_q4.exyllm"
        compile_model(self.hf_dir, out_f32, quant="f32", target="host")
        compile_model(self.hf_dir, out_q8, quant="q8_0", target="host")
        compile_model(self.hf_dir, out_q4, quant="q4_0", target="host")

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["verify", str(out_q4), "--json"])
        self.assertEqual(rc, 0)
        vjson = json.loads(buf.getvalue())
        self.assertTrue(vjson["ok"])
        self.assertEqual(vjson["core"]["section"], "Q35H")

        m_f32 = load_qwen35_exyllm(out_f32)
        m_q8 = load_qwen35_exyllm(out_q8)
        m_q4 = load_qwen35_exyllm(out_q4)

        r_f32 = qwen35_greedy_generate(m_f32, [1, 7, 19], 4)
        r_q8 = qwen35_greedy_generate(m_q8, [1, 7, 19], 4)
        r_q4 = qwen35_greedy_generate(m_q4, [1, 7, 19], 4)
        self.assertGreater(_cosine(r_f32["prefill_logits"], r_q8["prefill_logits"]), 0.995)
        self.assertGreater(_cosine(r_f32["prefill_logits"], r_q4["prefill_logits"]), 0.80)

    def test_qwen35_gguf_frontend_and_compile(self) -> None:
        hf = load_hf(self.hf_dir)
        spec = hf.spec
        tensors: list[dict[str, object]] = []
        for canonical in sorted(hf.source.names()):
            if canonical == "tok_embeddings.weight":
                gname = "token_embd.weight"
            else:
                gname = canonical
            arr = np.ascontiguousarray(hf.source.load(canonical), dtype="<f4")
            dims = tuple(reversed(arr.shape))
            tensors.append({"name": gname, "dims": dims, "ggml_type": 0, "data": arr.tobytes()})

        vocab = [f"<{i}>" for i in range(spec.vocab_size)]
        kv = {
            "general.name": "qwen35-gguf-test",
            "qwen35.embedding_length": spec.dim,
            "qwen35.block_count": spec.n_layers,
            "qwen35.attention.head_count": spec.n_heads,
            "qwen35.attention.head_count_kv": spec.n_kv_heads,
            "qwen35.attention.key_length": spec.head_dim,
            "qwen35.feed_forward_length": spec.hidden_dim,
            "qwen35.context_length": spec.max_seq_len,
            "qwen35.attention.layer_norm_rms_epsilon": spec.rms_eps,
            "qwen35.rope.freq_base": spec.rope_theta,
            "qwen35.rope.partial_rotary_factor": spec.partial_rotary_factor,
            "qwen35.ssm.conv_kernel": spec.linear_conv_kernel_dim,
            "qwen35.ssm.state_size": spec.linear_key_head_dim,
            "qwen35.ssm.group_count": spec.linear_num_key_heads,
            "qwen35.ssm.time_step_rank": spec.linear_num_value_heads,
            "qwen35.ssm.inner_size": spec.linear_value_dim,
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.tokens": vocab,
            "tokenizer.ggml.scores": [0.0] * spec.vocab_size,
            "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 2,
        }
        gguf_path = self.tmp / "qwen35.gguf"
        gguf_path.write_bytes(build_minimal_gguf_bytes("qwen35", kv, tensors=tensors))
        loaded = load_gguf(gguf_path)
        self.assertTrue(loaded.spec.is_hybrid)
        self.assertEqual(loaded.spec.n_linear_layers, 3)
        self.assertEqual(loaded.spec.n_full_layers, 1)

        out_exy = self.tmp / "qwen35_from_gguf.exyllm"
        res = compile_model(gguf_path, out_exy, quant="q8_0", target="host")
        self.assertTrue(res.info.verified)
        self.assertIsNotNone(res.info.section("Q35H"))

    def test_benchmark_qwen35_host_writes_evidence_json(self) -> None:
        evidence_path = Path("local_artifacts/evidence/host_qwen35_hybrid_bench.json")
        report = benchmark_qwen35_host(evidence_path)
        self.assertTrue(evidence_path.is_file())
        parsed = json.loads(evidence_path.read_text(encoding="utf-8"))
        self.assertEqual(parsed["benchmark"], "qwen3_5_3to1_hybrid_host")
        self.assertIn("f32", parsed["variants"])
        self.assertIn("q8_0", parsed["variants"])
        self.assertIn("q4_0", parsed["variants"])
        self.assertGreater(parsed["variants"]["q4_0"]["tok_per_sec"], 0.0)
        self.assertGreater(parsed["parity"]["q8_0_vs_f32"]["prefill_cosine"], 0.99)
        self.assertGreater(parsed["memory_savings"]["ctx_32768"]["memory_savings_pct"], 70.0)
        self.assertIsInstance(parsed["llama_cpp_available"], bool)
        self.assertEqual(report["benchmark"], parsed["benchmark"])


class TokenizerExpansionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="exynova_tok_ext_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sentencepiece_bpe_unigram_and_wordpiece_json(self) -> None:
        # 1. SentencePiece-BPE (with ▁ marker -> style=0)
        sp_bpe_path = self.tmp / "sp_bpe.json"
        sp_bpe_path.write_text(
            json.dumps(
                {
                    "model": {
                        "type": "BPE",
                        "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "\u2581hello": 3, "world": 4, "\u2581": 5},
                        "merges": [["\u2581", "hello"]],
                    },
                    "decoder": {"type": "Metaspace"},
                }
            ),
            encoding="utf-8",
        )
        v_sp_bpe = from_hf_tokenizer_json(sp_bpe_path, 6, 1, 2)
        self.assertEqual(v_sp_bpe.style, 0)
        self.assertEqual(v_sp_bpe.pieces[3], "\u2581hello".encode("utf-8"))
        self.assertEqual(v_sp_bpe.to_etok()[:4], b"ETOK")

        # 2. Unigram (list of [piece, score], <0xXX> fallback -> style=0)
        uni_path = self.tmp / "unigram.json"
        uni_path.write_text(
            json.dumps(
                {
                    "model": {
                        "type": "Unigram",
                        "vocab": [
                            ["<unk>", 0.0],
                            ["<s>", 0.0],
                            ["</s>", 0.0],
                            ["<0x0A>", -5.5],
                            ["\u2581test", -1.2],
                            ["ing", -2.3],
                        ],
                    }
                }
            ),
            encoding="utf-8",
        )
        v_uni = from_hf_tokenizer_json(uni_path, 6, 1, 2)
        self.assertEqual(v_uni.style, 0)
        self.assertEqual(v_uni.pieces[3], b"<0x0A>")
        self.assertEqual(v_uni.pieces[4], "\u2581test".encode("utf-8"))
        self.assertAlmostEqual(v_uni.scores[4], -1.2, places=5)

        # 3. WordPiece (## continuations stripped, word starts ▁-prefixed -> style=0)
        wp_path = self.tmp / "wordpiece.json"
        wp_path.write_text(
            json.dumps(
                {
                    "model": {
                        "type": "WordPiece",
                        "continuing_subword_prefix": "##",
                        "vocab": {
                            "[PAD]": 0,
                            "[CLS]": 1,
                            "[SEP]": 2,
                            "[UNK]": 3,
                            "play": 4,
                            "##ing": 5,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        v_wp = from_hf_tokenizer_json(wp_path, 6, 1, 2)
        self.assertEqual(v_wp.style, 0)
        self.assertEqual(v_wp.pieces[1], b"[CLS]")
        self.assertEqual(v_wp.pieces[4], "\u2581play".encode("utf-8"))
        self.assertEqual(v_wp.pieces[5], b"ing")

    def test_from_sentencepiece_model_protobuf_reader(self) -> None:
        entries = [
            ("<unk>", 0.0, 2),
            ("<s>", 0.0, 3),
            ("</s>", 0.0, 3),
            ("<0x41>", -4.0, 6),
            ("\u2581ExyNova", -1.5, 1),
            ("core", -2.75, 1),
        ]
        spm_path = self.tmp / "tokenizer.model"
        spm_path.write_bytes(build_sentencepiece_model_bytes(entries, model_type=1, bos_id=1, eos_id=2))
        vocab = from_sentencepiece_model(spm_path, vocab_size=0, bos_id=1, eos_id=2)
        self.assertEqual(vocab.style, 0)
        self.assertEqual(len(vocab.pieces), 6)
        self.assertEqual(vocab.pieces[3], b"<0x41>")
        self.assertEqual(vocab.pieces[4], "\u2581ExyNova".encode("utf-8"))
        self.assertAlmostEqual(vocab.scores[5], -2.75, places=5)
        etok = vocab.to_etok()
        self.assertEqual(etok[:4], b"ETOK")


class MixedQuantStreamsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="exynova_mquant_test_"))
        cls.hf_dir = build_tiny_hf(cls.tmp / "tiny_hf")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_quant_policy_parse_and_core_v3_backwards_compatibility(self) -> None:
        base = QuantPolicy.parse("q4_0")
        self.assertFalse(base.has_per_matrix_overrides)

        mixed = QuantPolicy.parse("q4_0;layers=0-1:q8_0;attn=q8_0")
        self.assertTrue(mixed.has_per_matrix_overrides)
        self.assertEqual(mixed.quant_for_matrix(0, "w1"), QuantKind.Q8_0)
        self.assertEqual(mixed.quant_for_matrix(1, "wq"), QuantKind.Q8_0)

        mixed2 = QuantPolicy.parse("q4_0").with_layer_quant("0:q8_0")
        self.assertTrue(mixed2.has_per_matrix_overrides)
        self.assertEqual(mixed2.quant_for_matrix(0, "w2"), QuantKind.Q8_0)
        self.assertEqual(mixed2.quant_for_matrix(1, "w2"), QuantKind.Q4_0)

        # Byte-for-byte identity when has_per_matrix_overrides == False
        hf = load_hf(self.hf_dir)
        stream_a, stats_a = build_core_stream(hf.spec, hf.source, QuantPolicy.parse("q4_0"))
        stream_b, stats_b = build_core_stream(hf.spec, hf.source, QuantPolicy())
        self.assertEqual(stream_a, stream_b)
        self.assertEqual(stats_a["flags"] & FLAG_PER_MATRIX_QUANT, 0)
        self.assertEqual(stats_b["flags"] & FLAG_PER_MATRIX_QUANT, 0)

    def test_mixed_quant_stream_roundtrip_and_gguf_export(self) -> None:
        policy = QuantPolicy.parse("q4_0;layers=0:q8_0;attn=f16;lm_head=f16")
        hf = load_hf(self.hf_dir)
        stream, stats = build_core_stream(hf.spec, hf.source, policy)
        self.assertEqual(stats["flags"] & FLAG_PER_MATRIX_QUANT, FLAG_PER_MATRIX_QUANT)

        core = read_core(stream)
        self.assertEqual(core.consumed, len(stream))
        self.assertTrue(core.config.per_matrix_quant)
        self.assertEqual(core.lm_head_quant, QuantKind.F16)
        # Layer 0 has layer override q8_0 on w1..w3 and wq..wo
        self.assertEqual(core.layers[0].matrix_quants["w1"], QuantKind.Q8_0)
        self.assertEqual(core.layers[0].matrix_quants["wq"], QuantKind.Q8_0)
        # Layer 1 has attn=f16 override and body=q4_0 on MLP
        self.assertEqual(core.layers[1].matrix_quants["wq"], QuantKind.F16)
        self.assertEqual(core.layers[1].matrix_quants["wo"], QuantKind.F16)
        self.assertEqual(core.layers[1].matrix_quants["w1"], QuantKind.Q4_0)
        self.assertEqual(core.layers[1].matrix_quants["w3"], QuantKind.Q4_0)

        # CLI --layer-quant + export-gguf roundtrip
        out_v4 = self.tmp / "mixed_cli.exyllm"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "compile",
                    str(self.hf_dir),
                    "-o",
                    str(out_v4),
                    "--target",
                    "host",
                    "--quant",
                    "q4_0",
                    "--layer-quant",
                    "0:q8_0",
                    "--json",
                    "--quiet",
                ]
            )
        self.assertEqual(rc, 0)
        res_json = json.loads(buf.getvalue())
        self.assertTrue(res_json["ok"])
        self.assertTrue(res_json["manifest"]["quant"]["per_matrix_overrides"])

        out_gguf = self.tmp / "mixed_cli.gguf"
        exp = export_exyllm_to_gguf(out_v4, out_gguf)
        self.assertTrue(exp["ok"])
        meta = parse_gguf_file(out_gguf)
        types_by_name = {t.name: t.ggml_type for t in meta.tensors}
        # GGML_Q8_0 = 8, GGML_Q4_0 = 2
        self.assertEqual(types_by_name["blk.0.ffn_gate.weight"], 8)
        self.assertEqual(types_by_name["blk.1.ffn_gate.weight"], 2)


if __name__ == "__main__":
    unittest.main()
