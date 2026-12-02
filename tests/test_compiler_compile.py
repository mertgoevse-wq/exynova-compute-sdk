"""Compiler tests: HF/GGUF -> IR -> plan -> single-file v4, parity, NPU packaging.

The parity tests are deliberately cross-language: the container is produced by
the Python compiler, executed by the C++ runtime, and compared against an
independent numpy reference.  If the C++ binary is absent the test skips with a
reason (it never silently passes).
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
from compiler.exynova_compile.frontends.gguf import (  # noqa: E402
    FrontendError,
    _gguf_output_is_tied,
    _shard_paths,
    dequant_ggml,
)
from compiler.exynova_compile.frontends.hf import load_hf  # noqa: E402
from compiler.exynova_compile.pipeline import CompileError, _fingerprint_path, compile_model, repack_v3  # noqa: E402
from compiler.exynova_compile.quant import (  # noqa: E402
    QuantKind,
    QuantPolicy,
    dequantize_q4_0,
    quantize_q4_0,
)
from compiler.exynova_compile.reference import greedy_generate  # noqa: E402
from compiler.exynova_compile.npu_lowering import read_npu_plan  # noqa: E402
from compiler.exynova_compile.spec import build_core_stream, write_core_stream  # noqa: E402
from compiler.exynova_compile.tokenizer import from_hf_tokenizer_json  # noqa: E402
from inference.gguf.gguf_parser import build_minimal_gguf_bytes  # noqa: E402

VOCAB, DIM, HIDDEN, LAYERS, HEADS, KV_HEADS, SEQ = 128, 64, 128, 2, 4, 2, 64

# 2 layers * (q/k/v/o 24576 + ffn 49152) + lm_head 16384 + attention 2*256
EXPECTED_FLOPS = 164352
EXPECTED_PARAMETERS = 90432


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


def build_tiny_hf(
    directory: Path,
    seed: int = 1234,
    *,
    tie: bool = False,
    include_head: bool = True,
    omit_tie: bool = False,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    weights = {
        "model.embed_tokens.weight": rng.normal(0, 0.05, (VOCAB, DIM)),
        "model.norm.weight": np.ones(DIM, dtype=np.float32),
    }
    if include_head:
        weights["lm_head.weight"] = rng.normal(0, 0.05, (VOCAB, DIM))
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
    config = {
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
        "tie_word_embeddings": tie,
    }
    if omit_tie:
        config.pop("tie_word_embeddings")
    (directory / "config.json").write_text(json.dumps(config))
    vocab_map = {f"<{i}>": i for i in range(VOCAB)}
    (directory / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "BPE", "vocab": vocab_map, "merges": []}})
    )
    _write_safetensors(directory / "model.safetensors", weights)
    return directory


def _gguf_q4_0(arr: np.ndarray) -> bytes:
    """Encode a HF [out, in] matrix as GGUF Q4_0 blocks (ne0 = in fastest)."""
    rows, cols = arr.shape  # [out, in]; ggml blocks run along in
    out = bytearray()
    for row in arr:
        for start in range(0, cols, 32):
            block = row[start:start + 32]
            amax = float(np.max(np.abs(block)))
            d = amax / 7.0 if amax > 0 else 0.0
            q = np.clip(np.rint(block / d), -8, 7).astype(np.int32) + 8 if d else np.full(32, 8)
            qs = bytes(int(q[j] | (q[j + 16] << 4)) for j in range(16))
            out += struct.pack("<e", d) + qs
    return bytes(out)


def build_tiny_gguf(path: Path, hf_dir: Path, *, q4: bool = False) -> Path:
    """Encode the tiny HF weights as a GGUF v3 file (F32 or Q4_0, tied head)."""
    model = load_hf(hf_dir)
    tensors = []
    for canonical in sorted(model.source.names()):
        if canonical == "output.weight":
            continue  # tied to the embedding
        if canonical == "tok_embeddings.weight":
            gguf_name = "token_embd.weight"
        else:
            gguf_name = canonical
        arr = model.source.load(canonical)
        dims = tuple(reversed(arr.shape))
        if q4 and arr.ndim == 2:
            tensors.append(
                {"name": gguf_name, "dims": dims, "ggml_type": 2, "data": _gguf_q4_0(arr)}
            )
            continue
        # GGML flat order is HF row-major [out, in] with ne0 (in) fastest.
        flat = np.ascontiguousarray(arr, dtype="<f4")
        tensors.append(
            {
                "name": gguf_name,
                "dims": dims,
                "ggml_type": 0,  # GGML_F32
                "data": flat.tobytes(),
            }
        )
    tokens = [f"<{i}>" for i in range(VOCAB)]
    kv = {
        "general.name": "tiny-gguf",
        "llama.embedding_length": DIM,
        "llama.block_count": LAYERS,
        "llama.attention.head_count": HEADS,
        "llama.attention.head_count_kv": KV_HEADS,
        "llama.feed_forward_length": HIDDEN,
        "llama.context_length": SEQ,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "llama.rope.freq_base": 10000.0,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.scores": [0.0] * VOCAB,
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 2,
    }
    path.write_bytes(build_minimal_gguf_bytes("llama", kv, tensors=tensors))
    return path


def find_cli() -> Path | None:
    for candidate in (
        ROOT / "build-host" / "Release" / "exynova_cli.exe",
        ROOT / "build-host" / "Release" / "exynova_cli",
        ROOT / "build-host" / "exynova_cli",
    ):
        if candidate.is_file():
            return candidate
    return None


def cpp_token_ids(cli: Path, model: Path, ids: str, count: int, extra: list[str] | None = None) -> list[int]:
    proc = subprocess.run(
        [str(cli), "llm", str(model), "--token-ids", ids, str(count), "--backend", "cpu", "--json",
         *(extra or [])],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(proc.stderr or proc.stdout)
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    if not payload.get("ok"):
        raise AssertionError(payload)
    return payload["token_ids"]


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
        self.assertEqual(info.manifest["model"]["parameters"], EXPECTED_PARAMETERS)
        self.assertEqual(self.result.graph.nodes[0].op.value, "embed")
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

    def test_plan_flops_and_kernels_are_truthful(self) -> None:
        plan = self.result.manifest["plan"]
        self.assertEqual(self.result.graph.summary()["per_token_flops"], EXPECTED_FLOPS)
        self.assertEqual(plan["total_flops_per_token"], EXPECTED_FLOPS)
        self.assertEqual(sum(seg["flops"] for seg in plan["segments"]), EXPECTED_FLOPS)
        kernels = set(plan["kernels"])
        # Tiny output widths (< 1536) must use the generic kernel, not Tiled4.
        self.assertIn("matvec_q4_0", kernels)
        self.assertNotIn("matvec_q4_0_tiled4", kernels)
        self.assertIn("matvec_q4_0_batch", kernels)  # fused SwiGLU + QKV batch
        self.assertIn("matvec_q8_0", kernels)  # output head
        self.assertFalse({"matvec_q8_0_2d", "matmul_f32_cpu"} & kernels)
        nodes = {n["name"]: n for n in plan["nodes"]}
        for name in ("L0.q_proj", "L0.k_proj", "L0.v_proj"):
            self.assertEqual(nodes[name]["kernel"], "matvec_q4_0_batch")
            self.assertEqual(nodes[name]["backend"], "GPU_VULKAN")
        self.assertEqual(nodes["embed"]["backend"], "CPU_NEON")
        self.assertEqual(nodes["embed"]["kernel"], "embed_lookup_f16")
        self.assertFalse(plan["authoritative"])  # runtime chooses backend at load

    def test_cpu_plan_names_cpu_kernels_only(self) -> None:
        out = self.tmp / "tiny_cpu.exyllm"
        result = compile_model(self.source, out, quant="q4_0", mode="cpu")
        plan = result.manifest["plan"]
        self.assertTrue(all(seg["backend"] == "CPU_NEON" for seg in plan["segments"]))
        matvecs = [n for n in plan["nodes"] if n["op"] in ("linear", "lm_head", "swiglu")]
        self.assertTrue(matvecs)
        self.assertTrue(all(n["kernel"].endswith("_cpu") for n in matvecs))
        self.assertNotIn("matvec_q4_0_batch", plan["kernels"])
        self.assertNotIn("matvec_q8_0", plan["kernels"])
        self.assertIn("silu_mul_cpu_f32", plan["kernels"])

    def test_host_target_defaults_to_cpu(self) -> None:
        out = self.tmp / "tiny_host.exyllm"
        result = compile_model(self.source, out, quant="q4_0", target="host")
        plan = result.manifest["plan"]
        self.assertFalse(plan["target"]["gpu_available"])
        self.assertTrue(all(seg["backend"] == "CPU_NEON" for seg in plan["segments"]))
        self.assertNotIn("matmul", plan["kernels"])

    def test_host_gpu_is_explicit(self) -> None:
        out = self.tmp / "tiny_host_gpu.exyllm"
        result = compile_model(self.source, out, quant="q4_0", target="host", gpu=True)
        plan = result.manifest["plan"]
        self.assertTrue(plan["target"]["gpu_available"])
        self.assertIn("GPU_VULKAN", {n["backend"] for n in plan["nodes"]})

    def test_f32_plan_claims_the_real_gpu_matmul(self) -> None:
        out = self.tmp / "tiny_f32.exyllm"
        result = compile_model(self.source, out, quant="f32")
        plan = result.manifest["plan"]
        self.assertIn("matmul", plan["kernels"])
        self.assertNotIn("matmul_f32_cpu", plan["kernels"])
        matvecs = [n for n in plan["nodes"] if n["op"] in ("linear", "lm_head")]
        self.assertTrue(matvecs)
        self.assertTrue(all(n["backend"] == "GPU_VULKAN" for n in matvecs))
        self.assertTrue(all(n["kernel"] == "matmul" for n in matvecs))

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

    def test_npu_off_does_not_embed_payloads(self) -> None:
        npu_dir = self.tmp / "npu_off"
        npu_dir.mkdir(exist_ok=True)
        (npu_dir / "seg.nnc").write_bytes(b"\x00\x00\x00\x00ENNC" + b"\x00" * 32)
        (npu_dir / "npu_segments.json").write_text(
            json.dumps({"segments": [{"name": "seg", "file": "seg.nnc"}]})
        )
        out = self.tmp / "npu_off.exyllm"
        result = compile_model(self.source, out, quant="q4_0", npu_dir=npu_dir, npu="off")
        info = read_container(out)
        self.assertIsNone(info.section("NPU0"))
        self.assertEqual(result.manifest["plan"]["npu"]["status"], "none")
        self.assertEqual(result.manifest["plan"]["npu"]["packaged_segments"], [])

    def test_tampering_is_detected(self) -> None:
        copy = self.tmp / "tampered.exyllm"
        shutil.copyfile(self.model, copy)
        raw = bytearray(copy.read_bytes())
        raw[len(raw) // 2] ^= 0x5A
        copy.write_bytes(bytes(raw))
        info = read_container(copy, verify=True)
        self.assertFalse(info.verified)
        self.assertTrue(any("SHA-256" in p or "CRC32" in p for p in info.problems))

    def test_tied_head_is_explicit_and_counted_once(self) -> None:
        tied_dir = build_tiny_hf(self.tmp / "tied_hf", tie=True, include_head=False)
        out = self.tmp / "tied.exyllm"
        result = compile_model(tied_dir, out, quant="q4_0")
        self.assertTrue(result.spec.tie_embeddings)
        self.assertEqual(result.manifest["model"]["parameters"], EXPECTED_PARAMETERS - VOCAB * DIM)
        self.assertIn("tied", " ".join(result.manifest["model"]["notes"]))

    def test_untied_missing_head_is_rejected(self) -> None:
        broken = build_tiny_hf(self.tmp / "broken_hf", tie=False, include_head=False)
        with self.assertRaises(FrontendError):
            load_hf(broken)

    def test_omitted_tie_flag_defaults_to_tied(self) -> None:
        # HuggingFace's default is true; a missing key + missing head is valid.
        inferred = build_tiny_hf(
            self.tmp / "inferred_tie", include_head=False, omit_tie=True
        )
        model = load_hf(inferred)
        self.assertTrue(model.spec.tie_embeddings)

    def test_repack_uses_actual_v3_quantization(self) -> None:
        hf = load_hf(self.source)
        v3_policy = QuantPolicy(
            body=QuantKind.Q4_0,
            embedding=QuantKind.F32,
            lm_head=QuantKind.Q4_0,
            norms=QuantKind.F32,
        )
        core, _stats = build_core_stream(hf.spec, hf.source, v3_policy)
        v3_path = self.tmp / "tiny_v3.exyllm"
        v3_path.write_bytes(core)
        tok_path = Path(str(v3_path) + ".tok")
        tok_path.write_bytes(hf.vocabulary.to_etok())

        out = self.tmp / "tiny_repacked.exyllm"
        result = repack_v3(v3_path, out, tokenizer_path=tok_path)
        manifest = result.manifest
        self.assertEqual(manifest["quant"]["body"], "q4_0")
        self.assertEqual(manifest["quant"]["embedding"], "f32")
        self.assertEqual(manifest["quant"]["lm_head"], "q4_0")
        self.assertEqual(manifest["quant"]["actual_head_q8"], False)
        self.assertIn("matvec_q4_0", set(manifest["plan"]["kernels"]))
        self.assertNotIn("matvec_q8_0", set(manifest["plan"]["kernels"]))
        self.assertEqual(manifest["integrity"]["core_sha256"], __import__("hashlib").sha256(core).hexdigest())

        cli = find_cli()
        if cli is None:
            self.skipTest("exynova_cli host binary not built; run the CMake host build")
        expected = greedy_generate(read_core(core), [1, 5, 9], 6)["token_ids"]
        self.assertEqual(cpp_token_ids(cli, out, "1,5,9", 6), expected)

    def test_gguf_end_to_end(self) -> None:
        gguf = build_tiny_gguf(self.tmp / "tiny.gguf", self.source)
        out = self.tmp / "tiny_gguf.exyllm"
        result = compile_model(gguf, out, quant="q4_0")
        manifest = result.manifest
        self.assertEqual(manifest["source"]["kind"], "gguf")
        self.assertEqual(manifest["tokenizer"]["style"], 2)
        self.assertEqual(manifest["tokenizer"]["bos_id"], 0)  # id 0 must not become 1
        self.assertEqual(manifest["tokenizer"]["eos_id"], 2)
        self.assertTrue(result.spec.tie_embeddings)
        info = read_container(out)
        self.assertTrue(info.verified)

        cli = find_cli()
        if cli is None:
            self.skipTest("exynova_cli host binary not built; run the CMake host build")
        expected = greedy_generate(read_core(info.read_section("CORE")), [1, 5, 9], 6)["token_ids"]
        self.assertEqual(cpp_token_ids(cli, out, "1,5,9", 6), expected)

    def test_gguf_q4_0_end_to_end(self) -> None:
        gguf = build_tiny_gguf(self.tmp / "tiny_q4.gguf", self.source, q4=True)
        out = self.tmp / "tiny_gguf_q4.exyllm"
        result = compile_model(gguf, out, quant="q4_0")
        self.assertTrue(result.info.verified, msg=str(result.info.problems))
        cli = find_cli()
        if cli is None:
            self.skipTest("exynova_cli host binary not built; run the CMake host build")
        expected = greedy_generate(
            read_core(read_container(out).read_section("CORE")), [1, 5, 9], 6
        )["token_ids"]
        self.assertEqual(cpp_token_ids(cli, out, "1,5,9", 6), expected)

    def test_npu_plan_is_written_and_matches_the_manifest(self) -> None:
        out = self.tmp / "tiny_npu_plan.exyllm"
        plan_path = self.tmp / "npu_plan.json"
        result = compile_model(self.source, out, quant="q4_0", npu_plan=plan_path)
        self.assertTrue(plan_path.is_file())
        plan = read_npu_plan(plan_path)
        self.assertFalse(plan["executable"])
        self.assertGreater(plan["counts"]["vendor_required"], 0)
        self.assertGreater(plan["counts"]["decomposed"], 0)
        manifest_entry = result.manifest["npu_lowering"]
        self.assertEqual(manifest_entry["counts"], plan["counts"])
        self.assertFalse(manifest_entry["executable"])
        self.assertEqual(manifest_entry["plan"], str(plan_path))

    def test_cli_q8_kv_and_mmap_advice_keep_the_tokens(self) -> None:
        gguf = build_tiny_gguf(self.tmp / "tiny_kv.gguf", self.source, q4=True)
        out = self.tmp / "tiny_kv.exyllm"
        compile_model(gguf, out, quant="q4_0")
        cli = find_cli()
        if cli is None:
            self.skipTest("exynova_cli host binary not built; run the CMake host build")
        base = cpp_token_ids(cli, out, "1,5,9", 4)
        variants = [
            ["--kv-q8"],
            ["--mmap-advice", "normal"],
            ["--mmap-advice", "sequential"],
            ["--kv-q8", "--mmap-advice", "sequential"],
        ]
        for extra in variants:
            self.assertEqual(cpp_token_ids(cli, out, "1,5,9", 4, extra=extra), base, msg=" ".join(extra))
        proc = subprocess.run(
            [str(cli), "llm", str(out), "--token-ids", "1,5,9", "4", "--backend", "cpu",
             "--kv-q8", "--mmap-advice", "sequential", "--json"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["kv_cache_quant"], "Q8_0")
        self.assertEqual(payload["mmap_advice"], "sequential")
        self.assertGreater(payload["kv_cache_bytes"], 0)

    def test_manifest_records_the_file_backed_core_emitter(self) -> None:
        out = self.tmp / "tiny_file_backed.exyllm"
        result = compile_model(self.source, out, quant="q4_0")
        emitter = result.manifest["core_emitter"]
        self.assertTrue(emitter["file_backed"])
        self.assertEqual(emitter["section_source"], "path")
        info = read_container(out)
        self.assertTrue(info.manifest["core_emitter"]["file_backed"])
        self.assertIsNotNone(info.section("CORE"))

    def test_streaming_core_matches_buffered_and_cleans_temp(self) -> None:
        hf = load_hf(self.source)
        policy = QuantPolicy.parse("q4_0")
        mem_bytes, mem_stats = build_core_stream(hf.spec, hf.source, policy)
        stream_path = self.tmp / "core_only.bin"
        with stream_path.open("wb") as handle:
            stream_stats = write_core_stream(handle, hf.spec, hf.source, policy)
        self.assertEqual(stream_path.read_bytes(), mem_bytes)
        self.assertEqual(stream_stats["core_bytes"], mem_stats["core_bytes"])
        self.assertEqual(stream_stats["core_sha256"], mem_stats["core_sha256"])
        # Compile pipeline must remove any *.core.tmp after completion.
        self.assertFalse(list(self.tmp.glob("*.core.tmp")))

    def test_split_gguf_fingerprint_covers_all_shards(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="exynova_split_fp_"))
        try:
            s1 = tmp / "m-00001-of-00002.gguf"
            s2 = tmp / "m-00002-of-00002.gguf"
            s1.write_bytes(b"GGUF-SHARD-ONE-12345")
            s2.write_bytes(b"GGUF-SHARD-TWO-67890")
            sha_a, total_a = _fingerprint_path(s1)
            sha_dir, total_dir = _fingerprint_path(tmp)
            self.assertEqual(total_a, len(s1.read_bytes()) + len(s2.read_bytes()))
            self.assertEqual((sha_a, total_a), (sha_dir, total_dir))

            s2.write_bytes(b"GGUF-SHARD-TWO-XXXXX")
            sha_b, total_b = _fingerprint_path(s1)
            self.assertEqual(total_b, total_a)
            self.assertNotEqual(sha_a, sha_b)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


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

    def test_gguf_q5_0_high_bit_layout(self) -> None:
        zero = struct.pack("<e", 1.0) + b"\x00\x00\x00\x00" + b"\x00" * 16
        np.testing.assert_allclose(dequant_ggml(zero, 6, 32), np.full(32, -16.0), rtol=0, atol=1e-6)
        high = struct.pack("<e", 1.0) + b"\xff\xff\xff\xff" + b"\x00" * 16
        np.testing.assert_allclose(dequant_ggml(high, 6, 32), np.zeros(32), rtol=0, atol=1e-6)

    def test_gguf_q4_k_scale_and_min_layout(self) -> None:
        scales = bytearray(12)
        scales[0:4] = b"\x01\x02\x03\x04"  # sc for sub-blocks 0..3
        scales[4:8] = b"\x05\x06\x07\x08"  # min for sub-blocks 0..3
        scales[8:12] = b"\x00\x00\x00\x00"
        qs = bytes([0xFF] * 32 + [0x00] * 32 + [0xFF] * 32 + [0x00] * 32)
        block = struct.pack("<e", 1.0) + struct.pack("<e", 0.5) + bytes(scales) + qs
        decoded = dequant_ggml(block, 12, 256)
        # span 0: low nibbles 15 with sc=1,min=5; high nibbles 15 with sc=2,min=6
        np.testing.assert_allclose(decoded[:32], 15 - 2.5, rtol=0, atol=1e-6)
        np.testing.assert_allclose(decoded[32:64], 30 - 3.0, rtol=0, atol=1e-6)
        # span 1: qs is zero, so values are just the negative minima
        np.testing.assert_allclose(decoded[64:96], -3.5, rtol=0, atol=1e-6)
        np.testing.assert_allclose(decoded[96:128], -4.0, rtol=0, atol=1e-6)
        # sub-blocks 4..7 have zero scale and min, so every value is zero
        np.testing.assert_allclose(decoded[128:], 0.0, rtol=0, atol=1e-6)

    def test_gguf_q6_k_nibbles_and_sign_bias(self) -> None:
        ql = bytes([0x00] * 128)
        qh = bytes([0xFF] * 64)
        scales = bytes([1] * 16)
        block = ql + qh + scales + struct.pack("<e", 2.0)
        decoded = dequant_ggml(block, 14, 256)
        np.testing.assert_allclose(decoded, np.full(256, 32.0), rtol=0, atol=1e-6)

    def test_gguf_unsupported_k_quant_is_rejected(self) -> None:
        with self.assertRaises(FrontendError) as ctx:
            dequant_ggml(b"\x00" * 176, 13, 256)  # Q5_K
        self.assertIn("Q5_K", str(ctx.exception))
        with self.assertRaises(FrontendError):
            dequant_ggml(b"\x00" * 144, 12, 128)  # count not a multiple of 256

    def test_tied_output_probe_distinguishes_duplicated_weights(self) -> None:
        rng = np.random.default_rng(11)
        base = rng.normal(0, 0.02, (16, 32)).astype(np.float32)

        class FakeSource:
            def __init__(self, output):
                self.output = output

            def shape(self, name):
                return (16, 32)

            def load_rows(self, name, rows):
                data = base if name == "embed" else self.output
                return data[rows]

        self.assertTrue(_gguf_output_is_tied(FakeSource(base.copy()), "embed", "out"))
        self.assertFalse(_gguf_output_is_tied(FakeSource(rng.normal(0, 0.02, (16, 32))), "embed", "out"))

    def test_sharded_gguf_requires_every_sibling(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="exynova_shard_test_"))
        try:
            first = tmp / "model-00001-of-00002.gguf"
            first.write_bytes(b"")
            with self.assertRaises(FrontendError) as ctx:
                _shard_paths(first)
            self.assertIn("incomplete", str(ctx.exception))
            (tmp / "model-00002-of-00002.gguf").write_bytes(b"")
            paths = _shard_paths(first)
            self.assertEqual([p.name for p in paths], [first.name, "model-00002-of-00002.gguf"])
            self.assertEqual([p.name for p in _shard_paths(tmp)], [first.name, "model-00002-of-00002.gguf"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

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
            (tmp / "unigram.json").write_text(json.dumps({"model": {"type": "Unigram", "vocab": []}}))
            with self.assertRaises(ValueError):
                from_hf_tokenizer_json(tmp / "unigram.json", 8, 0, 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
