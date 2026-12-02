#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Teacher -> student distillation for the ExyNova NPU/ONNX path.

The A56 cannot run a 4B teacher on the NPU. It can run a *distilled* student:
a compact MLP (or a small classifier head) trained to imitate a teacher's
soft logits, then quantized to INT8 and packaged as an ``.exynn`` plan.

This script is deliberately dependency-light: numpy only, no torch, no
``onnx``, no ``onnxruntime``. The ONNX graph is written with the protobuf
encoder in :mod:`compiler.exynova_compile.onnx_bridge` and re-parsed with the
same reader; onnxruntime parity is therefore **not** claimed (it is not
installed in this environment and the report says so).

Loss
----
``loss = T^2 * KL( softmax(teacher/T) || softmax(student/T) ) + alpha * MSE(student, teacher)``

Both terms are computed on real arrays every epoch. Accuracy is the fraction of
samples where the student and the teacher agree on the argmax class.

Examples
--------
    python tools/training/distill_to_npu.py --out-dir local_artifacts/distill/demo
    python tools/training/distill_to_npu.py --teacher-jsonl teacher.jsonl --epochs 40
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler.exynova_compile.onnx_bridge import (  # noqa: E402
    OnnxError,
    build_plan,
    encode_model,
    encode_node,
    encode_tensor,
    encode_value_info,
    read_onnx,
    write_exynn_plan,
)


@dataclass
class DistillConfig:
    input_dim: int = 32
    hidden_dim: int = 64
    classes: int = 8
    samples: int = 512
    epochs: int = 24
    batch_size: int = 32
    learning_rate: float = 3e-3
    temperature: float = 2.0
    alpha: float = 0.5
    seed: int = 7

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainReport:
    config: dict[str, Any]
    teacher: str
    dataset_sha256: str
    epochs: list[dict[str, float]] = field(default_factory=list)
    initial_loss: float = 0.0
    final_loss: float = 0.0
    final_agreement: float = 0.0
    quant_max_abs_err: float = 0.0
    quant_mean_abs_err: float = 0.0
    onnx_sha256: str = ""
    onnx_reparsed: bool = False
    onnx_opset: int = 0
    onnx_nodes: int = 0
    exynn_path: str = ""
    exynn_npu_structural_share: float = 0.0
    onnxruntime_parity: str = "not_run (onnxruntime is not installed)"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Teacher
# ---------------------------------------------------------------------------

def synthetic_teacher(input_dim: int, classes: int, seed: int = 1234) -> np.ndarray:
    """Deterministic 2-layer teacher weight set (no external checkpoint)."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, 1.0 / np.sqrt(input_dim), size=(input_dim, 16)).astype(np.float32)
    b1 = rng.normal(0.0, 0.05, size=(16,)).astype(np.float32)
    w2 = rng.normal(0.0, 1.0 / np.sqrt(16), size=(16, classes)).astype(np.float32)
    b2 = rng.normal(0.0, 0.05, size=(classes,)).astype(np.float32)
    return np.concatenate([w1.reshape(-1), b1, w2.reshape(-1), b2])


def teacher_logits(x: np.ndarray, weights: np.ndarray, classes: int) -> np.ndarray:
    input_dim = x.shape[1]
    w1_end = input_dim * 16
    b1_end = w1_end + 16
    w2_end = b1_end + 16 * classes
    w1 = weights[:w1_end].reshape(input_dim, 16)
    b1 = weights[w1_end:b1_end]
    w2 = weights[b1_end:w2_end].reshape(16, classes)
    b2 = weights[w2_end : w2_end + classes]
    hidden = np.maximum(x @ w1 + b1, 0.0)
    return hidden @ w2 + b2


def load_teacher_jsonl(path: Path, input_dim: int, classes: int) -> tuple[np.ndarray, np.ndarray]:
    xs: list[list[float]] = []
    logits: list[list[float]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if "x" not in obj or "logits" not in obj:
            raise ValueError(f"{path}:{line_no}: expected keys 'x' and 'logits'")
        x = [float(v) for v in obj["x"]]
        z = [float(v) for v in obj["logits"]]
        if len(x) != input_dim:
            raise ValueError(f"{path}:{line_no}: x has {len(x)} values, expected {input_dim}")
        if len(z) != classes:
            raise ValueError(f"{path}:{line_no}: logits has {len(z)} values, expected {classes}")
        xs.append(x)
        logits.append(z)
    if not xs:
        raise ValueError(f"{path}: no samples")
    return np.asarray(xs, dtype=np.float32), np.asarray(logits, dtype=np.float32)


# ---------------------------------------------------------------------------
# Student
# ---------------------------------------------------------------------------

def init_student(cfg: DistillConfig) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(cfg.seed)
    def dense(fan_in: int, fan_out: int) -> np.ndarray:
        return (rng.normal(0.0, 1.0 / np.sqrt(fan_in), size=(fan_in, fan_out))).astype(np.float32)
    return {
        "W1": dense(cfg.input_dim, cfg.hidden_dim),
        "b1": np.zeros(cfg.hidden_dim, dtype=np.float32),
        "W2": dense(cfg.hidden_dim, cfg.hidden_dim),
        "b2": np.zeros(cfg.hidden_dim, dtype=np.float32),
        "W3": dense(cfg.hidden_dim, cfg.classes),
        "b3": np.zeros(cfg.classes, dtype=np.float32),
    }


def forward(params: dict[str, np.ndarray], x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    h1 = x @ params["W1"] + params["b1"]
    a1 = np.maximum(h1, 0.0)
    h2 = a1 @ params["W2"] + params["b2"]
    a2 = np.maximum(h2, 0.0)
    logits = a2 @ params["W3"] + params["b3"]
    cache = {"x": x, "h1": h1, "a1": a1, "h2": h2, "a2": a2}
    return logits, cache


def backward(params: dict[str, np.ndarray], cache: dict[str, np.ndarray],
             grad_logits: np.ndarray) -> dict[str, np.ndarray]:
    grads: dict[str, np.ndarray] = {}
    grads["W3"] = cache["a2"].T @ grad_logits
    grads["b3"] = grad_logits.sum(axis=0)
    grad_a2 = grad_logits @ params["W3"].T
    grad_h2 = grad_a2 * (cache["h2"] > 0.0)
    grads["W2"] = cache["a1"].T @ grad_h2
    grads["b2"] = grad_h2.sum(axis=0)
    grad_a1 = grad_h2 @ params["W2"].T
    grad_h1 = grad_a1 * (cache["h1"] > 0.0)
    grads["W1"] = cache["x"].T @ grad_h1
    grads["b1"] = grad_h1.sum(axis=0)
    return grads


def _log_softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - z.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def distillation_loss(student_logits: np.ndarray, teacher: np.ndarray,
                      temperature: float, alpha: float) -> tuple[float, np.ndarray]:
    batch = student_logits.shape[0]
    teacher_scaled = _log_softmax(teacher / temperature)
    student_scaled = _log_softmax(student_logits / temperature)
    teacher_probs = np.exp(teacher_scaled)
    kl = float(np.sum(teacher_probs * (teacher_scaled - student_scaled)) / batch)
    mse = float(np.mean((student_logits - teacher) ** 2))
    loss = temperature * temperature * kl + alpha * mse
    grad = (np.exp(student_scaled) - teacher_probs) * temperature / batch
    grad += alpha * 2.0 * (student_logits - teacher) / student_logits.size
    return float(loss), grad.astype(np.float32)


class Adam:
    def __init__(self, params: dict[str, np.ndarray], lr: float,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        correction1 = 1.0 - self.beta1 ** self.t
        correction2 = 1.0 - self.beta2 ** self.t
        for key, grad in grads.items():
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * (grad * grad)
            m_hat = self.m[key] / correction1
            v_hat = self.v[key] / correction2
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def train(cfg: DistillConfig, x: np.ndarray, teacher: np.ndarray,
          on_epoch: Any = None) -> tuple[dict[str, np.ndarray], TrainReport]:
    params = init_student(cfg)
    optimiser = Adam(params, cfg.learning_rate)
    rng = np.random.default_rng(cfg.seed + 1)
    report = TrainReport(config=cfg.to_json(), teacher="synthetic",
                         dataset_sha256=hashlib.sha256(x.tobytes() + teacher.tobytes()).hexdigest())
    for epoch in range(cfg.epochs):
        order = rng.permutation(x.shape[0])
        total_loss = 0.0
        total_seen = 0
        for start in range(0, x.shape[0], cfg.batch_size):
            batch_idx = order[start : start + cfg.batch_size]
            batch_x = x[batch_idx]
            batch_t = teacher[batch_idx]
            logits, cache = forward(params, batch_x)
            loss, grad = distillation_loss(logits, batch_t, cfg.temperature, cfg.alpha)
            grads = backward(params, cache, grad)
            optimiser.step(params, grads)
            total_loss += loss * batch_x.shape[0]
            total_seen += batch_x.shape[0]
        train_logits, _ = forward(params, x)
        agreement = float(np.mean(train_logits.argmax(axis=1) == teacher.argmax(axis=1)))
        record = {
            "epoch": float(epoch + 1),
            "loss": round(total_loss / max(total_seen, 1), 6),
            "agreement": round(agreement, 6),
        }
        report.epochs.append(record)
        if epoch == 0:
            report.initial_loss = record["loss"]
        report.final_loss = record["loss"]
        report.final_agreement = agreement
        if on_epoch is not None:
            on_epoch(record)
    return params, report


# ---------------------------------------------------------------------------
# Quantization and export
# ---------------------------------------------------------------------------

def quantize_int8_per_row(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, float, float]:
    """Symmetric per-output-row INT8. Returns (q, scales, max_err, mean_err)."""
    if weight.ndim != 2:
        raise ValueError("quantize_int8_per_row expects a 2-D weight")
    absmax = np.max(np.abs(weight), axis=1, keepdims=True)
    scales = np.where(absmax > 0, absmax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(weight / scales), -127, 127).astype(np.int8)
    dequant = q.astype(np.float32) * scales
    err = np.abs(dequant - weight)
    return q, scales.reshape(-1), int(q.size), float(err.max()), float(err.mean())


def _quant_all(params: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    qweights: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {}
    max_err = 0.0
    weighted_err = 0.0
    total = 0
    for name in ("W1", "W2", "W3"):
        weight = params[name]
        q, scales, count, mx, mean = quantize_int8_per_row(weight)
        qweights[name] = q
        qweights[name + "_scales"] = scales
        metadata[name] = {
            "shape": list(weight.shape),
            "elements": count,
            "max_abs_err": round(mx, 8),
            "mean_abs_err": round(mean, 8),
            "scale_min": float(scales.min()),
            "scale_max": float(scales.max()),
        }
        max_err = max(max_err, mx)
        weighted_err += mean * count
        total += count
    for name in ("b1", "b2", "b3"):
        qweights[name] = params[name].astype(np.float32)
    metadata["max_abs_err"] = round(max_err, 8)
    metadata["mean_abs_err"] = round(weighted_err / max(total, 1), 8)
    return qweights, metadata


def export_onnx(params: dict[str, np.ndarray], cfg: DistillConfig, path: Path) -> bytes:
    initializers = [
        encode_tensor("W1", params["W1"]),
        encode_tensor("b1", params["b1"]),
        encode_tensor("W2", params["W2"]),
        encode_tensor("b2", params["b2"]),
        encode_tensor("W3", params["W3"]),
        encode_tensor("b3", params["b3"]),
    ]
    nodes = [
        encode_node("MatMul", ["input", "W1"], ["h1"], "fc1"),
        encode_node("Add", ["h1", "b1"], ["h1b"], "bias1"),
        encode_node("Relu", ["h1b"], ["a1"], "relu1"),
        encode_node("MatMul", ["a1", "W2"], ["h2"], "fc2"),
        encode_node("Add", ["h2", "b2"], ["h2b"], "bias2"),
        encode_node("Relu", ["h2b"], ["a2"], "relu2"),
        encode_node("MatMul", ["a2", "W3"], ["logits"], "fc3"),
        encode_node("Add", ["logits", "b3"], ["z"], "bias3"),
        encode_node("Softmax", ["z"], ["probs"], "softmax", {"axis": -1}),
    ]
    # Fixed batch 1: the NPU raster is static, and a distilled router serves one
    # request at a time. Dynamic batch would force the whole graph onto GPU/CPU.
    raw = encode_model(
        "exynova_distilled_student",
        nodes,
        initializers,
        [encode_value_info("input", [1, cfg.input_dim])],
        [encode_value_info("z", [1, cfg.classes]), encode_value_info("probs", [1, cfg.classes])],
        opset=17,
        producer="exynova-distill",
    )
    path.write_bytes(raw)
    return raw


def export_bundle(params: dict[str, np.ndarray], cfg: DistillConfig, report: TrainReport,
                  out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    qweights, quant_meta = _quant_all(params)
    npz_path = out_dir / "student_int8.npz"
    np.savez_compressed(npz_path, **qweights)
    report.quant_max_abs_err = float(quant_meta["max_abs_err"])
    report.quant_mean_abs_err = float(quant_meta["mean_abs_err"])

    onnx_path = out_dir / "student.onnx"
    raw = export_onnx(params, cfg, onnx_path)
    report.onnx_sha256 = hashlib.sha256(raw).hexdigest()

    # Verify with our own reader (onnxruntime is not installed).
    model = read_onnx(onnx_path)
    report.onnx_reparsed = True
    report.onnx_opset = model.opset_version
    report.onnx_nodes = len(model.nodes)
    if model.opset_version != 17:
        raise OnnxError(f"exported ONNX has opset {model.opset_version}, expected 17")
    if [n.op_type for n in model.nodes] != [
        "MatMul", "Add", "Relu", "MatMul", "Add", "Relu", "MatMul", "Add", "Softmax"
    ]:
        raise OnnxError("exported ONNX node sequence is not the expected MLP")
    if len(model.initializers) != 6:
        raise OnnxError("exported ONNX must carry six initializers")

    plan = build_plan(model)
    exynn_path = out_dir / "student.exynn"
    write_exynn_plan(plan, exynn_path)
    report.exynn_path = str(exynn_path)
    report.exynn_npu_structural_share = float(plan["summary"]["npu_structural_flop_share"])

    (out_dir / "student_quant.json").write_text(
        json.dumps(quant_meta, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "train_report.json").write_text(
        json.dumps(report.to_json(), indent=2) + "\n", encoding="utf-8"
    )
    return {
        "npz": str(npz_path),
        "onnx": str(onnx_path),
        "exynn": str(exynn_path),
        "quant": quant_meta,
        "report": report.to_json(),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def run_distillation(cfg: DistillConfig, out_dir: Path, teacher_jsonl: str = "",
                     verbose: bool = True) -> dict[str, Any]:
    teacher_weights = synthetic_teacher(cfg.input_dim, cfg.classes)
    teacher_name = "synthetic-2layer"
    rng = np.random.default_rng(cfg.seed)
    if teacher_jsonl:
        x, teacher = load_teacher_jsonl(Path(teacher_jsonl), cfg.input_dim, cfg.classes)
        teacher_name = str(teacher_jsonl)
    else:
        x = rng.normal(0.0, 1.0, size=(cfg.samples, cfg.input_dim)).astype(np.float32)
        teacher = teacher_logits(x, teacher_weights, cfg.classes)
    if x.shape[0] < cfg.batch_size:
        cfg.batch_size = max(1, x.shape[0])

    def log_epoch(record: dict[str, float]) -> None:
        if verbose:
            print(
                f"epoch {int(record['epoch']):>3}/{cfg.epochs}  "
                f"loss={record['loss']:.5f}  agreement={record['agreement']:.3f}"
            )

    params, report = train(cfg, x, teacher, log_epoch)
    report.teacher = teacher_name
    bundle = export_bundle(params, cfg, report, out_dir)
    if verbose:
        print(
            f"student: {cfg.input_dim}->{cfg.hidden_dim}->{cfg.hidden_dim}->{cfg.classes}  "
            f"initial_loss={report.initial_loss:.5f} final_loss={report.final_loss:.5f} "
            f"agreement={report.final_agreement:.3f}"
        )
        print(
            f"INT8 max_abs_err={report.quant_max_abs_err:.6f} "
            f"mean_abs_err={report.quant_mean_abs_err:.6f}"
        )
        print(
            f"ONNX {bundle['onnx']} opset={report.onnx_opset} nodes={report.onnx_nodes} "
            f"sha256={report.onnx_sha256[:16]}…"
        )
        print(f"plan {bundle['exynn']} NPU-structural share={report.exynn_npu_structural_share:.1%}")
        print("onnxruntime parity: not run (onnxruntime is not installed)")
    return bundle


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Distill a teacher into a compact INT8 ONNX student")
    parser.add_argument("--out-dir", default="local_artifacts/distill/student")
    parser.add_argument("--teacher-jsonl", default="", help='JSONL with {"x":[...],"logits":[...]}')
    parser.add_argument("--input-dim", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--classes", type=int, default=8)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    cfg = DistillConfig(
        input_dim=args.input_dim,
        hidden_dim=args.hidden,
        classes=args.classes,
        samples=args.samples,
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        temperature=args.temperature,
        alpha=args.alpha,
        seed=args.seed,
    )
    try:
        bundle = run_distillation(cfg, Path(args.out_dir), args.teacher_jsonl, verbose=not args.json)
    except (OnnxError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(bundle, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
