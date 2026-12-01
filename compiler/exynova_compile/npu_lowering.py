"""Honest lowering of the ExyNova IR to the Samsung ENN NPU.

The S5E8855 exposes ``/dev/vertex10`` and the public ``ENN`` runtime accepts
TFLite/ENNC graphs, but the only compiler that turns matmul-heavy graphs into
an executable ``ENN_NPU`` blob is the closed ``nncontainer-gen`` (NCP v26).  This
module therefore does the part that *is* possible without that binary:

* it lowers every op it can express in standard TFLite/ENN builtins
  (RMSNorm -> MUL/MEAN/RSQRT, RoPE -> SLICE/NEG/CONCAT/MUL, SwiGLU ->
  LOGISTIC/MUL, embedding -> GATHER, ...);
* it marks every matrix multiplication and the fused attention kernel as
  ``vendor_required`` instead of pretending the NPU can run them;
* it writes that plan as JSON with the exact TFLite operator ids so a licensed
  ``nncontainer-gen`` run can be verified against it later.

``require_executable=True`` is the honest guard: it raises instead of returning
a plan whose ``executable`` flag is false, so no caller can silently ship a
"NPU model" that is only a plan.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ir import Graph, Node, Op

# TFLite builtin operator ids (the same table tools/model_to_nnc.py reports on).
TFLITE_OPS: dict[str, int] = {
    "ADD": 0,
    "AVERAGE_POOL_2D": 1,
    "CONCATENATION": 2,
    "CONV_2D": 3,
    "DEPTHWISE_CONV_2D": 4,
    "DEQUANTIZE": 6,
    "EMBEDDING_LOOKUP": 7,
    "FLOOR": 8,
    "FULLY_CONNECTED": 9,
    "LOGISTIC": 14,
    "MUL": 18,
    "RELU": 19,
    "RESHAPE": 22,
    "SOFTMAX": 25,
    "SUB": 42,
    "PAD": 34,
    "TRANSPOSE": 39,
    "MEAN": 40,
    "NEG": 59,
    "SLICE": 65,
    "RSQRT": 76,
    "TOPK_V2": 48,
    "EXP": 47,
    "GATHER": 36,
    "MAXIMUM": 55,
    "SILU": 89,
}


class NpuLoweringError(RuntimeError):
    """Raised when executable NPU output is required but cannot be produced."""


@dataclass
class LoweredOp:
    source: str
    op: str
    layer: int
    status: str  # decomposed | vendor_required | metadata
    steps: list[dict[str, Any]] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "op": self.op,
            "layer": self.layer,
            "status": self.status,
            "steps": self.steps,
            "reason": self.reason,
        }


@dataclass
class NpuPlan:
    model: str
    ops: list[LoweredOp]
    executable: bool
    reason: str
    vendor_compiler: str = "nncontainer-gen (NCP v26)"
    device: str = "/dev/vertex10"

    def to_dict(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for op in self.ops:
            counts[op.status] = counts.get(op.status, 0) + 1
        return {
            "format": "exynova-npu-plan-1",
            "model": self.model,
            "device": self.device,
            "vendor_compiler": self.vendor_compiler,
            "executable": self.executable,
            "reason": self.reason,
            "counts": counts,
            "ops": [op.to_dict() for op in self.ops],
        }


def _step(name: str, **attrs: Any) -> dict[str, Any]:
    step: dict[str, Any] = {"op": name, "op_id": TFLITE_OPS.get(name)}
    step.update(attrs)
    return step


def lower_node(node: Node) -> LoweredOp:
    """Lower one IR node to standard builtins or mark it vendor-required."""

    if node.op is Op.RMSNORM:
        return LoweredOp(
            source=node.name,
            op=node.op.value,
            layer=node.layer,
            status="decomposed",
            reason="RMSNorm is elementwise: x * rsqrt(mean(x^2) + eps) * gamma",
            steps=[
                _step("MUL", note="x * x"),
                _step("MEAN", axes="last"),
                _step("ADD", note="+ eps"),
                _step("RSQRT"),
                _step("MUL", note="x * rsqrt(mean(x^2) + eps)"),
                _step("MUL", note="* gamma"),
            ],
        )
    if node.op is Op.ROPE:
        return LoweredOp(
            source=node.name,
            op=node.op.value,
            layer=node.layer,
            status="decomposed",
            reason="RoPE is slice/negate/concat plus two elementwise multiplies",
            steps=[
                _step("SLICE", note="rotate_half(x)"),
                _step("NEG", note="-x2"),
                _step("CONCATENATION", note="[-x2, x1]"),
                _step("MUL", note="* cos"),
                _step("MUL", note="rotate_half * sin"),
                _step("ADD", note="rope(x)"),
            ],
        )
    if node.op in (Op.SWIGLU, Op.SILU_MUL):
        return LoweredOp(
            source=node.name,
            op=node.op.value,
            layer=node.layer,
            status="decomposed",
            reason="SwiGLU is sigmoid(gate) * gate * up",
            steps=[
                _step("LOGISTIC", note="sigmoid(gate)"),
                _step("MUL", note="gate * sigmoid(gate)"),
                _step("MUL", note="silu(gate) * up"),
            ],
        )
    if node.op is Op.ADD:
        return LoweredOp(
            source=node.name,
            op=node.op.value,
            layer=node.layer,
            status="decomposed",
            reason="residual add is a single ADD",
            steps=[_step("ADD")],
        )
    if node.op is Op.EMBED:
        return LoweredOp(
            source=node.name,
            op=node.op.value,
            layer=node.layer,
            status="decomposed",
            reason="embedding row lookup is GATHER(axis=0)",
            steps=[_step("GATHER", note="embedding[token]")],
        )
    if node.op in (Op.LINEAR, Op.LM_HEAD, Op.ATTENTION):
        return LoweredOp(
            source=node.name,
            op=node.op.value,
            layer=node.layer,
            status="vendor_required",
            reason=(
                "TFLite FULLY_CONNECTED exists, but emitting an executable "
                "ENN_NPU matmul/attention blob requires the closed "
                "nncontainer-gen (NCP v26); this plan keeps the shapes and the "
                "exact standard op ids so a licensed run can be diffed against it"
            ),
            steps=[_step("FULLY_CONNECTED" if node.op is not Op.ATTENTION else "FULLY_CONNECTED")],
        )
    return LoweredOp(
        source=node.name,
        op=node.op.value,
        layer=node.layer,
        status="metadata",
        reason=f"no ENN lowering is known for {node.op.value}",
        steps=[],
    )


def plan_npu_lowering(
    graph: Graph,
    *,
    model: str = "exynova",
    require_executable: bool = False,
) -> NpuPlan:
    """Lower a whole graph and return an honest plan (or raise if executable is required)."""

    lowered = [lower_node(node) for node in graph.nodes]
    vendor = sum(1 for op in lowered if op.status == "vendor_required")
    if vendor:
        reason = (
            f"{vendor} of {len(lowered)} ops are matmul/attention and stay "
            "vendor_required without a licensed nncontainer-gen (NCP v26)"
        )
    else:
        reason = "every op is decomposed into standard TFLite/ENN builtins"
    plan = NpuPlan(model=model, ops=lowered, executable=False, reason=reason)
    if require_executable:
        raise NpuLoweringError(
            "refusing to pretend an executable ENN_NPU model exists: "
            f"{reason}. Provide a licensed nncontainer-gen run and diff its "
            "operator graph against this plan."
        )
    return plan


def write_npu_plan(plan: NpuPlan, path: str | Path) -> dict[str, Any]:
    """Write the plan as JSON and return the serialised object."""

    data = plan.to_dict()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return data


def read_npu_plan(path: str | Path) -> dict[str, Any]:
    """Read a plan back and fail loudly if it is not the expected format."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != "exynova-npu-plan-1":
        raise NpuLoweringError(f"{path}: unexpected plan format {data.get('format')!r}")
    for op in data.get("ops", []):
        if op.get("status") not in ("decomposed", "vendor_required", "metadata"):
            raise NpuLoweringError(f"{path}: invalid op status {op.get('status')!r}")
    return data
