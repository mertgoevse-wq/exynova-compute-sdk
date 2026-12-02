"""Honest lowering of the ExyNova IR to the Samsung ENN NPU.

The S5E8855 exposes ``/dev/vertex10`` and the public ``ENN`` runtime accepts
TFLite/ENNC graphs, but the only compiler that turns matmul-heavy graphs into
an executable ``ENN_NPU`` blob is the closed ``nncontainer-gen`` (NCP v26).  This
module therefore does the part that *is* possible without that binary:

* it lowers every op it can express in standard TFLite/ENN builtins
  (RMSNorm -> MUL/MEAN/ADD/RSQRT, RoPE -> SLICE/NEG/CONCAT/MUL, SwiGLU ->
  LOGISTIC/MUL, embedding -> GATHER, residual -> ADD);
* it marks every matrix multiplication and the fused attention kernel as
  ``vendor_required`` instead of pretending the NPU can run them;
* it writes that plan as JSON with the exact TFLite operator ids and the real
  tensor names/shapes so a licensed ``nncontainer-gen`` run can be diffed
  against it later.

``require_executable=True`` is the honest guard: it raises instead of returning
a plan whose ``executable`` flag is false.  ``read_npu_plan()`` additionally
refuses any file that declares itself executable, so a hand-edited plan cannot
smuggle a fake "NPU model" past the readers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ir import Graph, Node, Op

# Only the operators this module actually emits, with their stable TFLite ids.
TFLITE_OPS: dict[str, int] = {
    "ADD": 0,
    "CONCATENATION": 2,
    "FULLY_CONNECTED": 9,
    "LOGISTIC": 14,
    "MUL": 18,
    "GATHER": 36,
    "MEAN": 40,
    "NEG": 59,
    "SLICE": 65,
    "RSQRT": 74,
}

PLAN_FORMAT = "exynova-npu-plan-1"
VENDOR_COMPILER = "nncontainer-gen (NCP v26)"
DEVICE = "/dev/vertex10"


class NpuLoweringError(RuntimeError):
    """Raised when executable NPU output is required but cannot be produced."""


@dataclass
class LoweredOp:
    source: str
    op: str
    layer: int
    inputs: list[str]
    outputs: list[str]
    status: str  # decomposed | vendor_required | metadata
    steps: list[dict[str, Any]] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "op": self.op,
            "layer": self.layer,
            "inputs": self.inputs,
            "outputs": self.outputs,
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
    device: str = DEVICE
    vendor_compiler: str = VENDOR_COMPILER

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for op in self.ops:
            counts[op.status] = counts.get(op.status, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": PLAN_FORMAT,
            "model": self.model,
            "device": self.device,
            "vendor_compiler": self.vendor_compiler,
            "executable": self.executable,
            "reason": self.reason,
            "counts": self.counts(),
            "ops": [op.to_dict() for op in self.ops],
        }


def _step(name: str, **attrs: Any) -> dict[str, Any]:
    step: dict[str, Any] = {"op": name, "op_id": TFLITE_OPS[name]}
    step.update(attrs)
    return step


def _lowered(
    node: Node,
    status: str,
    reason: str,
    steps: list[dict[str, Any]],
) -> LoweredOp:
    return LoweredOp(
        source=node.name,
        op=node.op.value,
        layer=node.layer,
        inputs=list(node.inputs),
        outputs=list(node.outputs),
        status=status,
        steps=steps,
        reason=reason,
    )


def lower_node(node: Node) -> LoweredOp:
    """Lower one IR node to standard builtins or mark it vendor-required."""

    if node.op is Op.RMSNORM:
        return _lowered(
            node,
            "decomposed",
            "RMSNorm is elementwise: x * rsqrt(mean(x^2) + eps) * gamma",
            [
                _step("MUL", note="x * x"),
                _step("MEAN", axes="last"),
                _step("ADD", note="+ eps"),
                _step("RSQRT"),
                _step("MUL", note="x * rsqrt(mean(x^2) + eps)"),
                _step("MUL", note="* gamma"),
            ],
        )
    if node.op is Op.ROPE:
        return _lowered(
            node,
            "decomposed",
            "RoPE is slice/negate/concat plus two elementwise multiplies",
            [
                _step("SLICE", note="rotate_half(x)"),
                _step("NEG", note="-x2"),
                _step("CONCATENATION", note="[-x2, x1]"),
                _step("MUL", note="* cos"),
                _step("MUL", note="rotate_half * sin"),
                _step("ADD", note="rope(x)"),
            ],
        )
    if node.op in (Op.SWIGLU, Op.SILU_MUL):
        return _lowered(
            node,
            "decomposed",
            "SwiGLU is sigmoid(gate) * gate * up",
            [
                _step("LOGISTIC", note="sigmoid(gate)"),
                _step("MUL", note="gate * sigmoid(gate)"),
                _step("MUL", note="silu(gate) * up"),
            ],
        )
    if node.op is Op.ADD:
        return _lowered(node, "decomposed", "residual add is a single ADD", [_step("ADD")])
    if node.op is Op.EMBED:
        return _lowered(
            node,
            "decomposed",
            "embedding row lookup is GATHER(axis=0)",
            [_step("GATHER", note="embedding[token]")],
        )
    if node.op in (Op.LINEAR, Op.LM_HEAD, Op.ATTENTION):
        return _lowered(
            node,
            "vendor_required",
            "TFLite FULLY_CONNECTED exists, but emitting an executable "
            "ENN_NPU matmul/attention blob requires the closed "
            "nncontainer-gen (NCP v26); the plan keeps shapes and exact "
            "standard op ids so a licensed run can be diffed against it",
            [_step("FULLY_CONNECTED")],
        )
    return _lowered(node, "metadata", f"no ENN lowering is known for {node.op.value}", [])


def plan_npu_lowering(
    graph: Graph,
    *,
    model: str = "exynova",
    require_executable: bool = False,
) -> NpuPlan:
    """Lower a whole graph and return an honest plan (or raise)."""

    lowered = [lower_node(node) for node in graph.nodes]
    vendor = sum(1 for op in lowered if op.status == "vendor_required")
    if vendor:
        reason = (
            f"{vendor} of {len(lowered)} ops are matmul/attention and stay "
            f"vendor_required without a licensed {VENDOR_COMPILER}"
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
    """Read a plan back and fail loudly on a forged or malformed file."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != PLAN_FORMAT:
        raise NpuLoweringError(f"{path}: unexpected plan format {data.get('format')!r}")
    if data.get("executable") is not False:
        raise NpuLoweringError(
            f"{path}: a lowering plan cannot declare itself executable "
            "(only a verified vendor run may upgrade a plan)"
        )
    ops = data.get("ops")
    if not isinstance(ops, list) or not ops:
        raise NpuLoweringError(f"{path}: plan has no ops; an empty plan proves nothing")
    counted: dict[str, int] = {}
    for op in ops:
        status = op.get("status")
        if status not in ("decomposed", "vendor_required", "metadata"):
            raise NpuLoweringError(f"{path}: invalid op status {status!r}")
        counted[status] = counted.get(status, 0) + 1
    if data.get("counts") != counted:
        raise NpuLoweringError(
            f"{path}: counts {data.get('counts')!r} do not match the ops {counted!r}"
        )
    return data
