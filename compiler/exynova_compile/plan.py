"""Execution planning: op -> backend/kernel placement and NPU segment packaging.

The plan is compiled from the IR, not guessed: it records the backend and the
runtime kernel entry point for every node, groups contiguous nodes into
segments, counts weight-matvec FLOPs, and records the exact NPU status with its
evidence.  Kernel names and thresholds mirror ``LlmEngine``/Vulkan dispatch
(e.g. Q4_0 uses Wave64 tiling only for output width ``M >= 1536``); the plan is
stored in the container and reported by ``exynova_cli package``.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

from .ir import Graph, Op
from .quant import QuantKind

# Quantizations the Vulkan backend has a real matvec kernel for.
GPU_QUANTS = frozenset({QuantKind.Q4_0, QuantKind.Q8_0, QuantKind.F16, QuantKind.F32})

BACKEND_ENUM = {
    "CPU_REFERENCE": 0,
    "CPU_NEON": 1,
    "GPU_VULKAN": 2,
    "NPU_ENN": 5,
}

MODE_ENUM = {
    "cpu": 0,
    "gpu": 1,
    "npu": 2,
    "auto": 3,
    "hybrid": 4,
}

NPU_STATUS_ENUM = {"none": 0, "ready": 1, "blocked": 2, "packaged": 3}


@dataclass
class TargetProfile:
    name: str
    soc: str
    gpu: str
    npu: str
    has_gpu: bool
    npu_status: str = "off"
    npu_reason: str = "target has no NPU backend"

    @staticmethod
    def a56(gpu_available: bool = True, npu_status: str = "blocked") -> "TargetProfile":
        return TargetProfile(
            name="sm-a566b",
            soc="S5E8855 (Exynos 1580)",
            gpu="Samsung Xclipse 540 (Vulkan 1.3, SPIR-V)",
            npu="Samsung ENN 2.3.30 / vertex10",
            has_gpu=gpu_available,
            npu_status=npu_status,
            npu_reason=(
                "ENN runtime present but EnnInitialize returned ENN_RET_FAILED(1) on the connected A56; "
                "NNAPI exposes only the CPU reference device (0 accelerators). NPU segments can be "
                "packaged from vendor-compiled .nnc files, but no public NCP v26 compiler exists "
                "off-device, so transformer graphs cannot be lowered to the NPU yet."
            ),
        )

    @staticmethod
    def host(gpu_available: bool) -> "TargetProfile":
        return TargetProfile(
            name="host",
            soc="host",
            gpu="Vulkan device (if present)" if gpu_available else "none",
            npu="none",
            has_gpu=gpu_available,
            npu_status="none",
            npu_reason="Host target has no NPU backend; NPU segments are packaged but not executed.",
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "target": self.name,
            "soc": self.soc,
            "gpu": self.gpu,
            "npu": self.npu,
            "gpu_available": self.has_gpu,
            "npu_status": self.npu_status,
            "npu_reason": self.npu_reason,
        }


@dataclass
class NpuSegment:
    name: str
    blob: bytes
    layer: int = -1
    ops: str = "custom"
    source_file: str = ""


@dataclass
class Segment:
    segment_id: int
    backend: str
    node_start: int
    node_count: int
    flops: int
    layer: int
    kernels: list[str] = field(default_factory=list)


@dataclass
class ExecutionPlan:
    mode: str
    target: TargetProfile
    segments: list[Segment] = field(default_factory=list)
    npu_segments: list[NpuSegment] = field(default_factory=list)
    npu_status: str = "off"
    npu_reason: str = ""
    kernels: list[str] = field(default_factory=list)
    nodes: list[dict] = field(default_factory=list)
    node_count: int = 0
    total_flops: int = 0
    # The runtime selects Vulkan/CPU at load; this plan is an auditable report.
    authoritative: bool = False

    def as_dict(self) -> dict[str, object]:
        counts = {"CPU_NEON": 0, "GPU_VULKAN": 0, "NPU_ENN": 0, "CPU_REFERENCE": 0}
        for seg in self.segments:
            counts[seg.backend] = counts.get(seg.backend, 0) + seg.node_count
        return {
            "mode": self.mode,
            "target": self.target.as_dict(),
            "authoritative": self.authoritative,
            "authority_note": (
                "placement report only: LlmEngine selects Vulkan/CPU when the model loads; "
                "the plan records the kernels that dispatch actually uses"
            ),
            "node_count": self.node_count,
            "segments": [
                {
                    "id": s.segment_id,
                    "backend": s.backend,
                    "node_start": s.node_start,
                    "node_count": s.node_count,
                    "flops": s.flops,
                    "layer": s.layer,
                    "kernels": s.kernels,
                }
                for s in self.segments
            ],
            "nodes": self.nodes,
            "op_counts": counts,
            "total_flops_per_token": self.total_flops,
            "kernels": sorted(set(self.kernels)),
            "npu": {
                "status": self.npu_status,
                "reason": self.npu_reason,
                "packaged_segments": [
                    {"name": s.name, "bytes": len(s.blob), "layer": s.layer, "ops": s.ops}
                    for s in self.npu_segments
                ],
            },
        }

    def to_binary(self) -> bytes:
        out = bytearray(b"EXEP")
        out += struct.pack(
            "<5IQH22s",
            1,
            MODE_ENUM.get(self.mode, 3),
            len(self.segments),
            self.node_count,
            len(self.npu_segments),
            self.total_flops,
            NPU_STATUS_ENUM.get(self.npu_status, 0),
            self.target.name.encode("ascii", "replace")[:21].ljust(22, b"\0"),
        )
        for seg in self.segments:
            out += struct.pack(
                "<4IiIQ",
                seg.segment_id,
                BACKEND_ENUM.get(seg.backend, 0),
                seg.node_start,
                seg.node_count,
                seg.layer,
                0,
                seg.flops,
            )
        return bytes(out)


def _node_quant(graph: Graph, node) -> QuantKind | None:
    for name in node.inputs[1:]:
        t = graph.tensors.get(name)
        if t is not None and t.quant is not None:
            return t.quant
    return None


CPU_KERNELS = {
    QuantKind.Q4_0: "matvec_q4_0_cpu",
    QuantKind.Q8_0: "matvec_q8_0_cpu",
    QuantKind.F16: "matvec_f16_cpu",
    QuantKind.F32: "matmul_f32_cpu",
}


def _matvec_kernel(
    quant: QuantKind | None, rows: int, *, backend: str, fused: bool = False
) -> str:
    """Name the entry point the selected backend actually dispatches."""
    if backend != "GPU_VULKAN":
        return CPU_KERNELS.get(quant, "matmul_f32_cpu")
    if quant is QuantKind.Q4_0:
        if fused:
            return "matvec_q4_0_batch"
        return "matvec_q4_0_tiled4" if rows >= 1536 else "matvec_q4_0"
    if quant is QuantKind.Q8_0:
        return "matvec_q8_0_batch" if fused else "matvec_q8_0"
    if quant is QuantKind.F16:
        # The engine has a scalar F16 kernel only; gate/up are two launches.
        return "matvec_f16"
    # F32 goes through VulkanComputeBackend::matmul when Vulkan is active.
    return "matmul"


def _kernel_for(graph: Graph, node, quant: QuantKind | None, backend: str) -> str:
    if node.op is Op.EMBED:
        return "embed_lookup_f16" if quant is QuantKind.F16 else "embed_lookup_f32"
    if node.op in (Op.LINEAR, Op.LM_HEAD, Op.SWIGLU):
        rows = graph.tensors[node.outputs[0]].shape[-1]
        # QKV is executed as one batched dispatch for Q4_0/Q8_0 on Vulkan; the
        # CPU path loops scalar matvecs, so it never claims a batch kernel.
        batched = backend == "GPU_VULKAN" and (
            node.op is Op.SWIGLU
            or (bool(node.attrs.get("qkv")) and quant in (QuantKind.Q4_0, QuantKind.Q8_0))
        )
        return _matvec_kernel(quant, rows, backend=backend, fused=batched)
    return {
        Op.RMSNORM: "rmsnorm_cpu_f32",
        Op.ROPE: "rope_neox_cpu_f32",
        Op.ATTENTION: "attention_cpu_kv_cache",
        Op.ADD: "vec_add_cpu_f32",
        Op.SILU_MUL: "silu_mul_cpu_f32",
    }.get(node.op, "cpu_reference")


def partition(
    graph: Graph,
    target: TargetProfile,
    mode: str = "auto",
    *,
    quant_body: QuantKind | None = None,
    npu_segments: list[NpuSegment] | None = None,
) -> ExecutionPlan:
    if mode not in MODE_ENUM:
        raise ValueError(f"unknown execution mode {mode!r}")
    npu_segments = npu_segments or []
    plan = ExecutionPlan(
        mode=mode,
        target=target,
        node_count=len(graph.nodes),
        total_flops=sum(n.flops for n in graph.nodes),
    )
    plan.npu_segments = npu_segments

    if npu_segments:
        plan.npu_status = "packaged"
        plan.npu_reason = (
            "NPU segments are vendor-compiled .nnc payloads embedded in this container. "
            "They are not yet numerically wired into transformer execution; the LLM runs on "
            "the GPU/CPU path while the segments remain available for device verification."
        )
    elif mode == "npu":
        plan.npu_status = "blocked"
        plan.npu_reason = target.npu_reason
    elif target.npu_status in ("blocked", "ready"):
        plan.npu_status = "blocked" if target.npu_status == "blocked" else "ready"
        plan.npu_reason = target.npu_reason
    else:
        plan.npu_status = "none"
        plan.npu_reason = target.npu_reason

    # GPU placement only where the runtime actually dispatches matvecs to Vulkan.
    gpu_ok = target.has_gpu and mode in ("auto", "gpu", "hybrid")
    if mode == "cpu":
        gpu_ok = False
    if mode == "gpu" and not target.has_gpu:
        raise ValueError("GPU execution requested but the target profile has no Vulkan device")

    backends: list[str] = []
    node_kernels: list[list[str]] = []
    for node in graph.nodes:
        quant = _node_quant(graph, node) or quant_body
        is_matvec = node.op in (Op.LINEAR, Op.SWIGLU, Op.LM_HEAD, Op.EMBED)
        gpu_capable = is_matvec and quant in GPU_QUANTS and node.op is not Op.EMBED
        backend = "GPU_VULKAN" if (gpu_ok and gpu_capable) else "CPU_NEON"
        node.backend = backend
        node.kernel = _kernel_for(graph, node, quant, backend)
        kernels = [node.kernel]
        if node.op is Op.SWIGLU:
            kernels.append("silu_f32" if backend == "GPU_VULKAN" else "silu_mul_cpu_f32")
        plan.kernels.extend(kernels)
        node_kernels.append(kernels)
        plan.nodes.append(
            {
                "id": node.node_id,
                "name": node.name,
                "op": node.op.value,
                "backend": backend,
                "kernel": node.kernel,
                "layer": node.layer,
                "flops": node.flops,
            }
        )
        backends.append(backend)

    start = 0
    for i in range(1, len(backends) + 1):
        if i == len(backends) or backends[i] != backends[start]:
            nodes = graph.nodes[start:i]
            plan.segments.append(
                Segment(
                    segment_id=len(plan.segments),
                    backend=backends[start],
                    node_start=start,
                    node_count=i - start,
                    flops=sum(n.flops for n in nodes),
                    layer=nodes[0].layer if nodes else -1,
                    kernels=sorted({k for idx in range(start, i) for k in node_kernels[idx]}),
                )
            )
            start = i
    return plan


def load_npu_segments(directory: str | Path) -> list[NpuSegment]:
    """Load precompiled ENN segments from a sidecar directory.

    ``npu_segments.json``: ``{"segments": [{"name": "...", "file": "x.nnc",
    "layer": 0, "ops": "ffn"}]}``.  Payloads must carry the ENNC/TFL3 magic;
    nothing is invented when a file is missing.
    """
    directory = Path(directory)
    manifest_path = directory / "npu_segments.json"
    if not manifest_path.is_file():
        raise ValueError(f"{manifest_path} not found")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = data.get("segments", [])
    if not isinstance(entries, list):
        raise ValueError("npu_segments.json: 'segments' must be a list")
    if len(entries) > 10:
        raise ValueError("at most 10 NPU segments can be packaged (sections NPU0..NPU9)")
    out: list[NpuSegment] = []
    for entry in entries:
        if not isinstance(entry, dict) or "file" not in entry:
            raise ValueError(f"npu_segments.json: invalid entry {entry!r}")
        blob_path = directory / str(entry["file"])
        if not blob_path.is_file():
            raise ValueError(f"NPU segment file missing: {blob_path}")
        blob = blob_path.read_bytes()
        if len(blob) < 8 or blob[4:8] not in (b"ENNC", b"TFL3"):
            raise ValueError(f"{blob_path}: not an ENNC/TFL3 model (bad magic)")
        if len(blob) > 256 * 1024 * 1024:
            raise ValueError(f"{blob_path}: segment exceeds 256 MiB")
        out.append(
            NpuSegment(
                name=str(entry.get("name") or blob_path.stem),
                blob=blob,
                layer=int(entry.get("layer", -1)),
                ops=str(entry.get("ops", "custom")),
                source_file=blob_path.name,
            )
        )
    return out
