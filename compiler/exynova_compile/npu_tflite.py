"""Pure-Python, zero-GPL TFLite v3 FlatBuffer emitter and NPU segment validator.

This module emits a valid TFLite v3 (``TFL3``) FlatBuffer representing the
decomposed elementwise/lookup operations from an :class:`NpuPlan`
(``RMSNorm``, ``RoPE``, ``SwiGLU``, ``ADD``, ``GATHER``) using the standard
``TFLITE_OPS`` builtin op codes.  Matrix multiplications and fused attention
stay ``vendor_required`` (``BLK-05``) and are never faked into the graph, so
``executable`` is always ``False``.

It also provides :func:`inspect_npu_bundle_segment` to validate ``.nnc``
(``ENNC``) and ``.tflite`` (``TFL3``) files prior to hybrid container bundling.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ir import DType, Graph
from .npu_lowering import NpuPlan, TFLITE_OPS

VALID_SEGMENT_MAGICS = (b"ENNC", b"TFL3")
MAX_SEGMENT_BYTES = 256 * 1024 * 1024

# Subset of TFLite TensorType enum used by the subgraph emitter.
TENSOR_TYPE_FLOAT32 = 0
TENSOR_TYPE_FLOAT16 = 1
TENSOR_TYPE_INT32 = 2


class _FlatBufferBuilder:
    """Growable, little-endian FlatBuffer builder writing back-to-front."""

    def __init__(self, initial_size: int = 16384) -> None:
        self._buf = bytearray(max(256, initial_size))
        self._head = len(self._buf)

    def offset(self) -> int:
        return len(self._buf) - self._head

    def _ensure(self, needed: int) -> None:
        if self._head >= needed:
            return
        extra = max(len(self._buf), needed - self._head + 4096)
        self._buf = bytearray(extra) + self._buf
        self._head += extra

    def prep(self, align_bytes: int, additional: int = 0) -> None:
        align_pad = (-((len(self._buf) - self._head) + additional)) % align_bytes
        self._ensure(align_pad + additional)
        self._head -= align_pad

    def put_bytes(self, data: bytes) -> int:
        self._ensure(len(data))
        self._head -= len(data)
        self._buf[self._head : self._head + len(data)] = data
        return self.offset()

    def put_u8(self, v: int) -> int:
        return self.put_bytes(struct.pack("<B", v))

    def put_i8(self, v: int) -> int:
        return self.put_bytes(struct.pack("<b", v))

    def put_u16(self, v: int) -> int:
        self.prep(2, 2)
        return self.put_bytes(struct.pack("<H", v))

    def put_i32(self, v: int) -> int:
        self.prep(4, 4)
        return self.put_bytes(struct.pack("<i", v))

    def put_u32(self, v: int) -> int:
        self.prep(4, 4)
        return self.put_bytes(struct.pack("<I", v))

    def put_rel(self, target_off: int) -> int:
        self.prep(4, 4)
        cur_field_off = self.offset() + 4
        rel = cur_field_off - target_off
        if rel <= 0:
            raise ValueError(f"invalid forward FlatBuffer offset: {rel}")
        return self.put_u32(rel)

    def create_str(self, text: str) -> int:
        raw = text.encode("utf-8")
        self.prep(4, 4 + len(raw) + 1)
        self.put_u8(0)
        self.put_bytes(raw)
        return self.put_u32(len(raw))

    def create_i32_vec(self, vals: list[int]) -> int:
        self.prep(4, 4 + 4 * len(vals))
        for val in reversed(vals):
            self.put_i32(val)
        return self.put_u32(len(vals))

    def create_off_vec(self, targets: list[int]) -> int:
        self.prep(4, 4 + 4 * len(targets))
        for tgt in reversed(targets):
            self.put_rel(tgt)
        return self.put_u32(len(targets))

    def finish_table(self, vtable_slots: list[tuple[int, int]], body_start_off: int) -> int:
        table_body_len = self.offset() - body_start_off
        total_table_len = 4 + table_body_len
        pad = (-total_table_len) % 4
        if pad:
            self.put_bytes(b"\x00" * pad)
            total_table_len += pad
        table_off = self.offset() + 4
        vt_entries = [0] * (max((idx for idx, _ in vtable_slots), default=-1) + 1)
        for idx, field_off in vtable_slots:
            vt_entries[idx] = table_off - field_off
        self.put_u32(0)
        soffset_from_end = self.offset()
        vt_size = 4 + 2 * len(vt_entries)
        for vo in reversed(vt_entries):
            self.put_u16(vo)
        self.put_u16(total_table_len)
        self.put_u16(vt_size)
        vt_from_end = self.offset()
        soffset_idx = len(self._buf) - soffset_from_end
        struct.pack_into("<i", self._buf, soffset_idx, vt_from_end - soffset_from_end)
        return table_off

    def finish(self, root_off: int, magic: bytes) -> bytes:
        if len(magic) != 4:
            raise ValueError("FlatBuffer file identifier must be 4 bytes")
        self.prep(4, 8)
        self.put_bytes(magic)
        rel_root = (self.offset() + 4) - root_off
        self.put_u32(rel_root)
        return bytes(self._buf[self._head :])


@dataclass
class _TensorDesc:
    name: str
    shape: list[int]
    tensor_type: int


@dataclass
class _OpDesc:
    op_id: int
    inputs: list[int]
    outputs: list[int]


def _resolve_tensor(name: str, graph: Graph | None) -> tuple[list[int], int]:
    if graph is not None and name in graph.tensors:
        tensor = graph.tensors[name]
        shape = [max(1, int(d)) for d in tensor.shape] or [1]
        if name == "token_ids":
            ttype = TENSOR_TYPE_INT32
        elif tensor.dtype == DType.F16:
            ttype = TENSOR_TYPE_FLOAT16
        else:
            ttype = TENSOR_TYPE_FLOAT32
        return shape, ttype
    if name == "token_ids" or name.startswith("tok") and "weight" not in name:
        return [1], TENSOR_TYPE_INT32
    return [1, 64], TENSOR_TYPE_FLOAT32


def emit_npu_tflite_subgraph(
    plan: NpuPlan,
    out_path: str | Path,
    *,
    graph: Graph | None = None,
) -> dict[str, Any]:
    """Emit a valid TFLite v3 (``TFL3``) FlatBuffer for the decomposed NPU ops.

    Only ``status == "decomposed"`` operations (RMSNorm, RoPE, SwiGLU, residual
    ADD, embedding GATHER) are emitted into the subgraph. ``vendor_required``
    ops are intentionally excluded and ``executable`` is always ``False``.
    """
    decomposed = [op for op in plan.ops if op.status == "decomposed" and op.steps]
    vendor_required_ops = sum(1 for op in plan.ops if op.status == "vendor_required")
    if not decomposed:
        raise ValueError("NpuPlan contains no decomposed ops to emit as a TFLite subgraph")

    tensors: list[_TensorDesc] = []
    tensor_map: dict[str, int] = {}

    def ensure_tensor(
        name: str,
        *,
        shape: list[int] | None = None,
        tensor_type: int | None = None,
    ) -> int:
        if name in tensor_map:
            return tensor_map[name]
        resolved_shape, resolved_type = _resolve_tensor(name, graph)
        idx = len(tensors)
        tensors.append(
            _TensorDesc(
                name=name,
                shape=shape if shape is not None else resolved_shape,
                tensor_type=tensor_type if tensor_type is not None else resolved_type,
            )
        )
        tensor_map[name] = idx
        return idx

    emitted_ops: list[_OpDesc] = []
    used_op_ids: set[int] = set()
    final_op_outputs: list[int] = []

    for lowered in decomposed:
        in_names = list(lowered.inputs) or [f"{lowered.source}.in"]
        out_names = list(lowered.outputs) or [f"{lowered.source}.out"]
        in_idxs = [ensure_tensor(name) for name in in_names]
        out_idxs = [ensure_tensor(name) for name in out_names]
        for out_idx in out_idxs:
            if out_idx not in final_op_outputs:
                final_op_outputs.append(out_idx)

        mid_shape = list(tensors[out_idxs[0]].shape)
        mid_type = tensors[out_idxs[0]].tensor_type

        steps = lowered.steps
        for step_idx, step in enumerate(steps):
            op_name = str(step.get("op", ""))
            if "op_id" in step:
                op_id = int(step["op_id"])
            elif op_name in TFLITE_OPS:
                op_id = TFLITE_OPS[op_name]
            else:
                raise ValueError(f"{lowered.source}: unknown TFLite step op {op_name!r}")
            used_op_ids.add(op_id)

            step_in = in_idxs if step_idx == 0 else [prev_mid_idx]
            if step_idx == len(steps) - 1:
                step_out = out_idxs
            else:
                mid_name = f"{lowered.source}.__step{step_idx}"
                prev_mid_idx = ensure_tensor(mid_name, shape=mid_shape, tensor_type=mid_type)
                step_out = [prev_mid_idx]

            emitted_ops.append(_OpDesc(op_id=op_id, inputs=step_in, outputs=step_out))

    produced_set = {idx for op in emitted_ops for idx in op.outputs}
    consumed_order: list[int] = []
    for op in emitted_ops:
        for idx in op.inputs:
            if idx not in consumed_order:
                consumed_order.append(idx)
    consumed_set = set(consumed_order)

    sg_inputs = [idx for idx in consumed_order if idx not in produced_set]
    if not sg_inputs:
        sg_inputs = consumed_order[:1]
    sg_outputs = [idx for idx in final_op_outputs if idx not in consumed_set]
    if not sg_outputs:
        sg_outputs = final_op_outputs[-1:]

    sorted_op_ids = sorted(used_op_ids)
    opcode_index_by_id = {op_id: i for i, op_id in enumerate(sorted_op_ids)}

    fb = _FlatBufferBuilder(initial_size=max(16384, len(tensors) * 128 + len(emitted_ops) * 96))

    # 1. Empty Buffer[0]
    b0_start = fb.offset()
    b0 = fb.finish_table([], b0_start)
    bvec = fb.create_off_vec([b0])

    # 2. OperatorCodes
    oc_offs: list[int] = []
    for op_id in sorted_op_ids:
        dep_code = op_id if -128 <= op_id <= 127 else 127
        oc_start = fb.offset()
        f_bcode = fb.put_i32(op_id)
        f_ver = fb.put_i32(1)
        f_dep = fb.put_i8(dep_code)
        oc_offs.append(fb.finish_table([(0, f_dep), (2, f_ver), (3, f_bcode)], oc_start))
    ocvec = fb.create_off_vec(oc_offs)

    # 3. Tensors
    t_offs: list[int] = []
    for tdesc in tensors:
        name_off = fb.create_str(tdesc.name)
        shape_off = fb.create_i32_vec(tdesc.shape)
        t_start = fb.offset()
        f_name = fb.put_rel(name_off)
        f_buf = fb.put_u32(0)
        f_type = fb.put_u8(tdesc.tensor_type)
        f_shape = fb.put_rel(shape_off)
        t_offs.append(
            fb.finish_table([(0, f_shape), (1, f_type), (2, f_buf), (3, f_name)], t_start)
        )
    tvec = fb.create_off_vec(t_offs)

    # 4. SubGraph I/O and Operators
    sg_in_off = fb.create_i32_vec(sg_inputs)
    sg_out_off = fb.create_i32_vec(sg_outputs)

    op_offs: list[int] = []
    for op in emitted_ops:
        op_in_off = fb.create_i32_vec(op.inputs)
        op_out_off = fb.create_i32_vec(op.outputs)
        op_start = fb.offset()
        f_bopt_type = fb.put_u8(0)
        f_op_out = fb.put_rel(op_out_off)
        f_op_in = fb.put_rel(op_in_off)
        f_op_idx = fb.put_u32(opcode_index_by_id[op.op_id])
        op_offs.append(
            fb.finish_table(
                [(0, f_op_idx), (1, f_op_in), (2, f_op_out), (3, f_bopt_type)],
                op_start,
            )
        )
    opvec = fb.create_off_vec(op_offs)

    # 5. SubGraph
    sg_name_off = fb.create_str(plan.model or "main")
    sg_start = fb.offset()
    f_sg_name = fb.put_rel(sg_name_off)
    f_sg_ops = fb.put_rel(opvec)
    f_sg_out = fb.put_rel(sg_out_off)
    f_sg_in = fb.put_rel(sg_in_off)
    f_sg_tensors = fb.put_rel(tvec)
    sg0 = fb.finish_table(
        [(0, f_sg_tensors), (1, f_sg_in), (2, f_sg_out), (3, f_sg_ops), (4, f_sg_name)],
        sg_start,
    )
    sgvec = fb.create_off_vec([sg0])

    # 6. Root Model (version=3)
    desc_off = fb.create_str(
        f"ExyNova NPU decomposed subgraph ({plan.model}; non-executable without nncontainer-gen)"
    )
    root_start = fb.offset()
    f_bufs = fb.put_rel(bvec)
    f_desc = fb.put_rel(desc_off)
    f_sgs = fb.put_rel(sgvec)
    f_ocs = fb.put_rel(ocvec)
    f_mver = fb.put_u32(3)
    root_off = fb.finish_table(
        [(0, f_mver), (1, f_ocs), (2, f_sgs), (3, f_desc), (4, f_bufs)],
        root_start,
    )

    blob = fb.finish(root_off, b"TFL3")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)

    return {
        "path": str(out),
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "op_count": len(emitted_ops),
        "decomposed_ops": len(decomposed),
        "vendor_required_ops": vendor_required_ops,
        "executable": False,
    }


def inspect_npu_bundle_segment(path: str | Path) -> dict[str, Any]:
    """Validate an existing ``.nnc`` (``ENNC``) or ``.tflite`` (``TFL3``) file before bundling."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"NPU segment file not found: {p}")
    size = p.stat().st_size
    if size == 0:
        raise ValueError(f"{p}: NPU segment file is empty")
    if size < 8:
        raise ValueError(f"{p}: file too small ({size} bytes) to contain a FlatBuffer header")
    if size > MAX_SEGMENT_BYTES:
        raise ValueError(f"{p}: segment exceeds {MAX_SEGMENT_BYTES} bytes")

    h = hashlib.sha256()
    with p.open("rb") as handle:
        head = handle.read(8)
        root_off = struct.unpack_from("<I", head, 0)[0]
        magic = head[4:8]
        if magic not in VALID_SEGMENT_MAGICS:
            raise ValueError(
                f"{p}: invalid NPU segment magic {magic!r} at offset 4 (expected ENNC or TFL3)"
            )
        if root_off != 0 and (root_off < 8 or root_off + 4 > size):
            raise ValueError(
                f"{p}: corrupt FlatBuffer root offset {root_off} for {size}-byte segment"
            )
        h.update(head)
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(chunk)

    magic_str = magic.decode("ascii")
    return {
        "path": str(p),
        "name": p.stem,
        "filename": p.name,
        "magic": magic_str,
        "kind": "ennc" if magic == b"ENNC" else "tflite",
        "bytes": size,
        "sha256": h.hexdigest(),
        "valid": True,
    }
