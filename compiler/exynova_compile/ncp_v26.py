# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Clean-room NCP v26 structural emitter and ENNC FlatBuffer container wrapper.

This module emits a structurally valid Samsung NCP v26 binary header (0xC8
bytes, ``NCP_MAGIC1=0x0C0FFEE0``, ``NCP_MAGIC2=0xC0DEC0DE``) with deterministic
vector tables and wraps it inside an ``ENNC`` FlatBuffer ``.nnc`` container that
is parseable by ``tools/nnc_inspect.py``.

Because Samsung's S5E8855 ``cmdq`` microcode ISA is proprietary and undocumented
outside ``nncontainer-gen`` (BLK-05), emitted binaries are **structural only**:
``isa_verified`` is always ``False`` and ``isa_status`` is
``"structural_only_blk05_closed_microcode"``.  Hardware acceptance must be
probed on-device via ``EnnOpenModel``.
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .container import ContainerError, read_container
from .core_reader import read_core_config
from .ir import Graph
from .npu_lowering import NpuPlan, read_npu_plan
from .npu_tflite import TENSOR_TYPE_FLOAT32, _FlatBufferBuilder
from .quant import QuantPolicy
from .spec import ModelSpec, build_graph

NCP_MAGIC1 = 0x0C0FFEE0
NCP_MAGIC2 = 0xC0DEC0DE
NCP_HDR_VERSION = 26
NCP_HDR_SIZE = 0xC8  # 200 bytes

ENN_NPU_BUILTIN_CODE = 1013
ENN_NPU_OPTIONS_TYPE = 127
TENSOR_TYPE_UINT8 = 3

ISA_VERIFIED = False
ISA_STATUS = "structural_only_blk05_closed_microcode"


class _NncFlatBufferBuilder(_FlatBufferBuilder):
    """FlatBuffer builder extended with byte-vector emission for ENNC payloads."""

    def create_u8_vec(self, data: bytes, align: int = 4) -> int:
        pad = (-len(data)) % align
        self.prep(4, 4 + len(data) + pad)
        if pad:
            self.put_bytes(b"\x00" * pad)
        self.put_bytes(data)
        return self.put_u32(len(data))


def _pad16(buf: bytearray) -> None:
    rem = len(buf) % 16
    if rem:
        buf.extend(b"\x00" * (16 - rem))


def _align4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def _shape_elems(shape: list[int] | tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= max(1, int(d))
    return n


@dataclass
class _GraphSummary:
    name: str
    node_count: int
    tensor_count: int
    group_op_counts: list[int]
    tensor_sizes: list[int]
    total_flops: int
    total_bytes: int
    input_shapes: list[list[int]]
    output_shapes: list[list[int]]


def _summarize_source(
    graph_or_spec: Any,
    model_name: str,
    input_shapes: list[list[int]] | None,
    output_shapes: list[list[int]] | None,
) -> _GraphSummary:
    if isinstance(graph_or_spec, ModelSpec):
        graph_or_spec = build_graph(graph_or_spec, QuantPolicy())

    if isinstance(graph_or_spec, Graph):
        g = graph_or_spec
        in_shapes = (
            [list(s) for s in input_shapes]
            if input_shapes is not None
            else [
                [max(1, int(d)) for d in g.tensors[n].shape]
                for n in g.inputs
                if n in g.tensors
            ]
        )
        out_shapes = (
            [list(s) for s in output_shapes]
            if output_shapes is not None
            else [
                [max(1, int(d)) for d in g.tensors[n].shape]
                for n in g.outputs
                if n in g.tensors
            ]
        )
        layers: dict[int, int] = {}
        for node in g.nodes:
            layers[node.layer] = layers.get(node.layer, 0) + 1
        group_counts = [layers[k] for k in sorted(layers)] or [1]
        tensor_sizes = [
            max(4, int(t.nbytes or (t.elements * 4))) for t in g.tensors.values()
        ] or [4]
        total_flops = sum(max(0, int(n.flops)) for n in g.nodes)
        total_bytes = sum(tensor_sizes)
        return _GraphSummary(
            name=g.name or model_name,
            node_count=len(g.nodes),
            tensor_count=len(g.tensors),
            group_op_counts=group_counts,
            tensor_sizes=tensor_sizes,
            total_flops=total_flops,
            total_bytes=total_bytes,
            input_shapes=in_shapes or [[1, 1]],
            output_shapes=out_shapes or [[1, 1]],
        )

    if isinstance(graph_or_spec, NpuPlan):
        plan = graph_or_spec
        layers = {}
        for op in plan.ops:
            layers[op.layer] = layers.get(op.layer, 0) + 1
        group_counts = [layers[k] for k in sorted(layers)] or [1]
        in_shapes = [list(s) for s in input_shapes] if input_shapes is not None else [[1, 1]]
        out_shapes = [list(s) for s in output_shapes] if output_shapes is not None else [[1, 1]]
        return _GraphSummary(
            name=plan.model or model_name,
            node_count=len(plan.ops),
            tensor_count=max(2, len(plan.ops) + 1),
            group_op_counts=group_counts,
            tensor_sizes=[4096] * max(2, len(plan.ops)),
            total_flops=max(1000, len(plan.ops) * 4096),
            total_bytes=max(4096, len(plan.ops) * 4096),
            input_shapes=in_shapes,
            output_shapes=out_shapes,
        )

    if isinstance(graph_or_spec, dict):
        d = graph_or_spec
        if "model" in d and isinstance(d["model"], dict):
            m = d["model"]
            spec = _spec_from_manifest_model(m, default_name=model_name)
            return _summarize_source(spec, model_name, input_shapes, output_shapes)
        n_nodes = max(1, int(d.get("node_count", d.get("nodes", 1))))
        n_layers = max(1, int(d.get("layers", d.get("n_layers", 1))))
        dim = max(1, int(d.get("dim", 64)))
        in_shapes = [list(s) for s in input_shapes] if input_shapes is not None else [
            list(s) for s in d.get("input_shapes", [[1, dim]])
        ]
        out_shapes = [list(s) for s in output_shapes] if output_shapes is not None else [
            list(s) for s in d.get("output_shapes", [[1, dim]])
        ]
        return _GraphSummary(
            name=str(d.get("name", model_name)),
            node_count=n_nodes,
            tensor_count=max(2, n_nodes + 1),
            group_op_counts=[max(1, n_nodes // n_layers)] * n_layers,
            tensor_sizes=[max(4, dim * 4)] * max(2, n_nodes),
            total_flops=max(1000, n_nodes * dim * dim * 2),
            total_bytes=max(4096, n_nodes * dim * 4),
            input_shapes=in_shapes or [[1, 1]],
            output_shapes=out_shapes or [[1, 1]],
        )

    if graph_or_spec is None:
        in_shapes = [list(s) for s in input_shapes] if input_shapes is not None else [[1, 64]]
        out_shapes = [list(s) for s in output_shapes] if output_shapes is not None else [[1, 64]]
        return _GraphSummary(
            name=model_name,
            node_count=1,
            tensor_count=2,
            group_op_counts=[1],
            tensor_sizes=[_shape_elems(s) * 4 for s in in_shapes + out_shapes],
            total_flops=4096,
            total_bytes=sum(_shape_elems(s) * 4 for s in in_shapes + out_shapes),
            input_shapes=in_shapes,
            output_shapes=out_shapes,
        )

    raise TypeError(f"unsupported graph_or_spec type: {type(graph_or_spec).__name__}")


def _spec_from_manifest_model(m: dict[str, Any], default_name: str = "exynova_npu") -> ModelSpec:
    return ModelSpec(
        name=str(m.get("name") or default_name),
        architecture=str(m.get("architecture") or "llama"),
        vocab_size=int(m["vocab_size"]),
        dim=int(m["dim"]),
        hidden_dim=int(m["hidden_dim"]),
        n_layers=int(m.get("layers", m.get("n_layers"))),
        n_heads=int(m.get("heads", m.get("n_heads"))),
        n_kv_heads=int(m.get("kv_heads", m.get("n_kv_heads", m.get("heads", m.get("n_heads"))))),
        max_seq_len=int(m.get("max_seq_len", 2048)),
        rms_eps=float(m.get("rms_eps", 1e-5)),
        rope_theta=float(m.get("rope_theta", 10000.0)),
        rope_mode=int(m.get("rope_mode", 1)),
        bos_id=int(m.get("bos_id", 1)),
        eos_id=int(m.get("eos_id", 2)),
        alt_eos_id=int(m.get("alt_eos_id", 0)),
        tie_embeddings=bool(m.get("tie_embeddings", False)),
        has_qkv_bias=bool(m.get("has_qkv_bias", False)),
        source_format=str(m.get("source_format") or "exyllm-v4"),
    )


def build_ncp_v26_binary(
    graph_or_spec: Any,
    model_name: str = "exynova_npu",
    intrinsic_ver: int = 0x26,
    abi_ver: int = 1,
    input_shapes: list[list[int]] | None = None,
    output_shapes: list[list[int]] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Emit a clean-room structural NCP v26 binary (0xC8 header + vector tables + body).

    Note: ``isa_verified`` is always ``False`` because S5E8855 cmdq microcode
    remains undocumented without ``nncontainer-gen`` (BLK-05).
    """
    summary = _summarize_source(graph_or_spec, model_name, input_shapes, output_shapes)
    clean_name = (model_name or summary.name or "exynova_npu").strip() or "exynova_npu"
    name_bytes = clean_name.encode("ascii", "replace")[:19].ljust(20, b"\x00")
    decoded_name = name_bytes.split(b"\x00", 1)[0].decode("ascii", "replace")

    comp_kops = max(1, summary.total_flops // 1000)
    io_kb = max(1, summary.total_bytes // 1024)
    workload_cycles = max(1, comp_kops * 4)

    payload = bytearray(NCP_HDR_SIZE)

    # 1. Address vector (one entry per tensor/arena slot)
    _pad16(payload)
    addr_vec_off = len(payload)
    running_arena_off = 0
    addr_entries = list(summary.tensor_sizes)
    for idx, sz in enumerate(addr_entries):
        mem_id = 0 if idx < len(summary.input_shapes) else (
            1 if idx < len(summary.input_shapes) + len(summary.output_shapes) else 2
        )
        payload.extend(struct.pack("<IIII", idx, mem_id, running_arena_off, sz))
        running_arena_off += (sz + 63) & ~63
    addr_vec_cnt = len(addr_entries)

    # 2. Memory vector (inputs=0, outputs=1, weights/activations=2)
    _pad16(payload)
    mem_vec_off = len(payload)
    in_bytes = sum(_shape_elems(s) * 4 for s in summary.input_shapes)
    out_bytes = sum(_shape_elems(s) * 4 for s in summary.output_shapes)
    arena_bytes = max(4096, running_arena_off)
    mem_entries = [
        (0, 1, in_bytes, 0x1),
        (1, 2, out_bytes, 0x2),
        (2, 3, arena_bytes, 0x4),
    ]
    for mid, rtype, msz, mflags in mem_entries:
        payload.extend(struct.pack("<IIII", mid, rtype, msz, mflags))
    mem_vec_cnt = len(mem_entries)

    # 3. Power estimation vector
    _pad16(payload)
    pwrest_vec_off = len(payload)
    payload.extend(struct.pack("<IIII", 800_000, 750, 1500, max(1, comp_kops // 100)))
    pwrest_vec_cnt = 1

    # 4. Group vector (one group per layer / stage)
    _pad16(payload)
    grp_vec_off = len(payload)
    grp_counts = summary.group_op_counts
    for g_idx, op_cnt in enumerate(grp_counts):
        payload.extend(struct.pack("<IIII", g_idx, op_cnt, g_idx, 0))
    grp_vec_cnt = len(grp_counts)

    # 5. Thread vector (one thread descriptor per group)
    _pad16(payload)
    thr_vec_off = len(payload)
    for g_idx, op_cnt in enumerate(grp_counts):
        payload.extend(struct.pack("<IIII", g_idx, g_idx, max(1, op_cnt * 100), 0))
    thr_vec_cnt = len(grp_counts)

    # 6. Interruption vector
    _pad16(payload)
    intr_vec_off = len(payload)
    for g_idx in range(grp_vec_cnt):
        payload.extend(struct.pack("<II", g_idx, 1))
    intr_vec_cnt = grp_vec_cnt

    # 7. I/O vector (inputs direction=0, outputs direction=1)
    _pad16(payload)
    io_vec_off = len(payload)
    io_entries: list[tuple[int, int, int, int]] = []
    for i, shape in enumerate(summary.input_shapes):
        io_entries.append((i, 0, _shape_elems(shape) * 4, min(i, addr_vec_cnt - 1)))
    for j, shape in enumerate(summary.output_shapes):
        idx = len(summary.input_shapes) + j
        io_entries.append((idx, 1, _shape_elems(shape) * 4, min(idx, addr_vec_cnt - 1)))
    for io_idx, direction, nbytes, aidx in io_entries:
        payload.extend(struct.pack("<IIII", io_idx, direction, nbytes, aidx))
    io_vec_cnt = len(io_entries)

    # 8. LLC hint vector
    _pad16(payload)
    llc_vec_off = len(payload)
    for mid in range(mem_vec_cnt):
        payload.extend(struct.pack("<II", mid, 1))
    llc_vec_cnt = mem_vec_cnt

    # 9. Request vector descriptor
    _pad16(payload)
    rq_vec_off = len(payload)
    payload.extend(struct.pack("<IIII", 1, grp_vec_cnt, io_vec_cnt, 0))
    rq_vec_sz = 16

    # 10. Structural body descriptor (non-executable without nncontainer-gen cmdq ISA)
    _pad16(payload)
    body_ver = 1
    body_off = len(payload)
    body_doc = json.dumps(
        {
            "emitter": "exynova-ncp-v26",
            "isa_verified": ISA_VERIFIED,
            "isa_status": ISA_STATUS,
            "model_name": decoded_name,
            "node_count": summary.node_count,
            "tensor_count": summary.tensor_count,
            "input_shapes": summary.input_shapes,
            "output_shapes": summary.output_shapes,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    payload.extend(b"EXYNOVA_NCP_V26_STRUCTURAL\x00")
    payload.extend(body_doc)
    _pad16(payload)
    body_sz = len(payload) - body_off

    unique_seed = json.dumps(
        {
            "name": decoded_name,
            "in": summary.input_shapes,
            "out": summary.output_shapes,
            "nodes": summary.node_count,
            "tensors": summary.tensor_count,
            "intrinsic": int(intrinsic_ver),
            "abi": int(abi_ver),
        },
        sort_keys=True,
    ).encode("utf-8")
    unique_id = zlib.crc32(unique_seed) & 0xFFFFFFFF

    # Pack 200-byte (0xC8) header matching tools/nnc_inspect.py::parse_ncp_header
    priority = 1
    flags = 0
    periodicity = 0
    fence_flag = 0
    struct.pack_into(
        "<5I20s29I",
        payload,
        0,
        NCP_MAGIC1,
        NCP_HDR_VERSION,
        NCP_HDR_SIZE,
        int(intrinsic_ver),
        int(abi_ver),
        name_bytes,
        priority,
        flags,
        periodicity,
        workload_cycles,
        comp_kops,
        io_kb,
        addr_vec_off,
        addr_vec_cnt,
        mem_vec_off,
        mem_vec_cnt,
        pwrest_vec_off,
        pwrest_vec_cnt,
        intr_vec_off,
        intr_vec_cnt,
        grp_vec_off,
        grp_vec_cnt,
        thr_vec_off,
        thr_vec_cnt,
        body_ver,
        body_off,
        body_sz,
        io_vec_off,
        io_vec_cnt,
        rq_vec_off,
        rq_vec_sz,
        unique_id,
        llc_vec_off,
        llc_vec_cnt,
        fence_flag,
    )
    # Offset 0x9C..0xC4 (40 bytes) remains zeroed; 0xC4 holds NCP_MAGIC2
    struct.pack_into("<I", payload, 0xC4, NCP_MAGIC2)

    ncp_bytes = bytes(payload)
    meta: dict[str, Any] = {
        "magic1": f"0x{NCP_MAGIC1:08x}",
        "magic2": f"0x{NCP_MAGIC2:08x}",
        "magic2_valid": True,
        "hdr_version": NCP_HDR_VERSION,
        "hdr_size": NCP_HDR_SIZE,
        "intrinsic_version": f"0x{int(intrinsic_ver):08x}",
        "abi_version": f"0x{int(abi_ver):08x}",
        "model_name": decoded_name,
        "buffer_size": len(ncp_bytes),
        "sha256": hashlib.sha256(ncp_bytes).hexdigest(),
        "isa_verified": ISA_VERIFIED,
        "isa_status": ISA_STATUS,
        "input_shapes": summary.input_shapes,
        "output_shapes": summary.output_shapes,
        "workload_cycles": workload_cycles,
        "computational_workload_kops": comp_kops,
        "io_workload_kb": io_kb,
        "body_version": body_ver,
        "body_offset": body_off,
        "body_size": body_sz,
        "unique_id": unique_id,
        "vectors": {
            "address": {"offset": addr_vec_off, "count": addr_vec_cnt},
            "memory": {"offset": mem_vec_off, "count": mem_vec_cnt},
            "pwrest": {"offset": pwrest_vec_off, "count": pwrest_vec_cnt},
            "interruption": {"offset": intr_vec_off, "count": intr_vec_cnt},
            "group": {"offset": grp_vec_off, "count": grp_vec_cnt},
            "thread": {"offset": thr_vec_off, "count": thr_vec_cnt},
            "io": {"offset": io_vec_off, "count": io_vec_cnt},
            "llc": {"offset": llc_vec_off, "count": llc_vec_cnt},
        },
    }
    return ncp_bytes, meta


def _build_flexbuffer_map(kv: dict[str, str | int | bool]) -> bytes:
    """Build a FlatBuffers FlexBuffer root Map (byte_width=4) matching nnc_inspect.py."""
    items = sorted(kv.items(), key=lambda pair: pair[0])
    buf = bytearray()
    key_offsets: list[int] = []
    val_offsets: list[int] = []

    for key, _val in items:
        key_offsets.append(len(buf))
        buf.extend(key.encode("utf-8") + b"\x00")
    _align4(buf)

    for _key, val in items:
        if isinstance(val, str):
            raw = val.encode("utf-8")
            buf.extend(struct.pack("<I", len(raw)))
            val_offsets.append(len(buf))
            buf.extend(raw + b"\x00")
            _align4(buf)
        else:
            val_offsets.append(0)

    _align4(buf)
    buf.extend(struct.pack("<I", len(items)))  # KeyVector size prefix at keys_vec - 4
    keys_vec = len(buf)
    for koff in key_offsets:
        krel = len(buf) - koff
        buf.extend(struct.pack("<I", krel))

    keys_rel = len(buf) - keys_vec
    buf.extend(struct.pack("<III", keys_rel, 4, len(items)))

    map_start = len(buf)
    assert map_start >= 12
    packed_types: list[int] = []
    for idx, (_key, val) in enumerate(items):
        if isinstance(val, bool):
            packed_types.append((26 << 2) | 2)  # FBT_BOOL
            buf.extend(struct.pack("<I", 1 if val else 0))
        elif isinstance(val, int):
            packed_types.append((1 << 2) | 2)  # FBT_INT
            buf.extend(struct.pack("<i", val))
        else:
            packed_types.append((5 << 2) | 2)  # FBT_STRING
            vrel = len(buf) - val_offsets[idx]
            buf.extend(struct.pack("<I", vrel))

    buf.extend(bytes(packed_types))
    root_off = len(buf)
    buf.extend(struct.pack("<I", root_off - map_start))
    buf.extend(bytes([(9 << 2) | 2, 4]))  # FBT_MAP, width=4, byte_width=4
    return bytes(buf)


def wrap_ncp_v26_in_ennc(
    ncp_bytes: bytes,
    model_name: str = "exynova_npu",
    input_shapes: list[list[int]] | None = None,
    output_shapes: list[list[int]] | None = None,
    out_path: str | Path | None = None,
) -> bytes:
    """Wrap raw NCP v26 bytes inside a valid ENNC FlatBuffer ``.nnc`` container."""
    if len(ncp_bytes) < NCP_HDR_SIZE:
        raise ValueError(f"ncp_bytes too small ({len(ncp_bytes)} < {NCP_HDR_SIZE})")
    clean_name = (model_name or "exynova_npu").strip() or "exynova_npu"
    in_shapes = [list(s) for s in input_shapes] if input_shapes else [[1, 1]]
    out_shapes = [list(s) for s in output_shapes] if output_shapes else [[1, 1]]
    binary_name = f"NCP_BINARY_{clean_name}"

    fb = _NncFlatBufferBuilder(initial_size=max(16384, len(ncp_bytes) + 4096))

    # 1. Buffers: [0] empty buffer for activation tensors, [1] embedded NCP v26 binary
    b0_start = fb.offset()
    b0 = fb.finish_table([], b0_start)

    ncp_vec_off = fb.create_u8_vec(ncp_bytes, align=4)
    b1_start = fb.offset()
    f_b1_data = fb.put_rel(ncp_vec_off)
    b1 = fb.finish_table([(0, f_b1_data)], b1_start)
    bvec = fb.create_off_vec([b0, b1])

    # 2. OperatorCode: ENN_NPU (builtin_code = 1013)
    oc_start = fb.offset()
    f_bcode = fb.put_i32(ENN_NPU_BUILTIN_CODE)
    f_ver = fb.put_i32(1)
    f_dep = fb.put_i8(127)
    oc0 = fb.finish_table([(0, f_dep), (2, f_ver), (3, f_bcode)], oc_start)
    ocvec = fb.create_off_vec([oc0])

    # 3. Tensors: inputs..., outputs..., NCP_BINARY_<model_name>
    tensor_defs: list[tuple[str, list[int], int, int]] = []
    for idx, shape in enumerate(in_shapes):
        tensor_defs.append((f"input_{idx}", [max(1, int(d)) for d in shape], TENSOR_TYPE_FLOAT32, 0))
    for idx, shape in enumerate(out_shapes):
        tensor_defs.append((f"output_{idx}", [max(1, int(d)) for d in shape], TENSOR_TYPE_FLOAT32, 0))
    ncp_tensor_idx = len(tensor_defs)
    tensor_defs.append((binary_name, [len(ncp_bytes)], TENSOR_TYPE_UINT8, 1))

    t_offs: list[int] = []
    for tname, tshape, ttype, buf_idx in tensor_defs:
        name_off = fb.create_str(tname)
        shape_off = fb.create_i32_vec(tshape)
        t_start = fb.offset()
        f_name = fb.put_rel(name_off)
        f_buf = fb.put_u32(buf_idx)
        f_type = fb.put_u8(ttype)
        f_shape = fb.put_rel(shape_off)
        t_offs.append(fb.finish_table([(0, f_shape), (1, f_type), (2, f_buf), (3, f_name)], t_start))
    tvec = fb.create_off_vec(t_offs)

    sg_in_indices = list(range(len(in_shapes)))
    sg_out_indices = list(range(len(in_shapes), len(in_shapes) + len(out_shapes)))
    op_in_indices = sg_in_indices + [ncp_tensor_idx]
    op_out_indices = sg_out_indices

    sg_in_off = fb.create_i32_vec(sg_in_indices)
    sg_out_off = fb.create_i32_vec(sg_out_indices)
    op_in_off = fb.create_i32_vec(op_in_indices)
    op_out_off = fb.create_i32_vec(op_out_indices)

    # 4. ENN_NPUOptions (builtin_options_type = 127)
    flex_bytes = _build_flexbuffer_map(
        {
            "SOC_TYPE": "S5E8855",
            "NCP_VERSION": str(NCP_HDR_VERSION),
            "NPUC_VERSION": "ExyNova-Structural-0.1",
            "NAME": binary_name,
            "ISA_VERIFIED": ISA_VERIFIED,
            "ISA_STATUS": ISA_STATUS,
        }
    )
    flex_vec_off = fb.create_u8_vec(flex_bytes, align=4)
    bin_name_off = fb.create_str(binary_name)
    bopt_start = fb.offset()
    f_bin_name = fb.put_rel(bin_name_off)
    f_flex = fb.put_rel(flex_vec_off)
    bopt_off = fb.finish_table([(0, f_flex), (1, f_bin_name)], bopt_start)

    # 5. Operator (slot 9 = ENNC target_hw: 4 = NpuUserDriver)
    op_start = fb.offset()
    f_op_thw = fb.put_i8(4)
    f_bopt = fb.put_rel(bopt_off)
    f_bopt_type = fb.put_u8(ENN_NPU_OPTIONS_TYPE)
    f_op_out = fb.put_rel(op_out_off)
    f_op_in = fb.put_rel(op_in_off)
    f_op_idx = fb.put_u32(0)
    op0 = fb.finish_table(
        [(0, f_op_idx), (1, f_op_in), (2, f_op_out), (3, f_bopt_type), (4, f_bopt), (9, f_op_thw)],
        op_start,
    )
    opvec = fb.create_off_vec([op0])

    # 6. SubGraph
    sg_name_off = fb.create_str(clean_name)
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

    # 7. Root Model
    desc_off = fb.create_str(
        f"ExyNova NCP v26 structural ENNC ({clean_name}; isa_verified={ISA_VERIFIED}, {ISA_STATUS})"
    )
    root_start = fb.offset()
    f_bufs = fb.put_rel(bvec)
    f_desc = fb.put_rel(desc_off)
    f_sgs = fb.put_rel(sgvec)
    f_ocs = fb.put_rel(ocvec)
    f_mver = fb.put_u32(211)
    root_off = fb.finish_table(
        [(0, f_mver), (1, f_ocs), (2, f_sgs), (3, f_desc), (4, f_bufs)],
        root_start,
    )

    ennc_bytes = fb.finish(root_off, b"ENNC")
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(ennc_bytes)
    return ennc_bytes


def _load_graph_from_source(source_or_v4_or_graph: Any) -> tuple[Any, str]:
    if isinstance(source_or_v4_or_graph, (Graph, ModelSpec, NpuPlan, dict)):
        name = (
            source_or_v4_or_graph.name
            if isinstance(source_or_v4_or_graph, (Graph, ModelSpec))
            else (
                source_or_v4_or_graph.model
                if isinstance(source_or_v4_or_graph, NpuPlan)
                else str(source_or_v4_or_graph.get("name", "exynova_npu"))
            )
        )
        return source_or_v4_or_graph, name

    path = Path(source_or_v4_or_graph)
    if not path.exists():
        raise FileNotFoundError(f"source not found: {path}")

    if path.is_file() and path.suffix.lower() == ".exyllm":
        with path.open("rb") as f:
            head = f.read(8)
        if len(head) >= 8 and head[:4] == b"ELLM":
            ver = struct.unpack_from("<I", head, 4)[0]
            if ver == 4:
                info = read_container(path, verify=True)
                if not info.verified:
                    raise ContainerError(f"{path}: failed container verification: {info.problems}")
                model_meta = info.manifest.get("model") or {}
                if "vocab_size" in model_meta and "dim" in model_meta:
                    spec = _spec_from_manifest_model(model_meta, default_name=path.stem)
                else:
                    core_sec = info.section("CORE")
                    if core_sec is None:
                        raise ContainerError(f"{path}: container has no CORE section")
                    with path.open("rb") as f:
                        f.seek(core_sec.offset)
                        cfg = read_core_config(f.read(128))
                    spec = ModelSpec(
                        name=path.stem,
                        architecture="llama",
                        vocab_size=cfg.vocab_size,
                        dim=cfg.dim,
                        hidden_dim=cfg.hidden_dim,
                        n_layers=cfg.n_layers,
                        n_heads=cfg.n_heads,
                        n_kv_heads=cfg.n_kv_heads,
                        max_seq_len=cfg.max_seq_len,
                        rms_eps=cfg.rms_eps,
                        rope_theta=cfg.rope_theta,
                        rope_mode=cfg.rope_mode,
                        bos_id=cfg.bos_id,
                        eos_id=cfg.eos_id,
                        alt_eos_id=cfg.alt_eos_id,
                        has_qkv_bias=cfg.has_qkv_bias,
                        source_format="exyllm-v4",
                    )
                return build_graph(spec, QuantPolicy()), spec.name
            with path.open("rb") as f:
                cfg = read_core_config(f.read(128))
            spec = ModelSpec(
                name=path.stem,
                architecture="llama",
                vocab_size=cfg.vocab_size,
                dim=cfg.dim,
                hidden_dim=cfg.hidden_dim,
                n_layers=cfg.n_layers,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                max_seq_len=cfg.max_seq_len,
                rms_eps=cfg.rms_eps,
                rope_theta=cfg.rope_theta,
                rope_mode=cfg.rope_mode,
                bos_id=cfg.bos_id,
                eos_id=cfg.eos_id,
                alt_eos_id=cfg.alt_eos_id,
                has_qkv_bias=cfg.has_qkv_bias,
                source_format="exyllm-v3",
            )
            return build_graph(spec, QuantPolicy()), spec.name

    if path.is_file() and path.suffix.lower() == ".json":
        try:
            plan_data = read_npu_plan(path)
            return plan_data, str(plan_data.get("model") or path.stem)
        except Exception:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return raw, str(raw.get("name") or path.stem)

    from .frontends.gguf import load_gguf
    from .frontends.hf import load_hf
    from .pipeline import detect_source

    kind = detect_source(path)
    if kind == "hf-safetensors":
        model = load_hf(path)
    elif kind == "gguf":
        model = load_gguf(path)
    else:
        raise ValueError(f"unsupported source kind {kind!r} for {path}")
    return build_graph(model.spec, QuantPolicy()), model.spec.name


def emit_ncp_v26_package(
    source_or_v4_or_graph: Any,
    out_nnc_path: str | Path,
    out_ncp_path: str | Path | None = None,
) -> dict[str, Any]:
    """Emit a structural NCP v26 binary wrapped in an ENNC ``.nnc`` container."""
    ir_obj, model_name = _load_graph_from_source(source_or_v4_or_graph)
    ncp_bytes, ncp_meta = build_ncp_v26_binary(ir_obj, model_name=model_name)

    if out_ncp_path is not None:
        ncp_out = Path(out_ncp_path)
        ncp_out.parent.mkdir(parents=True, exist_ok=True)
        ncp_out.write_bytes(ncp_bytes)

    ennc_out = Path(out_nnc_path)
    ennc_bytes = wrap_ncp_v26_in_ennc(
        ncp_bytes,
        model_name=ncp_meta["model_name"],
        input_shapes=ncp_meta["input_shapes"],
        output_shapes=ncp_meta["output_shapes"],
        out_path=ennc_out,
    )

    return {
        "ok": True,
        "nnc_path": str(ennc_out),
        "nnc_bytes": len(ennc_bytes),
        "nnc_sha256": hashlib.sha256(ennc_bytes).hexdigest(),
        "ncp_path": str(out_ncp_path) if out_ncp_path is not None else None,
        "ncp_bytes": len(ncp_bytes),
        "ncp_sha256": ncp_meta["sha256"],
        "model_name": ncp_meta["model_name"],
        "hdr_version": NCP_HDR_VERSION,
        "magic2_valid": True,
        "isa_verified": ISA_VERIFIED,
        "isa_status": ISA_STATUS,
        "ncp": ncp_meta,
    }
