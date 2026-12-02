"""Minimal TFLite-v3 / ENNC FlatBuffer builder used by the desktop converter self-test."""

from __future__ import annotations

import struct

def build_minimal_tflite_or_ennc(magic: bytes, description: str) -> bytes:
    """Build a valid minimal TFLite-v3 / ENNC FlatBuffer container (add op)."""
    if len(magic) != 4:
        raise ValueError("Magic must be 4 bytes")

    buf = bytearray(4096)
    head = len(buf)

    def offset() -> int:
        return len(buf) - head

    def prep(align_bytes: int, additional: int = 0) -> None:
        nonlocal head
        align_pad = (-((len(buf) - head) + additional)) % align_bytes
        head -= align_pad

    def put_bytes(b: bytes) -> int:
        nonlocal head
        head -= len(b)
        buf[head : head + len(b)] = b
        return offset()

    def put_u8(v: int) -> int:
        return put_bytes(struct.pack("<B", v))

    def put_u16(v: int) -> int:
        prep(2)
        return put_bytes(struct.pack("<H", v))

    def put_i32(v: int) -> int:
        prep(4)
        return put_bytes(struct.pack("<i", v))

    def put_u32(v: int) -> int:
        prep(4)
        return put_bytes(struct.pack("<I", v))

    def put_rel(target_off: int) -> int:
        prep(4)
        cur_field_off = offset() + 4
        rel = cur_field_off - target_off
        assert rel > 0, f"Invalid forward offset: {rel}"
        return put_u32(rel)

    def create_str(s: str) -> int:
        raw = s.encode("utf-8")
        prep(4, len(raw) + 1)
        put_u8(0)
        put_bytes(raw)
        return put_u32(len(raw))

    def create_i32_vec(vals: list[int]) -> int:
        prep(4, 4 * len(vals))
        for v in reversed(vals):
            put_i32(v)
        return put_u32(len(vals))

    def create_off_vec(targets: list[int]) -> int:
        prep(4, 4 * len(targets))
        for tgt in reversed(targets):
            put_rel(tgt)
        return put_u32(len(targets))

    def finish_table(vtable_slots: list[tuple[int, int]], body_start_off: int) -> int:
        # body_start_off is offset() BEFORE fields were pushed; head is at table start + 4
        # Pad table to 4 bytes and reserve 4-byte soffset to vtable
        table_body_len = offset() - body_start_off
        total_table_len = 4 + table_body_len
        pad = (-total_table_len) % 4
        if pad:
            put_bytes(b"\x00" * pad)
            total_table_len += pad
        table_off = offset() + 4  # after soffset
        vt_entries = [0] * (max((idx for idx, _ in vtable_slots), default=-1) + 1)
        for idx, field_off in vtable_slots:
            vt_entries[idx] = table_off - field_off
        # Write placeholder soffset, then vtable, then patch soffset
        put_u32(0)
        table_start_idx = head
        vt_size = 4 + 2 * len(vt_entries)
        for vo in reversed(vt_entries):
            put_u16(vo)
        put_u16(total_table_len)
        put_u16(vt_size)
        vt_start_idx = head
        struct.pack_into("<i", buf, table_start_idx, table_start_idx - vt_start_idx)
        return table_off

    # 1. Empty Buffer table
    b0_start = offset()
    b0 = finish_table([], b0_start)
    bvec = create_off_vec([b0])

    # 2. OperatorCode ADD (deprecated_code=0, version=1)
    oc_start = offset()
    f_ver = put_i32(1)
    f_dep = put_u8(0)
    oc0 = finish_table([(0, f_dep), (2, f_ver)], oc_start)
    ocvec = create_off_vec([oc0])

    # 3. Tensors x, y, out (shape=[1, 4], type=0 FLOAT32, buffer=0)
    shape_off = create_i32_vec([1, 4])
    t_offs = []
    for tname in ("x", "y", "out"):
        name_off = create_str(tname)
        t_start = offset()
        f_name = put_rel(name_off)
        f_shape = put_rel(shape_off)
        t_offs.append(finish_table([(0, f_shape), (3, f_name)], t_start))
    tvec = create_off_vec(t_offs)

    sg_in = create_i32_vec([0, 1])
    sg_out = create_i32_vec([2])
    op_in = create_i32_vec([0, 1])
    op_out = create_i32_vec([2])

    # 4. Operator ADD
    op_start = offset()
    f_op_out = put_rel(op_out)
    f_op_in = put_rel(op_in)
    f_op_idx = put_u32(0)
    op0 = finish_table([(0, f_op_idx), (1, f_op_in), (2, f_op_out)], op_start)
    opvec = create_off_vec([op0])

    # 5. SubGraph
    sg_name = create_str("main")
    sg_start = offset()
    f_sg_name = put_rel(sg_name)
    f_sg_ops = put_rel(opvec)
    f_sg_out = put_rel(sg_out)
    f_sg_in = put_rel(sg_in)
    f_sg_tensors = put_rel(tvec)
    sg0 = finish_table(
        [(0, f_sg_tensors), (1, f_sg_in), (2, f_sg_out), (3, f_sg_ops), (4, f_sg_name)],
        sg_start,
    )
    sgvec = create_off_vec([sg0])

    # 6. Root Model: version(0)=3, operator_codes(1), subgraphs(2), description(3), buffers(4)
    desc_off = create_str(description)
    root_start = offset()
    f_bufs = put_rel(bvec)
    f_desc = put_rel(desc_off)
    f_sgs = put_rel(sgvec)
    f_ocs = put_rel(ocvec)
    f_mver = put_u32(3)
    root_off = finish_table(
        [(0, f_mver), (1, f_ocs), (2, f_sgs), (3, f_desc), (4, f_bufs)],
        root_start,
    )

    # 7. File header: [root_offset:u32][magic:4B]
    prep(4, 8)
    root_idx = len(buf) - root_off
    put_bytes(magic)
    head -= 4
    struct.pack_into("<I", buf, head, root_idx - head)
    return bytes(buf[head:])

