#!/usr/bin/env python3
"""Generate a minimal valid SPIR-V compute shader for out[i] = a[i] + b[i].

GLSL source:
    #version 450
    layout(local_size_x = 256) in;
    layout(set = 0, binding = 0) buffer A { float a[]; };
    layout(set = 0, binding = 1) buffer B { float b[]; };
    layout(set = 0, binding = 2) buffer Out { float out[]; };
    void main() { uint i = gl_GlobalInvocationID.x; out[i] = a[i] + b[i]; }

Outputs a C-style uint32_t array literal suitable for embedding in test_vulkan_compute.cpp.

SPIR-V-Syntax: Jede Anweisung besteht aus einem einzigen 32-bit Header-Wort
    header = (word_count << 16) | opcode
gefolgt von den Operanden. word_count umfasst den Header selbst.
Das Modul beginnt mit einem 5-Wort-Header (kein OpCode), danach kommen die
Instruktionen hintereinander weg.
"""
from __future__ import annotations


# ── helpers ──────────────────────────────────────────────────────────────────
def _str_words(text: str) -> list[int]:
    """Encode null-terminated ASCII string as little-endian u32 words."""
    b = text.encode("ascii") + b"\x00"
    while len(b) & 3:
        b += b"\x00"
    return [int.from_bytes(b[i : i + 4], "little") for i in range(0, len(b), 4)]


class Builder:
    """Minimal SPIR-V module builder that auto-computes word counts.

    Intern speichert Builder alle instruktions-Wörter in self.buf.
    `emit(opcode, *ops)` berechnet automatisch die richtige Wortanzahl
    und hängt den gepackten Header + Operanden an self.buf an.
    `new_id()` gibt eine frisch allokierte Result-ID zurueck.
    """

    def __init__(self) -> None:
        self.ids: list[int] = []
        self.buf: list[int] = []

    def new_id(self) -> int:
        rid = len(self.ids)
        self.ids.append(rid)
        return rid

    def emit(self, opcode: int, *ops: int) -> None:
        """Emit one SPIR-V instruction.

        SPIR-V-Instruktionsheader werden als ein 32-bit Word gekoppelt:
            header = (word_count << 16) | opcode
        word_count beinhaltet den Header selbst und wird auf gerade Zahl
        aufgefuellt (SPIR-V Requirement).
        """
        n = 1 + len(ops)          # totale Wortanzahl incl. Header
        if n & 1:
            n += 1                # auffuellen auf gerade
        header = (n << 16) | opcode
        instr = [header] + list(ops)
        while len(instr) < n:
            instr.append(0)       # Padding
        self.buf.extend(instr)

    def result_id(self) -> int:
        """Next ID that would be produced by new_id()."""
        return len(self.ids)


# ── build SPIR-V module ------------------------------------------------------
def build() -> list[int]:
    g = Builder()

    # ── allocate type IDs ─────────────────────────────────────────────────
    void_ty      = g.new_id()   # %0
    uint_ty      = g.new_id()   # %1
    float_ty     = g.new_id()   # %2
    vec3u_ty     = g.new_id()   # %3

    rtarr_a      = g.new_id()   # %4
    struct_a     = g.new_id()   # %5
    ptr_sab_ty   = g.new_id()   # %6

    rtarr_b      = g.new_id()   # %7
    struct_b     = g.new_id()   # %8
    ptr_sbb_ty   = g.new_id()   # %9

    rtarr_o      = g.new_id()   # %10
    struct_o     = g.new_id()   # %11
    ptr_sob_ty   = g.new_id()   # %12

    var_a        = g.new_id()   # %13
    var_b        = g.new_id()   # %14
    var_o        = g.new_id()   # %15

    ptr_input_ty = g.new_id()   # %16  ptr<Input, vec<uint,3>>
    gid_var      = g.new_id()   # %17

    sptr_f       = g.new_id()   # %18  ptr<StorageBuffer,float>

    zero_const   = g.new_id()   # %19
    gid_vec      = g.new_id()   # %20
    idx          = g.new_id()   # %21

    chain_a      = g.new_id()   # %22
    chain_b      = g.new_id()   # %23
    chain_o      = g.new_id()   # %24

    a_load       = g.new_id()   # %25
    b_load       = g.new_id()   # %26
    sum_f        = g.new_id()   # %27

    fn_type      = g.new_id()   # %28
    fn_main      = g.new_id()   # %29
    lbl_entry    = g.new_id()   # %30

    ext_id       = g.new_id()   # %31  ExtInstImport result
    bound        = g.result_id()  # final high-id for header word

    # ── module header (5 raw u32 words, NOT instructions) ─────────────────
    hdr = [
        0x07230203,           # magic SPIR-V
        0x00010000,           # version 1.0
        0x00000000,           # generator = 0
        bound,                # bound (placeholder, overwritten below)
        0x00000000,           # schema = 0 (Logical)
    ]

    # ── ExtInstImport "GLSL.std.450" ────────────────────────────────────────
    s_glsl = _str_words("GLSL.std.450")
    g.emit(0x0001, ext_id, *s_glsl)         # OpExtInstImport %ext_id "GLSL.std.450"

    # ── Capabilities / Memory model ─────────────────────────────────────────
    g.emit(0x0015, 0)                          # OpCapability Shader              wc=2
    g.emit(0x001F, 0, 0)                       # OpMemoryModel Logical GLSLstd450 wc=3

    # ── EntryPoint ──────────────────────────────────────────────────────────
    entry_str = _str_words("")
    g.emit(0x0010, fn_main, 0, *entry_str)    # OpEntryPoint GLCompute %fn_main "" wc=4+

    # ── ExecutionMode ───────────────────────────────────────────────────────
    g.emit(0x001E, fn_main, 5, 256, 1, 1)     # OpExecutionMode LocalSize 256 1 1 wc=6

    # ── Type declarations ───────────────────────────────────────────────────
    g.emit(0x0002, void_ty)                    # OpTypeVoid
    g.emit(0x0004, uint_ty, 32, 0)             # OpTypeInt 32 unsigned
    g.emit(0x0006, float_ty, 32)               # OpTypeFloat 32
    g.emit(0x000B, vec3u_ty, uint_ty, 3)       # OpTypeVector
    g.emit(0x00BD, rtarr_a, float_ty)          # OpTypeRuntimeArray
    g.emit(0x00BD, rtarr_b, float_ty)
    g.emit(0x00BD, rtarr_o, float_ty)

    # ── Struct declarations ─────────────────────────────────────────────────
    g.emit(0x000D, struct_a, rtarr_a, 0)       # OpTypeStruct
    g.emit(0x000D, struct_b, rtarr_b, 0)
    g.emit(0x000D, struct_o, rtarr_o, 0)

    # ── Pointer types ───────────────────────────────────────────────────────
    g.emit(0x0021, ptr_sab_ty, 0x15, struct_a) # ptr<StorageBuffer, struct_a>
    g.emit(0x0021, ptr_sbb_ty, 0x15, struct_b)
    g.emit(0x0021, ptr_sob_ty, 0x15, struct_o)

    # ── Variables ───────────────────────────────────────────────────────────
    g.emit(0x000D, var_a, ptr_sab_ty, 0x15)    # OpVariable StorageBuffer
    g.emit(0x000D, var_b, ptr_sbb_ty, 0x15)
    g.emit(0x000D, var_o, ptr_sob_ty, 0x15)

    # ── gl_GlobalInvocationID input variable ────────────────────────────────
    g.emit(0x0021, ptr_input_ty, 0, vec3u_ty)  # ptr<Input, vec3uint>
    g.emit(0x000D, gid_var, ptr_input_ty, 0)   # OpVariable Input

    # ── Constant zero ───────────────────────────────────────────────────────
    g.emit(0x00C2, zero_const, uint_ty, 0)     # OpConstant

    # ── ptr<StorageBuffer, float> for access chains ────────────────────────
    g.emit(0x0021, sptr_f, 0x15, float_ty)     # ptr<StorageBuffer, float>

    # ── Function type + declaration ─────────────────────────────────────────
    g.emit(0x0020, fn_type, void_ty, void_ty, 0)  # OpTypeFunction
    g.emit(0x0006, fn_main, fn_type, 0)          # OpFunction (no ReturnType needed)

    # ── Entry block ─────────────────────────────────────────────────────────
    g.emit(0x0013, lbl_entry)                  # OpLabel

    # ── Load global invocation ID vector ────────────────────────────────────
    g.emit(0x0020, gid_vec, gid_var)           # OpLoad
    # ── Extract x component ─────────────────────────────────────────────────
    g.emit(0x001D, idx, gid_vec, 0)            # OpCompositeExtract

    # ── Access chains: &A[idx], &B[idx], &Out[idx] ─────────────────────────
    g.emit(0x008C, chain_a, sptr_f, var_a, 0, idx)
    g.emit(0x008C, chain_b, sptr_f, var_b, 0, idx)
    g.emit(0x008C, chain_o, sptr_f, var_o, 0, idx)

    # ── Loads ───────────────────────────────────────────────────────────────
    g.emit(0x0020, a_load, chain_a)            # OpLoad
    g.emit(0x0020, b_load, chain_b)

    # ── Compute ─────────────────────────────────────────────────────────────
    g.emit(0x006C, sum_f, a_load, b_load)      # OpFAdd

    # ── Store ───────────────────────────────────────────────────────────────
    g.emit(0x0021, chain_o, sum_f)             # OpStore

    # ── Return + FunctionEnd ────────────────────────────────────────────────
    g.emit(0x0014)                              # OpReturn        wc=1
    g.emit(0x0008)                              # OpFunctionEnd   wc=1

    # ── Decorations ─────────────────────────────────────────────────────────
    # Block decoration
    g.emit(0x0005, var_a, 0x0009)              # OpDecorate var_a Block
    g.emit(0x0006, var_a, 0x0007, 0)           # DescriptorSet = 0
    g.emit(0x0006, var_a, 0x0006, 0)           # Binding = 0
    g.emit(0x0005, var_b, 0x0009)
    g.emit(0x0006, var_b, 0x0007, 0)
    g.emit(0x0006, var_b, 0x0006, 1)
    g.emit(0x0005, var_o, 0x0009)
    g.emit(0x0006, var_o, 0x0007, 0)
    g.emit(0x0006, var_o, 0x0006, 2)

    # MemberOffset decorations
    g.emit(0x0008, struct_a, 0, 0x0003, 0)    # OpMemberDecorate Offset 0
    g.emit(0x0008, struct_b, 0, 0x0003, 0)
    g.emit(0x0008, struct_o, 0, 0x0003, 0)

    # BuiltIn decoration on gl_GlobalInvocationID
    g.emit(0x0007, gid_var, 0x0029)           # OpDecorate gid_var BuiltIn GlobalInvocationId

    # ── Assemble module ─────────────────────────────────────────────────────
    buf = list(hdr)
    buf[3] = bound                               # overwrite placeholder with real bound
    buf.extend(g.buf)                             # append all instructions

    return buf


# ── output --------------------------------------------------------------------
def main() -> None:
    words = build()
    print(f"# SPIR-V: {len(words)} words ({len(words) * 4} bytes, bound={words[3]})")
    # Self-validation
    pos = 5
    valid = True
    while pos < len(words):
        h = words[pos]
        wc = h >> 16
        opc = h & 0xFFFF
        if wc == 0:
            print(f"  VALIDATION ERROR at pos {pos}: wc=0, opcode=0x{opc:04X}")
            valid = False
            break
        end = pos + wc
        if end > len(words):
            print(f"  VALIDATION ERROR at pos {pos}: wc={wc} overflows (buf_len={len(words)})")
            valid = False
            break
        pos = end
    if valid:
        print(f"  Validated OK: consumed {pos} words, pos={pos}, buf_len={len(words)}")
    else:
        print("  FAILED — do not embed this SPIR-V!")
    print("static const uint32_t g_compute_spv[] = {")
    for i in range(0, len(words), 8):
        chunk = words[i : i + 8]
        comma = "," if i + 8 < len(words) else ""
        print("    " + ", ".join(f"0x{w:08X}" for w in chunk) + comma)
    print("};")


if __name__ == "__main__":
    main()
