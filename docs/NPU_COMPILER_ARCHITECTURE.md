# Exynos NPU Compiler & Binary Architecture (`S5E8855` / Galaxy A56 5G)

This document records the clean-room, evidence-driven architecture of the ExyNova NPU compiler pipeline for Samsung Exynos 1580 (`S5E8855` / `SM-A566B`), grounded in direct device measurements (`ENN_VERSION_2.3.30`) and verified `.nnc` container inspections.

---

## 1. Execution & Compilation Stack Overview

```mermaid
flowchart TD
    IR["ExyNova IR / ModelSpec / NpuPlan\n(compiler/exynova_compile/)"]
    TFL["Decomposed TFLite v3 Subgraph\n(npu_tflite.py -> TFL3, executable=False)"]
    NCP["Clean-Room NCP v26 Structural Emitter\n(ncp_v26.py -> 0xC8 + S5E8855 Vector Tables)"]
    ENNC["ENNC v211 FlatBuffer Container (.nnc)\nExternal 4096-aligned Buffer[1], NPU_BINARY, TargetHw=4"]
    HYB["Hybrid .exyllm v4 Bundle\n(npu-bundle -> CORE/TOK/PLAN + NPU0)"]
    ENN["ENN 2.3.30 User API (untrusted_app)\nlibenn_public_api_cpp.so (mangled _ZN3enn3api*)"]
    HAL["Lazy AIDL HAL\nIEnnInterfaceAidl/default -> NpuUserDriver"]
    VS4L["Kernel Driver (/dev/vertex10, npu.ko)\nVS4L_VERTEXIOC_S_GRAPH (USER_API_VERSION=5)"]

    IR --> TFL
    IR --> NCP --> ENNC --> HYB
    ENNC --> ENN --> HAL --> VS4L
    HYB --> ENN
```

### Target & Runtime Boundaries

| Component | Observed Behavior on `SM-A566B` (`S5E8855`) | Notes |
|---|---|---|
| **Samsung Exynos AI LiteCore 1.2** | Publicly targets **E9955 (Exynos 2500)** & **E9965 (Exynos 2600)** only | `S5E8855` (Exynos 1580) is not a supported compilation target; host libs are `x86_64` Linux and runtime is `arm64` Android. |
| **Android NNAPI** | `dumpsys neuralnetworks`: no service; 0 vendor HALs | Only `/apex/com.android.neuralnetworks/lib64/libneuralnetworks.so` stub exists; `nnapi-reference` only. |
| **ENN 2.3.30 (`untrusted_app`)** | `EnnInitialize() == ENN_RET_SUCCESS` with `<uses-native-library>` | Verified end-to-end on `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` and `NPU0` hybrid `.exyllm v4`. |
| **ENN 2.3.30 (`adb shell`)** | `EnnInitialize() == ENN_RET_FAILED (1)` | `u:r:shell:s0` is blocked by SELinux/Binder (`BR_FAILED_REPLY` `-1`) and `/dev/vertex10` (`crw-r--r-- system:system`). |
| **`libenn_public_api_cpp.so`** | Exports 82 Itanium-mangled `_ZN3enn3api*` symbols | No unmangled C exports; C++ thunks reorder arguments relative to `libenn_user.samsung_slsi.so` (e.g., `EnnGetBuffersInfo(info*, model_id)`). |

---

## 2. Live Kernel Flow (`NpuUserDriver` → `/dev/vertex10` → `VS4L`)

1. **Binder & AIDL Dispatch:** Inside an Android app process (Zygote-managed Binder threadpool; calling `ABinderProcess_startThreadPool()` is safe, while `ABinderProcess_setThreadPoolMaxThreadCount()` triggers `SIGABRT`), `EnnOpenModel` transfers the `.nnc` container over `IEnnInterfaceAidl/default` to `vendor.samsung_slsi.hardware.enn_aidl-service`.
2. **`NncParseStrategy` (`libenn_model.so`):**
   - Checks `Model.version` (`schema_version >= 200`; A56 production models use `211`).
   - Dispatches each `Operator` by `TargetHw` (VTable slot `9`, offset `0x16`):
     - `0`: CPU (not registered in A56 lazy HAL)
     - `1`: ENN CPU / fallback
     - `2`: `GpuUserDriver` (OpenCL)
     - `3`: DSP (invalid on S5E8855 HAL)
     - `4`: `NpuUserDriver` (`ENN_NPU` builtin code `1013`, `ENN_NPUOptions` builtin options type `127`)
3. **Kernel Submission (`VS4L`):**
   - `NpuUserDriver::CommitSubGraph()` passes the `NPU_BINARY` DMA-BUF descriptor (`struct drv_usr_share`, `USER_API_VERSION = 5`) to `/dev/vertex10` via `VS4L_VERTEXIOC_S_GRAPH` (`VS4L_S_GRAPH`).
   - **Verified Hardware Probe Result (`a56_ncp26_cleanroom_probe.json`):** Clean-room structural `ENNC v211` + `TargetHw = 4` passes FlatBuffer parsing and reaches `VS4L S_GRAPH` inside `npu.ko`, where the kernel driver rejects the uncompiled structural body with:
     ```text
     RequestUniqueId v5 Failed, errno(14)   (EnnOpenModel -> ENN_RET_FAILED (1))
     ```
   - This pinpoints `BLK-05` precisely at the `VS4L_S_GRAPH` kernel boundary: container framing and header parsing succeed, and only Samsung's proprietary `cmdq isa` body microcode is missing.

---

## 3. Verified `ENNC v211` Container Format (`SRIB_HumanSegVideoLite`)

Measured directly from `/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` via [`tools/nnc_inspect.py`](../tools/nnc_inspect.py):

- **File identifier:** `"ENNC"` at bytes `0x04..0x07`, FlatBuffer root table offset at `0x00..0x03`.
- **Root `Model` table:** `schema_version = 211` (slot `0`).
- **External Page-Aligned `Buffer[1]`:**
  - `buffers[0]`: empty `Buffer` table for runtime activation tensors.
  - `buffers[1]`: **external** buffer descriptor — `Buffer.data` (slot `0`) is omitted; `Buffer.offset` (slot `1`, `uint64`) and `Buffer.size` (slot `2`, `uint64`) point directly to the NCP v26 payload appended after the FlatBuffer.
  - **Alignment & Trailing NUL:** The NCP v26 blob starts at `(len(flatbuffer_bytes) + 4095) & ~4095` (4096-byte page-aligned file offset, e.g. `0x1000` or `0x2000`). Inside `Buffer[1]`, `buffer_size == len(ncp_bytes) + 1` (emitting `ncp_bytes + b"\x00"`), while the `NPU_BINARY` tensor shape is `[len(ncp_bytes)]`.
- **Subgraph Tensor & Operator Wiring:**
  - Payload tensor: name `"NPU_BINARY"`, type `UINT8` (`3`), shape `[len(ncp_bytes)]`, `buffer = 1`.
  - `OperatorCode`: `builtin_code = 1013` (`ENN_NPU`), `version = 1`, `deprecated_builtin_code = 127`.
  - `Operator`: `inputs = [sg_inputs..., npu_binary_tensor_idx]`, `outputs = sg_outputs`, `builtin_options_type = 127` (`ENN_NPUOptions`), `target_hw = 4` (slot `9`).
  - `ENN_NPUOptions` (table slots: `0 = FlexBuffer byte vector`, `1 = binary filename string`): FlexBuffer root Map (`byte_width = 4`) with a `uint32` `KeyVector` length prefix (`len(items)`) immediately preceding `keys_vec`, carrying `SOC_TYPE`, `NCP_VERSION`, `NPUC_VERSION`, `NAME`, `ISA_VERIFIED`, and `ISA_STATUS`.
- **Standard-Op ENNC v211 Benchmarking (`build_enn_standard_op_nnc`):**
  - Synthesizes single-op `ENNC` schema `v211` containers with `Operator.TargetHw` (slot `9` = `1` CPU or `2` GPU) and standard TFLite `BuiltinOptions` (`ADD = 0 / AddOptions(11)`, `MUL = 18 / MulOptions(21)`, `FULLY_CONNECTED = 9 / FullyConnectedOptions(8)`, `CONV_2D = 3 / Conv2DOptions(1)`) plus ENNC v211 tensor slots (`5=1`, `8=prev_ops`, `9=next_ops`, `11=100`).

---

## 4. Verified `S5E8855` NCP v26 Binary Layout & Vector Strides

The NCP v26 binary begins with a `0xC8`-byte (200-byte) fixed header prefix followed immediately by contiguous vector tables and then the 48-byte-aligned `cmdq` body:

### Fixed Header Prefix (`0x00..0xC8`)

| Offset | Type / Size | Field | Value on S5E8855 (`ExyNova` / A56) |
|---|---|---|---|
| `0x00` | `uint32` | `magic1` | `0x0C0FFEE0` |
| `0x04` | `uint32` | `hdr_version` | `26` |
| `0x08` | `uint32` | `hdr_size` | `== body_offset` (16B-aligned after `llc_vec`; `784` with 1 `llc_vec` entry, `848` on `SRIB_HumanSegVideoLite`) |
| `0x0C` | `uint32` | `intrinsic_version` | `0x00000018` |
| `0x10` | `uint32` | `abi_version` | `0x03010100` |
| `0x14` | `char[20]` | `model_name` | ASCII null-padded name |
| `0x28..0x9B` | `29 x uint32` | Header scalars & vector descriptors | `priority = 0`, `workload_cycles = 1`, `comp_kops = 0`, `body_ver = 0`, `body_offset = hdr_size`, `io_vec_cnt = 0`, `io_vec_off = body_offset`, `rq_vec_sz = 0`, `rq_vec_off = len(ncp_bytes)`, `unique_id = 0` |
| `0x9C..0xC3` | `40 B` | Reserved | Zeroed |
| `0xC4` | `uint32` | `magic2` | `0xC0DEC0DE` |

### Exact S5E8855 Kernel-Validated Vector Tables (`SRIB_HumanSegVideoLite` Invariants)

| Vector | Offset / Placement | Entry Stride | Layout / Notes |
|---|---|---|---|
| `addr_vec` | Starts at `0xC8` (`200`), **9 entries** (`144 B`) | **16 B** | `(idx, master_offset, flags, size_bytes)`: `0` = `CUCODE` (`1 MiB = 1048576`), `1..4` = descriptor slots (`size=0`), `5` = `IN_FMAP`, `6` = `WEIGHT` (`master_offset = align_up(hdr_size + body_size, 4096)`), `7` = `IMB` (`max(65536, arena_bytes)`), `8` = `OT_FMAP` |
| `mem_vec` | Starts at `+344`, **9 entries** (`324 B`) | **36 B** | `9 x uint32` `(mem_type, dim_n, dim_h, dim_w, dim_c, s0, s1, fmt_flags, addr_vec_index)`: `0` (`CUCODE`: `type=3, addr=0`), `1..4` (`types=4,5,6,6, addr=1..4`), `5` (`IN_FMAP`: `type=0, fmt=64, addr=5`), `6` (`WEIGHT`: `type=7, dims=(1,1,1,1), s=(1,1), addr=6`), `7` (`IMB`: `type=2, dims=(1,1,1,1), s=(1,1), fmt=1, addr=7`), `8` (`OT_FMAP`: `type=1, fmt=192, addr=8`) |
| `pwrest_vec` / `intr_vec` | Empty (`cnt = 0`) | `—` | `pwrest_vec_off = 0, pwrest_vec_cnt = 0`; `intr_vec_off = 668, intr_vec_cnt = 0` |
| `grp_vec` | Starts at `+668`, **1 entry** (`68 B`) | **68 B** | `(0, 0, 1, body_size, 0, 0, 1, 0, 0, 0, 0, 0, 0, body_size, 0, 0, body_size)` |
| `thr_vec` | Starts at `+736`, **1 entry** (`28 B`) | **28 B** | `(0, 0, 8, 0, 0, 0, 0)` |
| `llc_vec` | Starts at `+764`, `1..N` entries | **16 B** | `4 x uint32` (clean-room default `1` entry `(0, 0, 524288, 128)`), followed by 16-byte align to `body_offset == hdr_size` |
| `io_vec` | `io_vec_off = body_offset`, `cnt = 0` | **16 B** | `0` entries in S5E8855 binaries (I/O bound via `mem_vec[5]` & `mem_vec[8]`) |

---

## 5. Clean-Room S5E8855 `cmdq` Packet Framing (`decode_s5e8855_cmdq_stream`)

Inspection across all 9 on-device and sister S5E8855 `.nnc` models (`SRIB_HumanSegVideoLite`, `aifrc.nnc`, `B2BSFNet.nnc`, `denoise_model`, `SRIB_SID`, `SRIBMidas_*`) reveals a uniform **48-bit (6-byte) little-endian `<HI` (`hdr16`, `arg32`)** packet stream:

- **Alignment invariant:** Every observed `body_size` is divisible by **48 bytes** (`lcm(6, 16) = 48`), because 6-byte packets are tail-padded with `0x000000000000` (`NOP_PAD`) words to a 16-byte boundary (e.g., 5 trailing `NOP_PAD` packets = `30 B` in both `SRIB_HumanSegVideoLite` and `aifrc.nnc`).
- **`hdr16` bitfields:**
  - `op6 = hdr16 & 0x3F` (6-bit opcode/command class)
  - `sub_idx = (hdr16 >> 6) & 0x1F` (5-bit slot/sub-register index, stepping `hdr16` by `0x40` so `low8` cycles through `base + {0x00, 0x40, 0x80, 0xC0}`)
  - `unit = (hdr16 >> 11) & 0x1F` (5-bit engine/subunit selector)
- **Observed Opcode Classes (`SRIB_HumanSegVideoLite` `76,152` pkts / `aifrc.nnc` `248,152` pkts):**

| `op6` (`hdr16 & 0x3F`) | Class | Observed Framing & Counts | Structural Role |
|---|---|---|---|
| `0x04` | `REG_WRITE_*` (`0x04`/`0x44`/`0x84`/`0xC4`) | `4,922` pkts (`HumanSeg`), `27,437` pkts (`aifrc`) | Engine/channel register & config writes (`0x0044`, `0x0084`, `0x00C4`, `0x0604..0x07C4`) |
| `0x3C` / `0x3D` | `CMDQ_TILE_DESC` / `CMDQ_DMA_DESC` | `30,050` pkts (`HumanSeg`), `59,094` pkts (`aifrc`) | Dominant tile/DMA/address descriptor setup |
| `0x02`, `0x0A`, `0x12`, `0x16`, `0x1A` | `EXEC`/`GEOM`/`LOOP`/`STRIDE`/`MODE` | `16,586` pkts (`HumanSeg`), `73,268` pkts (`aifrc`) | Geometry, loop, stride, and execution control |
| `0x08`, `0x07` | `CMDQ_MASK_BARRIER` / `CMDQ_SYNC_07` | `6,765` pkts (`HumanSeg`), `20,004` pkts (`aifrc`) | Masking and synchronization barriers |
| `0x00` (`hdr16=0, arg32=0`) | `NOP_PAD` | `5` tail pkts (`30 B`) in both models | 16B/48B stream alignment padding |

Clean-room disassembly (`decode_s5e8855_cmdq_stream`) and NOP/framing generation (`encode_s5e8855_cmdq_nop_stream`) operate strictly on packet framing without embedding proprietary weights or vendor instruction blobs (`isa_verified = False`, `layout_v26_matched = True`).

---

## 6. Clean-Room & Zero-GPL Policy (`BLK-05` Honesty)

1. **Zero GPL/AGPL:** All compiler code (`compiler/exynova_compile/ncp_v26.py`, `npu_tflite.py`, and standalone `exynova-npu` tools) is pure-Python, Apache-2.0, stdlib-only FlatBuffer/binary emission without GPL kernel headers or proprietary blobs.
2. **Honest `BLK-05` Guardrails:**
   - S5E8855's `cmdq isa` body microcode is proprietary to Samsung's closed `nncontainer-gen` / `NPUC` toolchain.
   - Clean-room binaries emitted by `ncp_v26.py` always set `ISA_VERIFIED = False` and `ISA_STATUS = "structural_only_blk05_closed_microcode"` (only live `/dev/vertex10` execution with numerical match may flip `isa_verified`).
   - Decomposed TFLite subgraphs (`npu_tflite.py`) always set `executable = False` and exclude `vendor_required` matmul/attention ops.
   - Real hardware NPU execution on `SM-A566B` uses verified vendor `.nnc` payloads (standalone or bundled as `NPU0` inside `.exyllm v4` via `npu-bundle`), while arbitrary LLM prefill/decode runs on the verified Xclipse 540 Vulkan compute backend.
