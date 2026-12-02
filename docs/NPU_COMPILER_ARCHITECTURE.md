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
  - **Alignment:** The NCP v26 blob starts at `(len(flatbuffer_bytes) + 4095) & ~4095` (4096-byte page-aligned file offset, e.g. `0x1000` or `0x2000`), with `buffer_size == len(ncp_bytes)`.
- **Subgraph Tensor & Operator Wiring:**
  - Payload tensor: name `"NPU_BINARY"`, type `UINT8` (`3`), shape `[len(ncp_bytes)]`, `buffer = 1`.
  - `OperatorCode`: `builtin_code = 1013` (`ENN_NPU`), `version = 1`, `deprecated_builtin_code = 127`.
  - `Operator`: `inputs = [sg_inputs..., npu_binary_tensor_idx]`, `outputs = sg_outputs`, `builtin_options_type = 127` (`ENN_NPUOptions`), `target_hw = 4` (slot `9`).
  - `ENN_NPUOptions` (table slots: `0 = FlexBuffer byte vector`, `1 = binary filename string`): FlexBuffer root Map (`byte_width = 4`) with a `uint32` `KeyVector` length prefix (`len(items)`) immediately preceding `keys_vec`, carrying `SOC_TYPE`, `NCP_VERSION`, `NPUC_VERSION`, `NAME`, `ISA_VERIFIED`, and `ISA_STATUS`.

---

## 4. Verified `S5E8855` NCP v26 Binary Layout & Vector Strides

The NCP v26 binary begins with a `0xC8`-byte (200-byte) fixed header prefix followed immediately by contiguous 4-byte-aligned vector tables and then the body:

### Fixed Header Prefix (`0x00..0xC8`)

| Offset | Type / Size | Field | Value on S5E8855 (`ExyNova` / A56) |
|---|---|---|---|
| `0x00` | `uint32` | `magic1` | `0x0C0FFEE0` |
| `0x04` | `uint32` | `hdr_version` | `26` |
| `0x08` | `uint32` | `hdr_size` | `== body_offset` (200 + all header vector tables) |
| `0x0C` | `uint32` | `intrinsic_version` | `0x00000018` |
| `0x10` | `uint32` | `abi_version` | `0x03010100` |
| `0x14` | `char[20]` | `model_name` | ASCII null-padded name |
| `0x28..0x9B` | `29 x uint32` | Header scalars & vector descriptors | `body_ver = 0`, `body_offset = hdr_size`, `rq_vec_sz = 0`, `rq_vec_off = len(ncp_bytes)`, `unique_id = 0` |
| `0x9C..0xC3` | `40 B` | Reserved | Zeroed |
| `0xC4` | `uint32` | `magic2` | `0xC0DEC0DE` |

### Exact S5E8855 Vector Entry Strides

| Vector | Offset / Placement | Entry Stride | Layout / Notes |
|---|---|---|---|
| `addr_vec` | Starts at `0xC8` (`200`) | **16 B** | `4 x uint32` (`idx, mem_id, arena_offset, size`) |
| `mem_vec` | After `addr_vec` (4B-aligned) | **36 B** | `9 x uint32` (input, output, internal arena descriptors) |
| `pwrest_vec` / `intr_vec` | Empty (`cnt = 0`) | `—` | `0` entries in structural S5E8855 header |
| `grp_vec` | After `mem_vec` (4B-aligned) | **68 B** | `17 x uint32` (one group descriptor per stage/layer) |
| `thr_vec` | After `grp_vec` (4B-aligned) | **28 B** | `7 x uint32` (one thread descriptor per group) |
| `io_vec` | After `thr_vec` (4B-aligned) | **16 B** | `4 x uint32` (exact input/output bindings, or `0`) |
| `llc_vec` | After `io_vec` (4B-aligned) | **16 B** | `4 x uint32`, followed by 4-byte align to `body_offset == hdr_size` |

---

## 5. Clean-Room & Zero-GPL Policy (`BLK-05` Honesty)

1. **Zero GPL/AGPL:** All compiler code (`compiler/exynova_compile/ncp_v26.py`, `npu_tflite.py`, and standalone `exynova-npu` tools) is pure-Python, Apache-2.0, stdlib-only FlatBuffer/binary emission without GPL kernel headers or proprietary blobs.
2. **Honest `BLK-05` Guardrails:**
   - S5E8855's `cmdq isa` body microcode is proprietary to Samsung's closed `nncontainer-gen` / `NPUC` toolchain.
   - Clean-room binaries emitted by `ncp_v26.py` always set `ISA_VERIFIED = False` and `ISA_STATUS = "structural_only_blk05_closed_microcode"`.
   - Decomposed TFLite subgraphs (`npu_tflite.py`) always set `executable = False` and exclude `vendor_required` matmul/attention ops.
   - Real hardware NPU execution on `SM-A566B` uses verified vendor `.nnc` payloads (standalone or bundled as `NPU0` inside `.exyllm v4` via `npu-bundle`), while arbitrary LLM prefill/decode runs on the verified Xclipse 540 Vulkan compute backend.
