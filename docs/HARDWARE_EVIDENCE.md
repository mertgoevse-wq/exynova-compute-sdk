# Hardware-Evidenz – Samsung Galaxy A56 5G (`SM-A566B`)

Alle Angaben stammen direkt aus Messungen auf dem verbundenen Samsung Galaxy A56 5G (`<REDACTED_SERIAL>`, Android 17 SDK 37, Kernel `6.6.127-android15-8-abA566BXXSFDZK1-4k`) sowie dem Host-Testlauf unter Windows 11.

---

## 1. Xclipse 540 GPU — Vulkan 1.3.304 & OpenCL (`Hardwareverifiziert`)

### 1.1 Vulkan Capabilities (`test_vulkan_compute`)

| Eigenschaft | Gemessener Wert |
|---|---|
| **Device Name** | `Samsung Xclipse 540` (`0x144D` / `0x2300100`) |
| **Vulkan API / Driver** | `1.3.304` · Driver `1.4.1.1` (`SPAL Driver version: 25.3.21, git hash: df95828232`) |
| **Subgroup / Shared Mem** | Subgroup `64` · Shared Memory `32.768 Bytes` |
| **Workgroup Limits** | Max Size `[1024, 1024, 1024]`, Max Count `[65535, 65535, 65535]`, Max Invocations `1024` |
| **Memory** | Device Local `6564.0 MB` · Host Visible `6500.0 MB` |
| **Extensions / FP16+Int8** | `171` Extensions · `VK_KHR_shader_float16_int8 = true` |
| **Timestamp Period** | `39.062 ns` |

### 1.2 Vulkan Compute Kernel Verification (`test_vulkan_compute`, 0 Fehler)

| Kernel | Größe | `max_abs_err` vs CPU | GPU-Zeit |
|---|---|---|---|
| `Add` | `65.536` | `0.000e+00` (`tol 1e-4`) | `57.85 µs` |
| `Mul` | `65.536` | `0.000e+00` (`tol 1e-4`) | `55.74 µs` |
| `Relu` | `65.536` | `0.000e+00` (`tol 1e-4`) | `61.56 µs` |
| `SiLU` | `16.384` | `9.537e-07` (`tol 1e-4`) | `13.28 µs` |
| `Softmax` | `64 × 256` | `3.725e-09` (`tol 1e-4`) | `27.73 µs` |
| `MatMul` | `128 × 128` | `0.000e+00` (`tol 1e-4`) | `229.61 µs` |
| `MatMul` | `256 × 256` | `0.000e+00` (`tol 1e-3`) | `1753.20 µs` (`1.751 ms` P50 / `19.16 GFLOPS`) |

### 1.3 MatMul `256×256` Benchmark (CPU vs. Xclipse 540 Vulkan)

- **CLI (`exynova_cli bench --size 256 --iters 10`):** CPU P50 `47.07 ms` (`0.713 GFLOPS`) vs. Vulkan GPU P50 `1.754 ms` (`19.128 GFLOPS`, `max_err = 0.00e+00`, **26.8×** Speedup).
- **Android App (`ExyNovaHardwareLab-debug.apk`):** CPU `50.04 ms` (`0.671 GFLOPS`) vs. Vulkan GPU P50 `1.447 ms` / P95 `1.449 ms` (**23.186 GFLOPS**, **34.58×** Speedup, `max_abs_err = 0`).

### 1.4 OpenCL Probe (`Hardwareverifiziert`)

- `/vendor/etc/public.libraries.txt` führt `libOpenCL.so` explizit als Public Library.
- Live-Probe über `/vendor/lib64/libOpenCL.so` (`libSGPUOpenCL.so`): `1` Plattform (`Samsung Mobile GPU Platform`), `1` GPU (`Samsung Xclipse 540`), Treiber `3.546, 1cda690147`.

---

## 2. Samsung NPU (Exynos 1580) — ENN vs. NNAPI (`Hardwareverifiziert`)

### 2.1 NNAPI-Status (Android 17)

- `dumpsys neuralnetworks`: Service fehlt.
- `probe_nnapi()` über `libneuralnetworks.so`: liefert nur `1` Gerät (`nnapi-reference`, `type=CPU(2)`, `ver=A566BXXSFDZK1`) — **kein** NPU-Hardware-Accelerator verfügbar.

### 2.2 Samsung ENN (`libenn_public_api_cpp.so`, `ENN_VERSION_2.3.30`)

| Ausführungskontext | `EnnInitialize()` | Modell-Ausführung (`SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc`) | Logcat / Kernel-Diagnose |
|---|---|---|---|
| **ADB Shell (`u:r:shell:s0`)** | ❌ `ENN_RET_FAILED (1)` | Nicht möglich (`BR_FAILED_REPLY: -1 Operation not permitted`) | Weckt Lazy-Service `IEnnInterfaceAidl/default`, Binder lehnt Callback/Init für `shell` ab |
| **Android App (`com.exynova.lab`, `untrusted_app`)** | ✅ `ENN_RET_SUCCESS (0)` (`Meta[0x70]="302"`) | ✅ Geöffnet (`13.64 ms`), Puffer allokiert, ausgeführt (`7.03 ms`, `ENN_RET_SUCCESS`, nicht-leerer Output `FNV1a=0xf8602fe576a395bb`) | `ENN_FRAMEWORK` (HAL PID 5364): `NPU/DSP UD, validate fd(25/26)`, `NpuUserDriver::CommitSubGraph()`, `Unload Accelerator(1)` + `Accelerator(4)` |

**Wichtige Transparenz-Notiz:** Während `ENN_FRAMEWORK` im Lazy-HAL nachweislich `NpuUserDriver::CommitSubGraph()` und `Accelerator(1)/(4)` loggt, blieb `/proc/interrupts` Eintrag `319: GICv3 341 exynos-npu` während des Laufs auf `0` (dieser Treiberpfad nutzt entweder den Mailbox-Interrupt ohne GICv3-341-Zählung oder ein Polling/Sub-Unit-Schema). Weitere `.nnc`-Modelle (`B2BSFNet.nnc`, `SRIBMidas_aiCLARITY_2X_V200_INT16_rose.nnc`) sowie `custom_mode_config.json` (Profil `100010`: NPU `1066 MHz`, DNC `800 MHz`, `2048 KB` LLC) sind per `tools/nnc_inspect.py` dokumentiert.

---

## 3. ExyNova Compiler & Heterogeneous Runtime (`Hardwareverifiziert` + `Host-getestet`)

- **A56 Strict `GPU_ONLY` (`exynova_cli run demo.exyn gpu`):** 4/4 Knoten (`matmul_1`, `bias_1`, `relu_1`, `matmul_2`) auf `GPU_VULKAN` ausgeführt (`23.45 ms`, `fallback=NO`).
- **A56 Heterogen `AUTO` (in `ExyNovaHardwareLab` App):** `matmul_1` (`9231.33 µs`) & `matmul_2` (`863.32 µs`) auf `GPU_VULKAN`; `bias_1` (`2.19 µs`) & `relu_1` (`0.43 µs`) auf `CPU_REFERENCE`, gesamt `10.10 ms`, `any_fallback=false`.
- **Host CTest (`MSVC Release`):** `4/4` Test-Suites bestanden (`test_vulkan_probe` 38/38, `test_cpu_ref`, `test_compiler_ir` 46/46, `test_sdk_e2e` 37/37).
