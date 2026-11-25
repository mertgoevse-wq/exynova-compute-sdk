# ExyNova Compute SDK

**Heterogeneous Compiler, Runtime & Hardware Research SDK für Samsung Exynos 1580 (`S5E8855` / Galaxy A56 5G)**

> *Unlock the compute potential through engineering, not assumptions.*

---

## Überblick

**ExyNova** ist ein modular aufgebautes C++17/C11-Compute-SDK mit eigener Intermediate Representation (`ExyNova IR v1`), heterogenem Graph-Partitionierer, binärem Artefaktformat (`.exyn`), nativer **ExyNova Hardware Lab Android-App** (`android/`) sowie verifizierten Hardware-Backends für **ARM64 CPU**, **Samsung Xclipse 540 GPU (Vulkan 1.3 Compute)** und **Samsung Exynos NPU (`libenn_public_api_cpp.so` / `ENN_VERSION_2.3.30`)**.

### Systemarchitektur

```mermaid
flowchart LR
    subgraph Frontend["Compiler & IR (ExyNova IR v1)"]
        G["Tensor Graph\n(FP32/FP16/INT16/INT8)"] --> OPT["Validation, Shape Inference,\nDCE & Operator Fusion"]
        OPT --> PART["Heterogeneous Partitioner\n(Exynos1580Profile)"]
        PART --> ART[".exyn Artifact\n(EXYN Magic + CRC32)"]
    end

    subgraph SDK["ExyNova SDK (C++17, C11 ABI & JNI)"]
        ART --> RT["Execution Session\n(Strict / AUTO / HYBRID)"]
    end

    subgraph Backends["Verifizierte Backends (Galaxy A56 5G)"]
        RT --> CPU["cpu_ref\nARMv9-A / Host x64"]
        RT --> GPU["gpu_vulkan\nXclipse 540 (23.19 GFLOPS)"]
        RT --> NPU["npu_enn\nENN 2.3.30 -> NpuUserDriver (7.03 ms)"]
    end
```

---

## Verifizierter Projekt- & Hardware-Status (Galaxy A56 5G / `SM-A566B`)

| Komponente | Pfad / Artefakt | Status | Gemessene Hardware-Evidenz |
|---|---|---|---|
| **Geräte-Inventar (Exynos 1580)** | `s5e8855` / `erd8855` | `Hardwareverifiziert` | Android 17 (SDK 37), Kernel `6.6.127-android15-8`, SELinux `Enforcing`, `/dev/vertex10` (`82:10`) |
| **Xclipse 540 GPU (Vulkan 1.3.304)** | `backends/vulkan/`, `test_vulkan_compute` | `Hardwareverifiziert` | **7/7** Kernels bestanden (`0` Fehler, `max_abs_err=0` bei Add/Mul/Relu/MatMul); MatMul `256×256` P50 = `1.447 ms` (**23.19 GFLOPS**, **34.58×** schneller als CPU im App-Lauf; `1.751 ms` / `19.16 GFLOPS` per CLI) |
| **Xclipse 540 GPU (OpenCL)** | `/vendor/lib64/libOpenCL.so` | `Hardwareverifiziert` | Plattform `Samsung Mobile GPU Platform`, Device `Samsung Xclipse 540`, Driver `3.546, 1cda690147` |
| **Samsung ENN NPU (App-Kontext)** | `backends/npu_enn/`, `android/` (`com.exynova.lab`) | `Hardwareverifiziert` | `ENN_VERSION_2.3.30` (`82` mangled Symbole); in App `EnnInitialize()=0`, `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` geöffnet (`13.64 ms`) & ausgeführt (`7.03 ms`, `ENN_RET_SUCCESS`, `NpuUserDriver::CommitSubGraph()`, `Accelerator(1)`/`(4)`, Hash `0xf8602fe576a395bb`) |
| **Samsung ENN NPU (`adb shell`)** | `exynova_npu_probe` (`u:r:shell:s0`) | `Blockiert` (Shell-Domain) | `libenn_public_api_cpp.so` lädt und weckt `IEnnInterfaceAidl/default`, `init()` wird jedoch per Binder `BR_FAILED_REPLY (-1 Operation not permitted)` für `shell` abgelehnt |
| **Android NNAPI (Android 17)** | `dumpsys neuralnetworks` | `Blockiert` (kein Vendor-HAL) | Nur CPU-Fallback `nnapi-reference`; kein NPU-NNAPI-HAL vorhanden |
| **ExyNova Compiler & `.exyn`** | `compiler/` (`ir`, `partitioner`, `artifact`) | `Hardwareverifiziert` / `Host-getestet` | `test_compiler_ir` **46/46** bestanden; 4-Knoten-MLP sowohl strikt `GPU_ONLY` (`23.45 ms`, kein Fallback) als auch heterogen `GPU_VULKAN` + `CPU_REFERENCE` (`10.10 ms`) auf A56 ausgeführt |
| **ExyNova C++17, C11 & JNI SDK** | `sdk/`, `tools/exynova_cli.cpp` | `Hardwareverifiziert` / `Host-getestet` | `test_sdk_e2e` **37/37** bestanden; `libexynova_jni.so` in `ExyNovaHardwareLab-debug.apk` auf A56 verifiziert |
| **NNC Container Inspector** | `tools/nnc_inspect.py` | `Hardwareverifiziert` | 3 reale `.nnc`-Modelle (`ENNC` Schema `211`, `NCP v26`) auf dem A56 analysiert |

---

## Zentrale Reverse-Engineering-Erkenntnisse

1. **Warum `adb shell` vs. Android-App bei ENN entscheidend ist:** `libenn_public_api_cpp.so` (`ENN_VERSION_2.3.30`) kommuniziert per Binder-AIDL (`IEnnInterfaceAidl/default` + `BnEnnCallbackAidl`) mit dem Lazy-Service `/vendor/bin/hw/vendor.samsung_slsi.hardware.enn_aidl-service`. In `u:r:shell:s0` lehnt Binder die Callback-Transaktion mit `EPERM` (`-1`) ab, während eine reguläre Android-App (`untrusted_app` mit `<uses-native-library android:name="libenn_public_api_cpp.so"/>` und laufendem Zygote-Binder-Threadpool) das Modell erfolgreich über `NpuUserDriver` ausführt.
2. **ENN C++ ABI (`libenn_public_api_cpp.so`):** Exportiert ausschließlich Itanium-mangled C++-Symbole (`_ZN3enn3api*`) und dreht gegenüber älteren C-Wrappern Parameterreihenfolgen um (z. B. `EnnGetBuffersInfo(_NumberOfBuffersInfo*, unsigned long)` und `EnnAllocateAllBuffers` mit 5 Argumenten).
3. **OpenCL auf Xclipse 540 doch vorhanden:** Entgegen früheren Annahmen exportiert `/vendor/etc/public.libraries.txt` explizit `libOpenCL.so` (gestützt durch 70 MB `libSGPUOpenCL.so`), was als `Samsung Mobile GPU Platform` (`3.546`) auf dem Gerät bestätigt wurde.

---

## Schnellstart (Windows 11 + Android NDK 27.2 + Galaxy A56)

### 1. Host-Build & Unit-Tests (`Visual Studio 17 2022`)

```powershell
cmake -S . -B build-host -G "Visual Studio 17 2022" -A x64 `
  -DEXYNOVA_BUILD_HOST_TOOLS=ON -DEXYNOVA_BUILD_ANDROID=OFF
cmake --build build-host --config Release -j 4
ctest --test-dir build-host -C Release --output-on-failure
```

### 2. Compute-Shader kompilieren & validieren

```powershell
python tools/compile_shaders.py
```

### 3. Android-Binaries & Hardware Lab APK bauen und auf dem A56 ausführen

```powershell
# CLI-Binaries bauen, pushen und auf Galaxy A56 testen:
.\scripts\build_android_apk.ps1
.\scripts\run_device_tests.ps1

# ExyNova Hardware Lab App installieren & starten:
adb install -r local_artifacts\ExyNovaHardwareLab-debug.apk
adb shell am start -W -S -n com.exynova.lab/.MainActivity
```

### 4. Samsung `.nnc`-Modelle analysieren

```powershell
python tools/nnc_inspect.py path/to/model.nnc --json
```

---

## Projektstruktur

```text
ExyNova/
├── android/             # ExyNova Hardware Lab Android App (Manifest + Java + JNI)
├── backends/
│   ├── npu_enn/         # Samsung ENN C++ ABI Loader & NNAPI Probe
│   └── vulkan/          # Xclipse 540 Vulkan Compute Backend & 6 GLSL/SPIR-V Shader
├── compiler/            # ExyNova IR v1, Fusion, DCE, Memory Plan, Partitioner, .exyn
├── runtime/             # cpu_ref, gpu_probe, OpenCL Probe, Backend Registry, Executors
├── sdk/                 # Stabile C11-ABI, C++17-SDK & JNI-Bindings (libexynova_jni.so)
├── scripts/             # build_android_apk.ps1 & run_device_tests.ps1
├── tests/               # Host-CTest-Suites & ARM64-Device-Tests
├── tools/               # exynova_cli, compile_shaders.py, nnc_inspect.py
├── docs/                # Hardware-Evidenz, Reverse Engineering, Handoff
└── research/            # Exynos-Familienmatrix, Quellenregister, Experimente
```
