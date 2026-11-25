# ExyNova Compute SDK

**Heterogeneous Compiler, Runtime & Hardware Research SDK für Samsung Exynos 1580 (`S5E8855` / Galaxy A56 5G)**

> *Unlock the compute potential through engineering, not assumptions.*

---

## Überblick

**ExyNova** ist ein modular aufgebautes C++17/C11-Compute-SDK mit eigener Intermediate Representation (`ExyNova IR v1`), heterogenem Graph-Partitionierer, binärem Artefaktformat (`.exyn`) sowie Hardware-Backends für **ARM64 CPU**, **Samsung Xclipse 540 GPU (Vulkan 1.3 Compute)** und **Samsung Exynos NPU (ENN C++ ABI)**.

### Systemarchitektur

```mermaid
flowchart LR
    subgraph Frontend["Compiler & IR (ExyNova IR v1)"]
        G["Tensor Graph\n(FP32/FP16/INT16/INT8)"] --> OPT["Validation, Shape Inference,\nDCE & Operator Fusion"]
        OPT --> PART["Heterogeneous Partitioner\n(Exynos1580Profile)"]
        PART --> ART[".exyn Artifact\n(EXYN Magic + CRC32)"]
    end

    subgraph SDK["ExyNova SDK (C++17 & C11 ABI)"]
        ART --> RT["Execution Session\n(Strict / AUTO / HYBRID)"]
    end

    subgraph Backends["Hardware Backends"]
        RT --> CPU["cpu_ref\nARM64 / Host x64"]
        RT --> GPU["gpu_vulkan\nXclipse 540 (6 SPIR-V Kernels)"]
        RT --> NPU["npu_enn\nlibenn_public_api_cpp.so (ENN 2.3.30)"]
    end
```

---

## Verifizierter Projekt- & Hardware-Status

Jede Komponente trägt einen streng evidenzbasierten Status nach `AGENTS.md`:

| Komponente | Ziel / Pfad | Status | Verifizierte Fakten |
|---|---|---|---|
| **Geräte-Inventar (Galaxy A56 5G)** | `SM-A566B` (`s5e8855` / `erd8855`) | `Hardwareverifiziert` | Android 17 (SDK 37), Kernel `6.6.127-android15-8`, SELinux `Enforcing`, `/dev/vertex10` (`82:10`) |
| **ENN ABI & `.nnc`-Analyse** | `tools/nnc_inspect.py`, [NPU_REVERSE_ENGINEERING.md](docs/NPU_REVERSE_ENGINEERING.md) | `Hardwareverifiziert` | `ENN_VERSION_2.3.30` (`82` mangled `_ZN3enn3api*`-Symbole), 3 echte `ENNC`/`NCP v26`-Modelle geparst |
| **CPU Reference Backend** | `runtime/include/exynova/cpu_ref.h`, `runtime/src/cpu_ref.cpp` | `Host-getestet` | `test_cpu_ref` bestanden; zusätzlich `MatMul`, `Conv2D`, `SiLU`, `Softmax`, `RMSNorm`, `Quantize/Dequantize` im SDK |
| **ExyNova Compiler & `.exyn`** | `compiler/` (`ir`, `partitioner`, `artifact`) | `Host-getestet` | `test_compiler_ir` **46/46** bestanden (Fusion, DCE, Buffer-Reuse, Strict-Mode, CRC32-Prüfung) |
| **ExyNova C++17 & C11 SDK** | `sdk/include/exynova/exynova.h`, `exynova_c_api.h` | `Host-getestet` | `test_sdk_e2e` **37/37** bestanden (2-Layer-MLP `max_err < 1e-5`, Strict-NPU-Ablehnung ohne stillen Fallback) |
| **Vulkan Compute (Xclipse 540)** | `backends/vulkan/` (6 GLSL/SPIR-V-Shader) | `Kompiliert` *(Shader `spirv-val` OK)* | `glslc` + `spirv-val` **6/6** fehlerfrei; ARM64-Binary `test_vulkan_compute` gebaut (wartet auf USB-Reconnect) |
| **Samsung ENN NPU Backend** | `backends/npu_enn/` (`EnnNpuBackend` + NNAPI-Probe) | `Kompiliert` | Exakte mangled `dlsym`-Symbole & Struct-Offsets integriert; ARM64-Probe `exynova_npu_probe` gebaut (wartet auf USB-Reconnect) |
| **ExyNova Unified CLI** | `tools/exynova_cli.cpp` | `Host-getestet` / `Kompiliert` | Host-CLI (`probe`, `compile`, `run`) verifiziert; ARM64-CLI gebaut |

---

## Zentrale Reverse-Engineering-Erkenntnisse (Galaxy A56)

1. **ENN C++ ABI (`libenn_public_api_cpp.so`, `ENN_VERSION_2.3.30`)**: Exportiert ausschließlich Itanium-C++-mangled Symbole (`_ZN3enn3api*`) und sortiert bei mehreren Thunks die Parameter gegenüber älteren ExecuTorch-Wrappern um (z. B. `EnnGetBuffersInfo(_NumberOfBuffersInfo*, unsigned long)` und `EnnAllocateAllBuffers` mit 5 Argumenten).
2. **NNAPI-Status auf Android 17**: Kein Vendor-NNAPI-HAL registriert (`dumpsys neuralnetworks` nicht vorhanden); primärer NPU-Pfad ist `ENN` (`IEnnInterfaceAidl/default`, Lazy Service `/vendor/etc/init/enn-lazy.rc`).
3. **`.nnc`-Containerformat**: FlatBuffer mit `"ENNC"`-Magic (Offset `0x04`, Schema `211`), `ENN_NPU`-Op (`1013`) mit FlexBuffer-Metadaten (`SOC_TYPE=Quadra`, `--soc-type Rose`, `HW_CFU=true`) und eingebettetem `NCP v26`-Binary (`0x0C0FFEE0` / `0xC0DEC0DE`).
4. **Performance-Profile (`/vendor/etc/enn/custom_mode_config.json`)**: Profil `100010` belegt NPU/DSP-Takte bis `1066 MHz`, DNC `800 MHz` sowie `2048 KB` Shared LLC.

---

## Schnellstart (Windows 11 + Android NDK 27.2)

### 1. Host-Build & Unit-Tests (`Visual Studio 17 2022`)

```powershell
cmake -S . -B build-host -G "Visual Studio 17 2022" -A x64 `
  -DEXYNOVA_BUILD_HOST_TOOLS=ON -DEXYNOVA_BUILD_ANDROID=OFF
cmake --build build-host --config Release -j 4
ctest --test-dir build-host -C Release --output-on-failure

.\build-host\Release\exynova_cli.exe probe
```

### 2. Compute-Shader kompilieren & validieren

```powershell
python tools/compile_shaders.py
```

### 3. Android ARM64 Cross-Build & Geräteausführung (Galaxy A56)

```powershell
cmake -S . -B build-android -G Ninja `
  -DCMAKE_TOOLCHAIN_FILE="C:/Users/Win11 Pro/Android/Sdk/ndk/27.2.12479018/build/cmake/android.toolchain.cmake" `
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 -DANDROID_STL=c++_static `
  -DCMAKE_BUILD_TYPE=Release -DEXYNOVA_BUILD_HOST_TOOLS=OFF -DEXYNOVA_BUILD_ANDROID=ON
cmake --build build-android -j 4

# Nach USB-Verbindung mit dem Galaxy A56:
.\scripts\run_device_tests.ps1
```

### 4. Samsung `.nnc`-Modelle analysieren

```powershell
python tools/nnc_inspect.py path/to/model.nnc --json
```

---

## SDK-Verwendungsbeispiel (C++17)

```cpp
#include "exynova/exynova.h"
#include "exynova/ir.h"

auto ctx = exynova::sdk::Context::create(
    exynova::compiler::TargetHardwareProfile::exynos_1580(/*npu=*/false, /*gpu=*/true));

exynova::compiler::Artifact art;
art.graph = my_graph; // validated & shape-inferred ExyNova IR v1

std::unique_ptr<exynova::sdk::CompiledModel> model;
std::string err;
if (ctx->compile_artifact(art, exynova::ExecutionMode::AUTO, /*strict=*/false, model, &err)) {
    auto session = model->create_session();
    session->set_input("x", input_floats);
    session->run(&err);
    const auto& report = session->last_report();
}
```

---

## Projektstruktur

```text
ExyNova/
├── backends/
│   ├── npu_enn/         # Samsung ENN C++ ABI Loader & NNAPI Probe
│   └── vulkan/          # Xclipse 540 Vulkan Compute Backend & GLSL/SPIR-V Shader
├── compiler/            # ExyNova IR v1, Fusion, DCE, Memory Plan, Partitioner, .exyn
├── runtime/             # cpu_ref, gpu_probe, Backend Registry, Runtime Executors
├── sdk/                 # Stabile C11-ABI, C++17-SDK & JNI-Bindings
├── scripts/             # ADB Device-Test-Runner
├── tests/               # Host- & Device-Tests (CTest + ARM64 Binaries)
├── tools/               # exynova_cli, compile_shaders.py, nnc_inspect.py
├── docs/                # Hardware-Evidenz, Reverse Engineering, Handoff
└── research/            # Exynos-Familienmatrix, Quellenregister, Experimente
```
