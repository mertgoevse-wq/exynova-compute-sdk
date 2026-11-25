# Hardware-Evidenz – Samsung Galaxy A56 5G (`SM-A566B`)

Dieses Dokument trennt strikt zwischen direkt gemessener Hardware-Evidenz auf dem physischen Galaxy A56 (`<REDACTED_SERIAL>`) und Ergebnissen, die bisher nur auf dem Windows-Host getestet oder für ARM64 kompiliert wurden.

---

## 1. Direkt auf dem Galaxy A56 nachgewiesen (`Hardwareverifiziert`)

| Kategorie | Messmethode / Quelle | Beobachteter Wert |
|---|---|---|
| **Gerät & SoC** | `adb shell getprop` | `SM-A566B`, `ro.board.platform=erd8855`, `ro.hardware=s5e8855`, `ro.netflix.bsp_rev=EXYNOS1580-40123-1` |
| **OS & Kernel** | `adb shell uname -a`, `getenforce`, `id` | Android 17 (SDK 37), Kernel `6.6.127-android15-8-abA566BXXSFDZK1-4k`, SELinux `Enforcing`, `uid=2000(shell)` |
| **NPU Kernel & Devices** | `ls -laZ /dev/vertex*`, `/proc/modules`, DT | `/dev/vertex10` (`82:10`, `vendor_npu_device`), `npu.ko` (1.265.664 B), `samsung_iommu_v9.ko`, `117a0000.mailbox`, `17000030.devfreq_npu`, `17000040.devfreq_dnc` |
| **GPU (Xclipse 540)** | `dumpsys` / Vulkan-HAL-Check | `/vendor/lib64/hw/vulkan.samsung.so` (46.697.112 B), ANGLE on `Samsung Xclipse 540` `Vulkan 1.3.304`, kein OpenCL unter `/vendor/lib64` |
| **NNAPI-Status** | `dumpsys neuralnetworks`, `ls /vendor/lib64` | `Can't find service: neuralnetworks`; kein Vendor-NNAPI-HAL, nur `/apex/com.android.neuralnetworks/lib64/libneuralnetworks.so` |
| **ENN Runtime & HAL** | `llvm-nm -D`, `llvm-objdump`, VINTF | `libenn_public_api_cpp.so` (`ENN_VERSION_2.3.30`), 82 mangled `enn::api`-Symbole, Lazy AIDL HAL `IEnnInterfaceAidl/default` (`/vendor/etc/init/enn-lazy.rc`) |
| **ENN Struct-ABI** | Disassemblierung `libenn_user.samsung_slsi.so` | `_ennBuffer` (16 B), `_NumberOfBuffersInfo` (8 B), `_ennBufferInfo` (40 B), `_ennBufferMetaData` (Offsets `+0x00..+0x18`) |
| **ENN `.nnc` Modelle** | `tools/nnc_inspect.py` auf 3 gepullten `.nnc` | `ENNC` FlatBuffer (Schema `211`), `SOC_TYPE=Quadra`, `--soc-type Rose`, eingebettete `NCP v26` (`0x0C0FFEE0` / `0xC0DEC0DE`) |
| **ENN Taktprofile** | `/vendor/etc/enn/custom_mode_config.json` | Profil `100010`: NPU `1066 MHz`, DNC `800 MHz`, DSP `1066 MHz`, GPU `999 MHz`, MIF `4780 MHz`, `2048 KB` Shared LLC |

---

## 2. Host-getestet & für ARM64 kompiliert (Geräteausführung ausstehend)

| Artefakt | Build / Test | Aktueller Status | Ausstehender Nachweis auf A56 |
|---|---|---|---|
| `test_vulkan_compute` | `build-android` (NDK 27.2, `-DANDROID_STL=c++_static`) + `spirv-val` 6/6 | `Kompiliert` | Live-Vulkan-Compute-Verifikation (`Add`, `Mul`, `Relu`, `SiLU`, `Softmax`, `MatMul` P50/P95 & GFLOPS) |
| `exynova_npu_probe` | `build-android` (NDK 27.2, exakte `enn::api` mangled Symbole) | `Kompiliert` | Prüfung, ob `shell`-Domain `EnnInitialize()` + `EnnOpenModel()` + `EnnExecuteModel()` via Lazy AIDL HAL ausführen darf oder App/APK-Kontext benötigt |
| `exynova_cli` | Host Release (`probe`/`compile`/`run` OK) + `build-android` | `Host-getestet` / `Kompiliert` | CPU vs. Xclipse-540-GPU `MatMul`-Benchmark JSON auf A56 |
| `test_compiler_ir`, `test_sdk_e2e`, `test_cpu_ref`, `test_vulkan_probe` | MSVC Release `ctest` | `Host-getestet` (`4/4` Suites, 121+ Einzel-Checks bestanden) | — |
