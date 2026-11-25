# Offene Forschungsfragen — ExyNova NPU / ENN / Kernel UAPI

**Stand:** 2026-11-25  
**Zielplattform:** Samsung Galaxy A56 5G (`SM-A566B`, `S5E8855`)

---

## 1. ENN Runtime & NPU-Ausführung (`backends/npu_enn`)

1. **Ausführungsberechtigung aus `adb shell` vs. Android-App-Prozess (`untrusted_app_all`)**
   - `hal_enn_default.te` erlaubt `allow untrusted_app_all hal_enn_default:binder { call transfer }` und `allow hal_enn_default untrusted_app_all:fd { use }`, während `shell` (`u:r:shell:s0`) nicht explizit aufgeführt ist.
   - **Frage:** Kann ein natives C++-Binary aus `/data/local/tmp/` via `dlopen("/vendor/lib64/libenn_public_api_cpp.so")` den Lazy-Service `IEnnInterfaceAidl/default` wecken und `EnnInitialize()` + `EnnOpenModel()` + `EnnExecuteModel()` erfolgreich ausführen, oder ist dafür eine Test-APK (`untrusted_app`) / Vendor-Linker-Namespace-Konfiguration (`ld.config.txt`) nötig?
2. **Linker-Namespace-Zugriff auf `/vendor/lib64/libenn_public_api_cpp.so`**
   - Auf Android 15/17 trennen VNDK-/Vendor-Linker-Namespaces `/system` und `/vendor` strikt.
   - **Frage:** Ist `libenn_public_api_cpp.so` in `/vendor/etc/public.libraries.txt` gelistet, oder blockiert Bionic `dlopen()` aus regulären Apps bzw. `shell`-Binaries ohne `LD_LIBRARY_PATH` / `android_dlopen_ext`?
3. **Unmangled vs. Mangled C++-API (`libenn_public_api_cpp.so` vs. `libenn_user.samsung_slsi.so`)**
   - `libenn_public_api_cpp.so` exportiert nur `_ZN3enn3api*`, während `libenn_user.samsung_slsi.so` die unmangled C-API (`EnnInitialize`, `EnnCreateBuffer`, …) exportiert.
   - **Frage:** Ist der direkte `dlopen`-Zugriff auf `libenn_public_api_cpp.so` über mangled Symbole stabiler über Samsung-Firmware-Updates hinweg oder `libenn_user.samsung_slsi.so`?
4. **Exaktes Layout und Feldbedeutung von `_ennBatchBufferInfo`, `_enn_meta_type_id_e` und `buffer_type`**
   - `_ennBufferInfo` (`0x28` B) und `_ennBufferMetaData` wurden per Disassemblierung rekonstruiert, aber:
     - Welche Werte nimmt `buffer_type` (`_ennBufferInfo+0x18`) für `FLOAT32`, `INT8`, `INT16`, `UINT8` an?
     - Wird `_ennBufferInfo+0x00` (`is_able_to_update`) in `ENN_VERSION_2.3.30` überhaupt befüllt?
     - Welche vollständigen Enum-Werte hat `_enn_meta_type_id_e` neben `0x6E`, `0x6F`, `0x70`?
5. **Custom Performance Configs & `EnnSetPreferencePerfConfigId`**
   - `/vendor/etc/enn/custom_mode_config.json` definiert IDs `100001..100100` (inkl. `100010` mit `1066 MHz` NPU-Lock).
   - **Frage:** Akzeptiert `EnnSetPreferencePerfConfigId(100010)` die Profil-ID auch für Drittanbieter-Modelle ohne spezielle Berechtigung, und wie groß ist der Latenzgewinn gegenüber Standard-DVFS?
6. **Hardware-Verifikation mit realem A56-`.nnc`-Modell**
   - Testlauf von `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` (kleinstes Modell, 1,39 MiB) über ENN-Backend: liefert `EnnGetBuffersInfo` genau 1 Input (`[1,4,288,288]`) und 1 Output (`[1,2,288,288]`), und stimmt die Ausgabe gegen eine CPU-Referenz?

---

## 2. Compiler & LiteCore (`NPUC` / `AiLiteCore` / `.nnc`-Generierung)

7. **Kein öffentlicher NPU-Compiler für Exynos 1580 (`S5E8855`)**
   - LiteRT und ExecuTorch unterstützen öffentlich nur `E9955` (Exynos 2500) und `E9965` (Exynos 2600). Für A56-Modelle wurde Samsungs interner `nncontainer-gen` / `NPUC v2.0–2.2.5` mit `--soc-type Rose` / `SOC_TYPE=Quadra` verwendet.
   - **Frage:** Akzeptiert die ENN-Runtime auf dem A56 (`libenn_model.so`) auch TFLite-`.tflite`/uncompilierte FlatBuffer-Modelle auf GPU/CPU-Treibern (`libenn_user_driver_gpu.so`, `libenn_user_driver_cpu.so`, `libenn_user_driver_unified.so`), oder akzeptiert `libenn_model.so` auch `CGO` / `raw` / `AiLiteCore`-Outputs?
8. **Details zu `libenn_model.so` (`NncParseStrategy` & `CgoParseStrategy`)**
   - `libenn_model.so` exportiert sowohl `NncParseStrategy` als auch `CgoParseStrategy` (`ofi::rawgraph::fb_OfiMacroSubGraph`) und `enn::model::raw::ModelBuilder`.
   - **Frage:** Welche `TargetHw` / `BuiltinOperator`-Werte und `.nnc`-Versionen unterstützt `NncParseStrategy` auf A56 (`ENN_VERSION_2.3.30`)? Können eigene `.nnc`-Wrapper um GPU-/CPU-Subgraphen oder existierende `NCP`-Kernels gebaut werden?
9. **Kompatibilität von `E9955`/`E9965` AiLiteCore-Binaries auf `S5E8855`**
   - **Frage:** Welches `NCP_VERSION` und welche `SOC_TYPE`-Prüfung führt `libenn_model.so` / `npu.ko` durch, wenn ein für `E9955` erzeugtes Binary auf `S5E8855` geladen wird?
10. **Aufbau des `NCP v26` Body & ISA (Schicht 4 & 6)**
    - Die Header-Struktur (`0x0C0FFEE0`, `hdr_version=26`, Vektortabellen) ist bekannt; der `body`-Block enthält `intrinsic`-, `ISA`- (`cmdq`) und Gewichts-Abschnitte.
    - **Frage:** Wie sind die `address_vector`-, `memory_vector`-, `group_vector`- und `cmdq`-ISA-Einträge in den A56-`.nnc`-Dateien (`B2BSFNet`, `HumanSegVideoLite`, `SRIBMidas`) konkret kodiert, und lässt sich ein eigener minimaler Operator (z. B. MatMul/Conv) durch Reverse Engineering der `NCP`-ISA konstruieren?

---

## 3. Kernel-UAPI & Firmware-Protokoll (`npu.ko` / `/dev/vertex10`)

11. **Abweichungen zwischen `a55-kernel` (`s5e8845`, Kernel 5.15) und `a56-kernel` (`s5e8855`, `npu.ko` auf Kernel 6.6)**
    - Da `third_party/a56-kernel` das Out-of-Tree-Modul `npu.ko` nicht enthält, basiert unser Kernel-UAPI-Wissen auf `third_party/a55-kernel` (`VS4L_VERSION = 6`, `USER_API_VERSION = 5`).
    - **Frage:** Wurden `VS4L_VERSION` oder `struct vs4l_*` / `drv_usr_share` bzw. `ncp_header` (v26 vs. v27+) auf dem A56 (`npu.ko`, 1,26 MB) geändert? (Prüfbar über `libenn_engine.so` auf Geräten mit entsprechendem Lesezugriff oder Firmware-Extraktion.)
12. **`libenn_engine.so` & `/vendor/firmware/` Permission-Denied**
    - Unter `shell` (`uid=2000`) sind `/vendor/lib64/libenn_engine.so` (oder Teile davon) bzw. `/vendor/firmware/` teils durch DAC/SELinux gesperrt (`Permission denied` auf `/vendor/firmware/`).
    - **Frage:** Welche Firmware-Images (`NPU.bin`?) lädt `npu.ko` / `imgloader` beim Bootup auf `S5E8855`, und welche Mailbox-Version (`v12` oder neuer) wird verwendet?
13. **Zero-Copy DMA-BUF-Interoperabilität (GPU Xclipse 540 ↔ ENN NPU)**
    - `libenn_public_api_cpp.so` bietet `EnnCreateBufferFromFd` und `EnnGetFileDescriptorFromEnnBuffer`.
    - **Frage:** Können Vulkan-`VK_ANDROID_external_memory_android_hardware_buffer` / `AHardwareBuffer` / `dma-buf` FDs direkt an `EnnCreateBufferFromFd` übergeben werden, um Zero-Copy-Übergaben zwischen Xclipse 540 und NPU zu realisieren?
