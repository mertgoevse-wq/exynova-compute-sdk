# Exynos NPU Reverse Engineering (Galaxy A56 5G / S5E8855)

**Zielgerät:** Samsung Galaxy A56 5G (`SM-A566B`, `ro.board.platform=erd8855`, `ro.hardware=s5e8855`, Android 17 SDK 37 / Vendor Android 15 SDK 35)  
**ENN-Version auf Gerät:** `ENN_VERSION_2.3.30` (`_ZN3enn7ver_strE` in `libenn_public_api_cpp.so`)

---

## Evidenz-Legende

- **[Hardwareverifiziert]**: Direkt auf dem verbundenen Galaxy A56 5G (`SM-A566B`) per ADB, ELF-Binary-Analyse (`llvm-nm`/`llvm-objdump`/`llvm-readelf`) oder aus gepullten Geräte-Artefakten nachgewiesen.
- **[Analysiert]**: Aus offiziellen oder Open-Source-Referenzquellen im Workspace (`third_party/a55-kernel`, `third_party/a56-device`, `third_party/executorch`, `third_party/litert`) abgeleitet bzw. abgeglichen.
- **[Hypothese]**: Plausible Schlussfolgerung für S5E8855 auf Basis benachbarter SoCs (z. B. S5E8845) oder Binär-Indizien, noch nicht durch direkten Hardware-Lauf bestätigt.

---

## 1. 6-Schichten-Architektur des Exynos NPU-Stacks

```mermaid
flowchart TD
    L1["Schicht 1: Host-API\nlibenn_public_api_cpp.so (C++ Wrapper, _ZN3enn3api*)\nlibenn_user.samsung_slsi.so (C-API + EnnMediumInterface)\nlibenn_wrapper.so (SnapEnnWrapper)"]
    L2["Schicht 2: HAL & Kernel-UAPI\nvendor.samsung_slsi.hardware.enn_aidl-V1-ndk.so (IEnnInterfaceAidl/default, Lazy HAL)\nlibenn_engine.so -> /dev/vertex10 (VS4L ioctls, drv_usr_share)"]
    L3["Schicht 3: Model Container (.nnc)\nENNC FlatBuffer (schema_ver 211)\nTFLite-v3 SubGraph + ENN_NPUOptions FlexBuffer + Tensor NPU_BINARY"]
    L4["Schicht 4: Compiler-IR & Binary\nnncontainer-gen / NPUC (v2.0.0..v2.2.5) / AiLiteCore (graphgen)\nNCP v26/v27 (Magic 0x0C0FFEE0 / 0xC0DEC0DE)"]
    L5["Schicht 5: Firmware-Protokoll\nmailbox_msg_v12 (Magic 0xC0DECAFE / 0xDEADC0DE)\ncmd_load / cmd_process / PURGE / POWER_DOWN -> 117a0000.mailbox"]
    L6["Schicht 6: Hardware & ISA\nExynos 1580 (S5E8855) Pablo NPU/DNC\n17000030.devfreq_npu, 17000040.devfreq_dnc, 11862080.pd_icpu, 2048 KB LLC"]

    L1 -->|Binder AIDL + DMA-BUF FD| L2
    L3 -->|EnnOpenModel* / NncParseStrategy| L1
    L4 -->|eingebettet als NPU_BINARY| L3
    L2 -->|NCP-Header + DMA-BUF Addr| L5
    L5 -->|GICv3 IRQ / SRAM Mailbox| L6
```

### Schicht-für-Schicht-Trennung

| Schicht | Komponenten / Pfade (A56) | Kernaufgabe | Status |
|---|---|---|---|
| **1. Host-API** | `/vendor/lib64/libenn_public_api_cpp.so`, `libenn_user.samsung_slsi.so`, `libenn_wrapper.so`, `/system/lib64/libenn_wrapper_system.so` | Client-Lebenszyklus, DMA-BUF-Allokation (`libdmabufheap.so`), Präferenz- und Session-Verwaltung | [Hardwareverifiziert] |
| **2. HAL & Kernel-UAPI** | `vendor.samsung_slsi.hardware.enn_aidl-V1-ndk.so`, `/vendor/bin/hw/vendor.samsung_slsi.hardware.enn_aidl-service`, `/vendor/etc/init/enn-lazy.rc`, `libenn_engine.so`, `libenn_model.so`, `/dev/vertex10` (`82:10`), `npu.ko` | Lazy AIDL HAL (`oneshot`, `user system`), Modell-Parsing (`NncParseStrategy`), VS4L `ioctl`-Übergabe an `npu.ko` | [Hardwareverifiziert] / [Analysiert] |
| **3. Model Container** | `.nnc` (`ENNC`-Magic bei Offset `0x04`) | TFLite-v3-abgeleitetes FlatBuffer-Schema mit Quant/Dequant-Knoten, `ENN_NPU`-Op (`1013`), FlexBuffer-Metadaten (`ENN_NPUOptions`) und eingebettetem `NPU_BINARY` | [Hardwareverifiziert] |
| **4. Compiler-IR** | Offline-Compiler `nncontainer-gen` / `NPUC` (`v2.0.0.b` – `v2.2.5.k`); für neuere SoCs `AiLiteCore` (`graphgen`) | Senkung des Graphen auf `NCP` (Network Command Package, v26 auf A56-Modellen; v27 in `a55-kernel` dokumentiert) | [Hardwareverifiziert] / [Analysiert] |
| **5. Firmware-Protokoll** | `mailbox_msg_v12.h`, `117a0000.mailbox`, `pablo_icpu.ko`, `pablo_smc.ko` | Mailbox-Kommandos (`cmd_load`, `cmd_process`, `cmd_unload`, `PURGE`, `POWER_DOWN`), `0xC0DECAFE` / `0xDEADC0DE` | [Analysiert] / [Hypothese] |
| **6. Hardware-ISA** | `S5E8855` (`erd8855`): `17000030.devfreq_npu`, `17000040.devfreq_dnc`, `11862080.pd_icpu`, `11862100.pd_sdma`, 2048 KB Shared LLC | Physische NPU/DNC/GNPU/SDMA-Ausführungseinheiten (Compiler-Target in A56-NNCs: `Rose` / `Quadra`) | [Hardwareverifiziert] / [Hypothese] |

---

## 2. NNAPI- und Service-Status auf dem Galaxy A56

- **NNAPI-Service (`dumpsys neuralnetworks`)**: `Can't find service: neuralnetworks` [Hardwareverifiziert].
- **NNAPI-Bibliotheken & Manifeste**:
  - `/system/lib64/libneuralnetworks.so`: nicht vorhanden [Hardwareverifiziert].
  - `/vendor/lib64/*neural*` & `/vendor/etc/vintf/manifest/*neural*`: keine Vendor-NNAPI-HALs vorhanden [Hardwareverifiziert].
  - Lediglich `/apex/com.android.neuralnetworks/lib64/libneuralnetworks.so` (4.774.832 B, Android APEX Runtime-Stub) existiert, jedoch ohne registrierten HAL-Treiber [Hardwareverifiziert].
- **NPU Manager Service (`service list`)**: `305 npu: [android.npumanager.INpuManagerService]` (`/system/apex/com.android.npumanager.capex`, `/system/lib64/libnpumanager.so`); `dumpsys npu` meldet `Policy: budget / Max: 4` und App-Prioritäten [Hardwareverifiziert].
- **ENN AIDL Lazy HAL**: `/vendor/etc/vintf/manifest/enn-default.xml` deklariert `vendor.samsung_slsi.hardware.enn_aidl/IEnnInterfaceAidl/default` (AIDL v8.0); `/vendor/etc/init/enn-lazy.rc` startet `vendor.enn-default` (`/vendor/bin/hw/vendor.samsung_slsi.hardware.enn_aidl-service`) als `disabled` + `oneshot` unter `user system` / `group system` on-demand [Hardwareverifiziert].
- **Direkter `/dev/vertex10`-Zugriff**: `crw-r--r-- 1 system system 82, 10 /dev/vertex10`, SELinux `Enforcing`. `hal_enn_default.te` erlaubt `vendor_npu_device:chr_file { ioctl read write map open }` für `hal_enn_default`, nicht aber für `shell` oder `untrusted_app` [Hardwareverifiziert] / [Analysiert].

**Schlussfolgerung für ExyNova:** NNAPI ist als NPU-Backend auf dem Galaxy A56 **nicht nutzbar** (kein Vendor-NNAPI-HAL). Der einzige praktikable Pfad ohne Root ist `libenn_public_api_cpp.so` (oder `libenn_user.samsung_slsi.so`), das per Binder-AIDL mit dem Lazy-Service `IEnnInterfaceAidl/default` kommuniziert [Hardwareverifiziert].

---

## 3. Verifizierte ENN-Symbole (`libenn_public_api_cpp.so`)

### Kritischer ABI-Befund für `backends/npu_enn` [Hardwareverifiziert]

`llvm-nm.exe -D --defined-only` auf dem gepullten `/vendor/lib64/libenn_public_api_cpp.so` (51.240 B) zeigt:
1. `libenn_public_api_cpp.so` exportiert **ausschließlich** C++-mangled Itanium-ABI-Symbole im Namespace `enn::api` (`_ZN3enn3api...`) sowie `_ZN3enn7ver_strE` — **keine** unmangled C-Symbole!
2. Ein `dlopen("libenn_public_api_cpp.so", RTLD_LOCAL)` gefolgt von `dlsym("EnnInitialize")` (wie in ExecuTorch/LiteRT für neuere Exynos-2500/2600-Builds) schlägt auf dem Galaxy A56 (`ENN_VERSION_2.3.30`) fehl, sofern nicht direkt die mangled `_ZN3enn3api*`-Symbole geladen werden (oder `libenn_user.samsung_slsi.so` direkt per `dlopen` geöffnet wird).
3. **Achtung Parameterreihenfolge!** Die Disassemblierung von `libenn_public_api_cpp.so` beweist, dass mehrere `enn::api::*`-Thunks Argumente umsortieren, bevor sie per PLT an die C-Funktionen in `libenn_user.samsung_slsi.so` weiterleiten:
   - `enn::api::EnnCreateBuffer(_ennBuffer** out, uint32_t size, bool is_cached)` → ruft `EnnCreateBufferCache(size, out)` oder `EnnCreateBuffer(size, 0, out)`.
   - `enn::api::EnnCreateBufferFromFd(_ennBuffer** out, uint32_t fd, uint32_t size, uint32_t offset)` → ruft `EnnCreateBufferFromFdWithOffset(fd, size, offset, out)`.
   - `enn::api::EnnGetBuffersInfo(_NumberOfBuffersInfo* info, unsigned long model_id)` → `info` zuerst, `model_id` als zweites Argument! (In der C-API in `libenn_user.samsung_slsi.so` ist `model_id` zuerst!)
   - `enn::api::EnnGetBufferInfoByIndex(_ennBufferInfo* out, unsigned long model_id, _enn_buf_dir_e dir, uint32_t idx)` → `out` zuerst!
   - `enn::api::EnnGetBufferInfoByLabel(_ennBufferInfo* out, unsigned long model_id, char const* label)` → `out` zuerst!
   - `enn::api::EnnGetBufferMetaByIndex(_ennBufferMetaData* out, unsigned long model_id, _enn_buf_dir_e dir, uint32_t idx)` → `out` zuerst!
   - `enn::api::EnnGetBufferMetaByLabel(_ennBufferMetaData* out, unsigned long model_id, char const* label)` → `out` zuerst!
   - `enn::api::EnnAllocateAllBuffers(unsigned long model_id, _ennBuffer*** out, _NumberOfBuffersInfo* info, int session_id, bool do_commit)` → **5 Parameter** in der C++-API (Springt direkt zu `EnnAllocateAllBuffersWithSessionId`).

### Vollständige `dlsym`-Symboltabelle (`libenn_public_api_cpp.so`, alle 82 Exporte) [Hardwareverifiziert]

| Kategorie | Mangled Symbol (`dlsym`) | Demangled Signatur |
|---|---|---|
| Version | `_ZN3enn7ver_strE` | `const char* enn::ver_str` (`"ENN_VERSION_2.3.30"`) |
| Init / Deinit | `_ZN3enn3api13EnnInitializeEv` | `EnnReturn enn::api::EnnInitialize()` |
| Init / Deinit | `_ZN3enn3api15EnnDeinitializeEv` | `EnnReturn enn::api::EnnDeinitialize()` |
| Secure | `_ZN3enn3api13EnnSecureOpenEjPm` | `EnnReturn enn::api::EnnSecureOpen(unsigned int, unsigned long*)` |
| Secure | `_ZN3enn3api14EnnSecureCloseEv` | `EnnReturn enn::api::EnnSecureClose()` |
| Model Lifecycle | `_ZN3enn3api12EnnOpenModelEPKcPm` | `EnnReturn enn::api::EnnOpenModel(char const*, unsigned long*)` |
| Model Lifecycle | `_ZN3enn3api22EnnOpenModelFromMemoryEPKcjPm` | `EnnReturn enn::api::EnnOpenModelFromMemory(char const*, unsigned int, unsigned long*)` |
| Model Lifecycle | `_ZN3enn3api22EnnOpenModelWithWeightEPKcPP10_ennBufferjPm` | `EnnReturn enn::api::EnnOpenModelWithWeight(char const*, _ennBuffer**, unsigned int, unsigned long*)` |
| Model Lifecycle | `_ZN3enn3api32EnnOpenModelFromMemoryWithWeightEPKcjPP10_ennBufferjPm` | `EnnReturn enn::api::EnnOpenModelFromMemoryWithWeight(char const*, unsigned int, _ennBuffer**, unsigned int, unsigned long*)` |
| Model Lifecycle | `_ZN3enn3api18EnnOpenModelFromFdEiPm` | `EnnReturn enn::api::EnnOpenModelFromFd(int, unsigned long*)` |
| Model Lifecycle | `_ZN3enn3api26EnnOpenModelWithFileOpenFdEijjPm` | `EnnReturn enn::api::EnnOpenModelWithFileOpenFd(int, unsigned int, unsigned int, unsigned long*)` |
| Model Lifecycle | `_ZN3enn3api32EnnOpenModelWithFileOpenFdWeightEijjPP10_ennBufferjPm` | `EnnReturn enn::api::EnnOpenModelWithFileOpenFdWeight(int, unsigned int, unsigned int, _ennBuffer**, unsigned int, unsigned long*)` |
| Model Lifecycle | `_ZN3enn3api28EnnOpenModelFromFdWithWeightEijjPP10_ennBufferjPm` | `EnnReturn enn::api::EnnOpenModelFromFdWithWeight(int, unsigned int, unsigned int, _ennBuffer**, unsigned int, unsigned long*)` |
| Model Lifecycle | `_ZN3enn3api13EnnCloseModelEm` | `EnnReturn enn::api::EnnCloseModel(unsigned long)` |
| Model Lifecycle | `_ZN3enn3api22EnnExplicitMapModelBufEm` | `EnnReturn enn::api::EnnExplicitMapModelBuf(unsigned long)` |
| Model Lifecycle | `_ZN3enn3api24EnnExplicitUnmapModelBufEm` | `EnnReturn enn::api::EnnExplicitUnmapModelBuf(unsigned long)` |
| Buffer Alloc | `_ZN3enn3api15EnnCreateBufferEPP10_ennBufferjb` | `EnnReturn enn::api::EnnCreateBuffer(_ennBuffer**, unsigned int, bool)` |
| Buffer Alloc | `_ZN3enn3api23EnnCreateBufferWithFlagEPP10_ennBufferjjb` | `EnnReturn enn::api::EnnCreateBufferWithFlag(_ennBuffer**, unsigned int, unsigned int, bool)` |
| Buffer Alloc | `_ZN3enn3api21EnnCreateBufferFromFdEPP10_ennBufferjjj` | `EnnReturn enn::api::EnnCreateBufferFromFd(_ennBuffer**, unsigned int, unsigned int, unsigned int)` |
| Buffer Alloc | `_ZN3enn3api29EnnCreateBufferFromFdWithFlagEPP10_ennBufferjjjj` | `EnnReturn enn::api::EnnCreateBufferFromFdWithFlag(_ennBuffer**, unsigned int, unsigned int, unsigned int, unsigned int)` |
| Buffer Alloc | `_ZN3enn3api21EnnAllocateAllBuffersEmPPP10_ennBufferP20_NumberOfBuffersInfoib` | `EnnReturn enn::api::EnnAllocateAllBuffers(unsigned long, _ennBuffer***, _NumberOfBuffersInfo*, int, bool)` |
| Buffer Alloc | `_ZN3enn3api33EnnGetFileDescriptorFromEnnBufferEP10_ennBufferPi` | `EnnReturn enn::api::EnnGetFileDescriptorFromEnnBuffer(_ennBuffer*, int*)` |
| Buffer Alloc | `_ZN3enn3api17EnnReleaseBuffersEPP10_ennBufferi` | `EnnReturn enn::api::EnnReleaseBuffers(_ennBuffer**, int)` |
| Buffer Alloc | `_ZN3enn3api16EnnReleaseBufferEP10_ennBuffer` | `EnnReturn enn::api::EnnReleaseBuffer(_ennBuffer*)` |
| Buffer Query | `_ZN3enn3api17EnnGetBuffersInfoEP20_NumberOfBuffersInfom` | `EnnReturn enn::api::EnnGetBuffersInfo(_NumberOfBuffersInfo*, unsigned long)` |
| Buffer Query | `_ZN3enn3api23EnnGetBufferInfoByIndexEP14_ennBufferInfom14_enn_buf_dir_ej` | `EnnReturn enn::api::EnnGetBufferInfoByIndex(_ennBufferInfo*, unsigned long, _enn_buf_dir_e, unsigned int)` |
| Buffer Query | `_ZN3enn3api23EnnGetBufferInfoByLabelEP14_ennBufferInfomPKc` | `EnnReturn enn::api::EnnGetBufferInfoByLabel(_ennBufferInfo*, unsigned long, char const*)` |
| Buffer Query | `_ZN3enn3api23EnnGetBufferMetaByIndexEP18_ennBufferMetaDatam14_enn_buf_dir_ej` | `EnnReturn enn::api::EnnGetBufferMetaByIndex(_ennBufferMetaData*, unsigned long, _enn_buf_dir_e, unsigned int)` |
| Buffer Query | `_ZN3enn3api23EnnGetBufferMetaByLabelEP18_ennBufferMetaDatamPKc` | `EnnReturn enn::api::EnnGetBufferMetaByLabel(_ennBufferMetaData*, unsigned long, char const*)` |
| Buffer Bind | `_ZN3enn3api19EnnSetBufferByIndexEm14_enn_buf_dir_ejP10_ennBufferi` | `EnnReturn enn::api::EnnSetBufferByIndex(unsigned long, _enn_buf_dir_e, unsigned int, _ennBuffer*, int)` |
| Buffer Bind | `_ZN3enn3api27EnnSetBufferByIndexWithStepEm14_enn_buf_dir_ejP10_ennBufferjji` | `EnnReturn enn::api::EnnSetBufferByIndexWithStep(unsigned long, _enn_buf_dir_e, unsigned int, _ennBuffer*, unsigned int, unsigned int, int)` |
| Buffer Bind | `_ZN3enn3api19EnnSetBufferByLabelEmPKcP10_ennBufferi` | `EnnReturn enn::api::EnnSetBufferByLabel(unsigned long, char const*, _ennBuffer*, int)` |
| Buffer Bind | `_ZN3enn3api27EnnSetBufferByLabelWithStepEmPKcP10_ennBufferjji` | `EnnReturn enn::api::EnnSetBufferByLabelWithStep(unsigned long, char const*, _ennBuffer*, unsigned int, unsigned int, int)` |
| Buffer Bind | `_ZN3enn3api13EnnSetBuffersEmPP10_ennBufferii` | `EnnReturn enn::api::EnnSetBuffers(unsigned long, _ennBuffer**, int, int)` |
| Buffer Bind | `_ZN3enn3api26EnnUpdateBufferInfoByIndexEm14_enn_buf_dir_ejP10_ennBufferi` | `EnnReturn enn::api::EnnUpdateBufferInfoByIndex(unsigned long, _enn_buf_dir_e, unsigned int, _ennBuffer*, int)` |
| Buffer Bind | `_ZN3enn3api26EnnUpdateBufferInfoByLabelEmPKcP10_ennBufferi` | `EnnReturn enn::api::EnnUpdateBufferInfoByLabel(unsigned long, char const*, _ennBuffer*, int)` |
| Buffer Bind | `_ZN3enn3api15EnnUnsetBuffersEmi` | `EnnReturn enn::api::EnnUnsetBuffers(unsigned long, int)` |
| Buffer Bind | `_ZN3enn3api15EnnPrepareBatchEmP20_NumberOfBuffersInfo` | `EnnReturn enn::api::EnnPrepareBatch(unsigned long, _NumberOfBuffersInfo*)` |
| Buffer Bind | `_ZN3enn3api18EnnUpdateBatchInfoEmPK19_ennBatchBufferInfoib` | `EnnReturn enn::api::EnnUpdateBatchInfo(unsigned long, _ennBatchBufferInfo const*, int, bool)` |
| Buffer Bind | `_ZN3enn3api22EnnGenerateBufferSpaceEmi` | `EnnReturn enn::api::EnnGenerateBufferSpace(unsigned long, int)` |
| Buffer Commit | `_ZN3enn3api15EnnBufferCommitEmi` | `EnnReturn enn::api::EnnBufferCommit(unsigned long, int)` |
| Buffer Commit | `_ZN3enn3api17EnnBufferUncommitEmi` | `EnnReturn enn::api::EnnBufferUncommit(unsigned long, int)` |
| Buffer Commit | `_ZN3enn3api37EnnBufferCommitWithSessionIdCacheFlagEmib` | `EnnReturn enn::api::EnnBufferCommitWithSessionIdCacheFlag(unsigned long, int, bool)` |
| Buffer Commit | `_ZN3enn3api15EnnUpdateBufferEmi` | `EnnReturn enn::api::EnnUpdateBuffer(unsigned long, int)` |
| Execution | `_ZN3enn3api26EnnSetExecuteOffsetByIndexEm14_enn_buf_dir_ejji` | `EnnReturn enn::api::EnnSetExecuteOffsetByIndex(unsigned long, _enn_buf_dir_e, unsigned int, unsigned int, int)` |
| Execution | `_ZN3enn3api26EnnSetExecuteOffsetByLabelEmPKcji` | `EnnReturn enn::api::EnnSetExecuteOffsetByLabel(unsigned long, char const*, unsigned int, int)` |
| Execution | `_ZN3enn3api15EnnExecuteModelEmi` | `EnnReturn enn::api::EnnExecuteModel(unsigned long, int)` |
| Execution | `_ZN3enn3api23EnnExecuteModelWithFlagEmii` | `EnnReturn enn::api::EnnExecuteModelWithFlag(unsigned long, int, int)` |
| Execution | `_ZN3enn3api20EnnExecuteModelAsyncEmi` | `EnnReturn enn::api::EnnExecuteModelAsync(unsigned long, int)` |
| Execution | `_ZN3enn3api19EnnExecuteModelWaitEmi` | `EnnReturn enn::api::EnnExecuteModelWait(unsigned long, int)` |
| Execution | `_ZN3enn3api20EnnExecuteModelBatchEm` | `EnnReturn enn::api::EnnExecuteModelBatch(unsigned long)` |
| Execution | `_ZN3enn3api31EnnExecuteModelWithSessionBatchEmi` | `EnnReturn enn::api::EnnExecuteModelWithSessionBatch(unsigned long, int)` |
| Execution | `_ZN3enn3api21EnnExecuteModelCancelEmi` | `EnnReturn enn::api::EnnExecuteModelCancel(unsigned long, int)` |
| Execution | `_ZN3enn3api37EnnExecuteModelWithSessionBatchCancelEm` | `EnnReturn enn::api::EnnExecuteModelWithSessionBatchCancel(unsigned long)` |
| Fast IPC | `_ZN3enn3api13EnnSetFastIpcEv` | `EnnReturn enn::api::EnnSetFastIpc()` |
| Fast IPC | `_ZN3enn3api22EnnExecuteModelFastIpcEmi` | `EnnReturn enn::api::EnnExecuteModelFastIpc(unsigned long, int)` |
| Fast IPC | `_ZN3enn3api15EnnUnsetFastIpcEv` | `EnnReturn enn::api::EnnUnsetFastIpc()` |
| Preferences | `_ZN3enn3api24EnnSetPreferencePresetIdEj` | `EnnReturn enn::api::EnnSetPreferencePresetId(unsigned int)` |
| Preferences | `_ZN3enn3api24EnnGetPreferencePresetIdEPj` | `EnnReturn enn::api::EnnGetPreferencePresetId(unsigned int*)` |
| Preferences | `_ZN3enn3api28EnnSetPreferencePerfConfigIdEj` | `EnnReturn enn::api::EnnSetPreferencePerfConfigId(unsigned int)` |
| Preferences | `_ZN3enn3api28EnnGetPreferencePerfConfigIdEPj` | `EnnReturn enn::api::EnnGetPreferencePerfConfigId(unsigned int*)` |
| Preferences | `_ZN3enn3api24EnnSetPreferencePerfModeEj` | `EnnReturn enn::api::EnnSetPreferencePerfMode(unsigned int)` |
| Preferences | `_ZN3enn3api24EnnGetPreferencePerfModeEPj` | `EnnReturn enn::api::EnnGetPreferencePerfMode(unsigned int*)` |
| Preferences | `_ZN3enn3api29EnnSetPreferenceTargetLatencyEj` | `EnnReturn enn::api::EnnSetPreferenceTargetLatency(unsigned int)` |
| Preferences | `_ZN3enn3api29EnnGetPreferenceTargetLatencyEPj` | `EnnReturn enn::api::EnnGetPreferenceTargetLatency(unsigned int*)` |
| Preferences | `_ZN3enn3api23EnnSetPreferenceTimeOutEj` | `EnnReturn enn::api::EnnSetPreferenceTimeOut(unsigned int)` |
| Preferences | `_ZN3enn3api23EnnGetPreferenceTimeOutEPj` | `EnnReturn enn::api::EnnGetPreferenceTimeOut(unsigned int*)` |
| Preferences | `_ZN3enn3api27EnnSetPreferenceTriggerModeEj` | `EnnReturn enn::api::EnnSetPreferenceTriggerMode(unsigned int)` |
| Preferences | `_ZN3enn3api27EnnGetPreferenceTriggerModeEPj` | `EnnReturn enn::api::EnnGetPreferenceTriggerMode(unsigned int*)` |
| Preferences | `_ZN3enn3api24EnnSetPreferencePriorityEj` | `EnnReturn enn::api::EnnSetPreferencePriority(unsigned int)` |
| Preferences | `_ZN3enn3api24EnnGetPreferencePriorityEPj` | `EnnReturn enn::api::EnnGetPreferencePriority(unsigned int*)` |
| Preferences | `_ZN3enn3api28EnnSetPreferenceCoreAffinityEj` | `EnnReturn enn::api::EnnSetPreferenceCoreAffinity(unsigned int)` |
| Preferences | `_ZN3enn3api28EnnGetPreferenceCoreAffinityEPj` | `EnnReturn enn::api::EnnGetPreferenceCoreAffinity(unsigned int*)` |
| Preferences | `_ZN3enn3api27EnnResetPreferenceAsDefaultEv` | `EnnReturn enn::api::EnnResetPreferenceAsDefault()` |
| Misc / Debug | `_ZN3enn3api18EnnDspGetSessionIdEmPi` | `EnnReturn enn::api::EnnDspGetSessionId(unsigned long, int*)` |
| Misc / Debug | `_ZN3enn3api14EnnGetMetaInfoE19_enn_meta_type_id_emPc` | `EnnReturn enn::api::EnnGetMetaInfo(_enn_meta_type_id_e, unsigned long, char*)` |
| Misc / Debug | `_ZN3enn3api21EnnSetExecMsgAlwaysOnEv` | `EnnReturn enn::api::EnnSetExecMsgAlwaysOn()` |
| Misc / Debug | `_ZN3enn3api22EnnSetExecMsgAlwaysOffEv` | `EnnReturn enn::api::EnnSetExecMsgAlwaysOff()` |
| Misc / Debug | `_ZN3enn3api17EnnSetExecMsgRateEj` | `EnnReturn enn::api::EnnSetExecMsgRate(unsigned int)` |
| Misc / Debug | `_ZN3enn3api17EnnExecuteCommandEPKcS2_S2_S2_S2_S2_` | `EnnReturn enn::api::EnnExecuteCommand(char const*, char const*, char const*, char const*, char const*, char const*)` |
| Misc / Debug | `_ZN3enn3api22EnnProfileAppExecStartEmi` | `EnnReturn enn::api::EnnProfileAppExecStart(unsigned long, int)` |
| Misc / Debug | `_ZN3enn3api20EnnProfileAppExecEndEmi` | `EnnReturn enn::api::EnnProfileAppExecEnd(unsigned long, int)` |

---

## 4. Verifizierte Struct-Layouts und Offsets

### 4.1 Aus `third_party/executorch` und `third_party/litert` (`enn_type.h`) [Analysiert] & durch Disassemblierung bestätigt [Hardwareverifiziert]

```c
typedef uint64_t EnnModelId;

typedef enum _EnnReturn {
    ENN_RET_SUCCESS = 0,
    ENN_RET_FAILED = 1,
    ENN_RET_IO = 2,
    ENN_RET_INVAL = 3,
    ENN_RET_FILTERED = 4,
    ENN_RET_CANCELED = 5,
    ENN_RET_MEM_ERR = 6,
    ENN_RET_SIZE = 7,
    ENN_RET_FAILED_TIMEOUT_ENN = 10,
    ENN_RET_FAILED_TIMEOUT_DD = 11,
    ENN_RET_FAILED_TIMEOUT_FW = 12,
    ENN_RET_FAILED_TIMEOUT_HW_NOTRECOVERED = 13,
    ENN_RET_FAILED_TIMEOUT_HW_RECOVERED = 14,
    ENN_RET_FAILED_SERVICE_NULL = 15,
    ENN_RET_FAILED_RESOURCE_BUSY = 16,
    ENN_RET_NOT_SUPPORTED = 0xFF,
} EnnReturn;

typedef enum _enn_buf_dir_e {
    ENN_DIR_IN = 0,
    ENN_DIR_OUT = 1,
    ENN_DIR_EXT = 2,
    ENN_DIR_NONE = 3,
    ENN_DIR_SIZE = 4
} enn_buf_dir_e;

// sizeof(EnnBuffer) == 16 Bytes (arm64-v8a)
typedef struct _ennBuffer {
    void*    va;      // +0x00 (8B)
    uint32_t size;    // +0x08 (4B)
    uint32_t offset;  // +0x0C (4B)
} EnnBuffer, *EnnBufferPtr;

// sizeof(NumberOfBuffersInfo) == 8 Bytes
typedef struct _NumberOfBuffersInfo {
    uint32_t n_in_buf;   // +0x00 (4B)
    uint32_t n_out_buf;  // +0x04 (4B)
} NumberOfBuffersInfo;
```

### 4.2 `_ennBufferInfo` (40 Bytes) — aus `libenn_user.samsung_slsi.so` (`0x334dc..0x33524`) & `libenn_wrapper.so` (`0x66eb4..0x66ed4`) [Hardwareverifiziert]

Disassemblierung von `EnnGetBufferInfoByIndex` beweist folgende Schreibzugriffe auf den `EnnBufferInfo`-Ausgabepointer `x19`:

```c
// sizeof(_ennBufferInfo) == 0x28 (40 Bytes, arm64-v8a)
typedef struct _ennBufferInfo {
    bool        is_able_to_update;  // +0x00 (1B + 3B pad; in A56 2.3.30 nicht von EnnGetBufferInfoByIndex beschrieben) [Analysiert]
    uint32_t    n;                  // +0x04 (4B, aus internem Feld +0x14) [Hardwareverifiziert]
    uint32_t    width;              // +0x08 (4B, aus internem Feld +0x18) [Hardwareverifiziert]
    uint32_t    height;             // +0x0C (4B, aus internem Feld +0x1c) [Hardwareverifiziert]
    uint32_t    channel;            // +0x10 (4B, aus internem Feld +0x20) [Hardwareverifiziert]
    uint32_t    size;               // +0x14 (4B, aus internem Feld +0x0c; in libenn_wrapper.so als req_size genutzt) [Hardwareverifiziert]
    uint32_t    buffer_type;        // +0x18 (4B, aus internem Feld +0x24; + 4B Alignment-Pad bis +0x20) [Hardwareverifiziert]
    const char* label;              // +0x20 (8B, c_str() aus std::string +0x28) [Hardwareverifiziert]
} EnnBufferInfo;
```

### 4.3 `_ennBufferMetaData` — aus `libenn_user.samsung_slsi.so` (`EnnGetBufferMetaByIndex`, `0x33b3c..0x33bcc`) [Hardwareverifiziert]

Disassemblierung von `EnnGetBufferMetaByIndex` beweist folgende Offsets auf `x19`:

```c
typedef struct _ennBufferMetaData {
    const char* label;              // +0x00 (8B, c_str() des Buffer-Labels) [Hardwareverifiziert]
    uint32_t    size;               // +0x08 (4B, Byte-Größe) [Hardwareverifiziert]
    uint32_t    buffer_type;        // +0x0C (4B, Buffer-/Datentyp-ID) [Hardwareverifiziert]
    uint32_t    shape_0;            // +0x10 (4B, erste Dimension shape[0]) [Hardwareverifiziert]
    uint32_t    rest_dim_count;     // +0x14 (4B, Anzahl weiterer Dimensionen ab shape[1], 0-basiert hochgezählt) [Hardwareverifiziert]
    uint32_t    shape_rest[/*N*/];  // +0x18 (4B * k, shape[1], shape[2], ...) [Hardwareverifiziert]
} EnnBufferMetaData;
```

### 4.4 `_enn_meta_type_id_e` — aus `libenn_user.samsung_slsi.so` (`EnnGetMetaInfo`, `0x24404..0x245a8`) [Hardwareverifiziert] / [Analysiert]

In `EnnGetMetaInfo(_enn_meta_type_id_e id, EnnModelId model_id, char* out)`:
- `0x6E` (`110`): liest Versionsstring aus lokalem Client-Kontext (`[x22, #0xd0]`) [Hardwareverifiziert].
- `0x6F` (`111`): liest Versionsstring aus lokalem Client-Kontext (`[x22, #0xe8]`) [Hardwareverifiziert].
- `0x70` (`112`): gibt statisch `std::to_string(302)` (`"302"`) zurück (User-Driver / Medium-Interface-API-Version) [Hardwareverifiziert].
- Andere Werte: delegieren an `EnnMediumInterface::get_version_info(uint32_t, uint64_t)` via Binder-AIDL [Hardwareverifiziert].

---

## 5. `.nnc`-Container-Analyse (3 gepullte Galaxy-A56-Modelle)

Mit [nnc_inspect.py](file:///c:/Users/Win11%20Pro/Projects/ExyNova/tools/nnc_inspect.py) wurden drei reale Produktivmodelle vom Galaxy A56 analysiert [Hardwareverifiziert]:

### Aufbau eines `.nnc` (`ENNC`)-Containers [Hardwareverifiziert]

1. **FlatBuffer-Header**: Bytes `0x00..0x03` enthalten Root-Table-Offset (`0x00000FC0` = `4032`), Bytes `0x04..0x07` die ASCII-Magic `"ENNC"`.
2. **Root-Table (TFLite v3, `schema_ver = 211`)**:
   - `operator_codes`: mischen Standard-TFLite-Ops (`6` DEQUANTIZE, `25` RESHAPE, `53` TRANSPOSE, `114` QUANTIZE) mit Samsung-spezifischen Ops (`1012` Preproc/Custom, `1013` `ENN_NPU`).
   - `subgraphs[0]`: enthält Ein-/Ausgabe-Tensoren (meist `FLOAT32`, NCHW) und einen letzten Tensor `NPU_BINARY` (`type=UINT8`, 1D-Shape) verknüpft auf `buffers[1]`.
   - `ENN_NPUOptions` (`builtin_options_type == 127` auf Op `1013`): enthält zwei Felder:
     - `field[0]`: **FlexBuffer Root-Map** (`type=9`) mit allen Compiler-Metadaten (`COMPILED_COMMAND`, `NPUC_VERSION`, `NCP_VERSION`, `QUANT_MODE`, `QUANT_BW`, `QUANT_DEV`, `SOC_TYPE`, `HW_CFU`, `FRAMEWORK`, `NAME`, …).
     - `field[1]`: Name der eingebetteten NCP-Binärdatei (`*_ncp.bin`).
3. **Eingebettetes `NPU_BINARY` (`buffers[1]`)**: Liegt Page-aligned ab Offset `0x2000` und beginnt direkt mit der Samsung-NCP-Header-Struktur (`magic1 = 0x0C0FFEE0`, `hdr_version = 26`, `magic2 = 0xC0DEC0DE` bei `+0xC4`, gefolgt von Address/Memory/Group/Thread/LLC-Vektoren und dem Code-/Gewichts-Body ab `+body_offset`).

### Messergebnisse der 3 A56-Modelle [Hardwareverifiziert]

| Modell | Dateigröße | Input / Output | `NPUC_VERSION` | `SOC_TYPE` / `--soc-type` | Quantisierung | `NCP_VERSION` / Body |
|---|---|---|---|---|---|---|
| `B2BSFNet.nnc` | 21,41 MiB | `[1,4,864,1120]` F32 → `[1,4,864,1120]` F32 | `master_v2.2.5.i-5-gfdee61a` (`ONNX`) | `Quadra` / `--soc-type Rose --chip_version EVT1` | (keine Quant-Metadaten, FP/extern) | `v26`, `hdr=976 B`, `body=9,88 MiB` |
| `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` | 1,39 MiB | `[1,4,288,288]` F32 → `[1,2,288,288]` F32 | `HEAD_v2.2.5.k` (`SCaffe`) | `Quadra` / `--soc-type Rose --chip_version EVT0` | `HYB`, `a=8 w=8 bias=32 NFU=16 c=8` | `v26`, `hdr=848 B`, `body=446,2 KiB` |
| `SRIBMidas_aiCLARITY_2X_V200_INT16_rose.nnc` | 50,30 MiB | `[1,12,256,256]` F32 → `[1,3,1024,1024]` F32 | `master_v2.0.0.b-3314-g59b7bb8` (`SCaffe`) | `Quadra` / `--soc-type Rose --chip_version EVT0` | `ASYMM`, `a=16 w=8 bias=32` | `v26`, `hdr=976 B`, `body=28,35 MiB` |

**Wichtige Beobachtung:** Alle drei A56-Modelle tragen `SOC_TYPE=Quadra`, `--soc-type Rose`, `--npuhw hardware_configuration.EVT0.xml` und `--input_conversion hw_cfu --output_conversion hw_icfu` (`HW_CFU=true`). Sogar ein Modell mit `ex8845` (Exynos 1480) im Dateinamen wird unverändert auf dem A56 (`s5e8855`) ausgeliefert [Hardwareverifiziert].

---

## 6. Performance-Profile (`/vendor/etc/enn/custom_mode_config.json`) [Hardwareverifiziert]

| Config-ID | Kommentar / Use-Case | `FREQ_MINLOCK_NPU` / `DNC` / `DSP` | `FREQ_MINLOCK_MIF` / `INT` | `CPU` Minlocks / Affinity | `MEM_LLC_SIZE_NPUDSP_SDMA` | `SCHED_COMMON_TARGET_LATENCY` | Time Range (`OPEN` / `EXEC` / `CLOSE`) |
|---|---|---|---|---|---|---|---|
| `100001` | Boost-on-execute sample | `0 / 0 / 0` (GPU `1210 MHz`) | `1352 MHz / 0` | MID `1344 MHz` | — | `1 µs` | `off / on / off` |
| `100006` | (unnamed) | — | `0 / —` | Affinity `112` | — | — | `on / on / off` |
| `100008` | Pet Detector | — | `1352 MHz / —` | Affinity `112` | — | `15000 µs` | `off / on / off` |
| `100009` | Light Object Detector | — | — | Affinity `112` | — | `15000 µs` | `off / off / off` |
| `100010` | Video Reframe | NPU `1066 MHz` (min=max), DSP `1066 MHz`, DNC `800 MHz`, GPU `999 MHz` | `4780 MHz / 533 MHz` | MID_LOW `2362 MHz`, Affinity `124` | `2048 KB` | — | `on / on / off` |
| `100026` | Portrait Video Natural Blur | — | `1539 MHz / —` | Affinity `112` | `2048 KB` | `16000 µs` | `off / on / off` |
| `100027` | Portrait Video Human Pet Det. | — | — | Affinity `124` | `2048 KB` | `1 µs` | `on / on / off` |
| `100100` | AI Highresolution | — | `3172 MHz / 533 MHz` | BIG `3072 MHz`, MID `2746 MHz`, Aff. `1020` | `2048 KB` | `1 µs` | `on / on / off` |

**Erkenntnis:** Profil `100010` belegt harte Taktgrenzen auf S5E8855 von mindestens `1066 MHz` für NPU/DSP und `800 MHz` für DNC sowie `2048 KB` Shared LLC zwischen NPU, DSP und SDMA [Hardwareverifiziert].

---

## 7. Kernel- & Hardware-Bezug (`a56-kernel` vs. `a55-kernel`)

- `third_party/a56-kernel` (`sm-a566b_kernel`) enthält nur den GKI-Basiskern ohne `drivers/vision/npu/` oder `s5e8855`-NPU-DTS; `npu.ko` (1.265.664 B) wird als Out-of-Tree-Kernelmodul geladen [Hardwareverifiziert] / [Analysiert].
- `third_party/a55-kernel` (`s5e8845`) enthält den vollständigen Samsung-NPU-Treiber (`drivers/vision/npu/`) samt:
  - `drv_usr_if.h`: `USER_API_VERSION = 5`, `struct drv_usr_share` (`id`, `ncp_fd`, `ncp_size`, `ncp_offset`, `ncp_mmap`, `unified_op_id`).
  - `vs4l.h`: `VS4L_VERSION = 6`, ioctls `VS4L_VERTEXIOC_S_GRAPH` (`'V', 1`) bis `VS4L_VERTEXIOC_QBUF_BUNDLE_CANCEL` (`'V', 23`).
  - `ncp_header_v26.h` & `ncp_header_v27.h`: identischer Magic-Frame (`0x0C0FFEE0` / `0xC0DEC0DE`) und `CORE_GNPU0` / `CORE_SNPU0` / `CORE_UNPU0` (in v27).
  - `s5e8845-npu.dtsi`: `compatible = "samsung,exynos-npu"`, `samsung,npusys-corenum = <1>`, `sfrdnc`/`sfrsdma`/`sfrgnpu0`, `htudnc`, `fwmbox`, `dhcp`, `CMDQ_TABLE` [Analysiert].
- Auf dem A56 (`s5e8855`) existieren die Devfreq-Knoten `17000030.devfreq_npu` und `17000040.devfreq_dnc`, `npu.ko`, `samsung_iommu_v9.ko` (von `npu` referenziert), sowie `117a0000.mailbox` und `11862080.pd_icpu` [Hardwareverifiziert].

---

## 8. Live-Ausführungsergebnisse: `adb shell` vs. Android-App (`untrusted_app`) [Hardwareverifiziert]

1. **Binder-Threadpool-Anforderung (Disassemblierung + Crash-Nachweis):**
   - `EnnMediumInterface::init()` registriert einen `BnEnnCallbackAidl`-Binder-Empfänger über `IEnnInterfaceAidl::init()`.
   - In einem nativen CLI-Binary fehlt zunächst der Binder-Threadpool (`ProcessState::startThreadPool` Warnung); per `dlopen("libbinder_ndk.so")` muss ausschließlich `ABinderProcess_startThreadPool()` aufgerufen werden (ein Aufruf von `ABinderProcess_setThreadPoolMaxThreadCount(4)` in einer Android-App führt zum sofortigen `SIGABRT`: *"Binder threadpool cannot be shrunk after starting"*, da Zygote den Pool bereits initialisiert hat).
2. **`adb shell` (`u:r:shell:s0`) scheitert an Binder-Berechtigungen:**
   - Mit aktivem Binder-Threadpool weckt `exynova_npu_probe` zwar `vendor.samsung_slsi.hardware.enn_aidl-service`, jedoch schlägt `init()` mit `BR_FAILED_REPLY (29201), error: -1 (Operation not permitted)` fehl (`EnnInitialize() = ENN_RET_FAILED (1)`).
3. **`ExyNovaHardwareLab`-APK (`com.exynova.lab`, `untrusted_app`) läuft end-to-end durch:**
   - Mit `<uses-native-library android:name="libenn_public_api_cpp.so" android:required="false"/>` im Manifest liefert `EnnInitialize()` den Status `0` (`ENN_RET_SUCCESS`) und `EnnGetMetaInfo(0x70)` = `"302"`.
   - `/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` wurde direkt im App-Prozess in `13.636 ms` geöffnet, Puffer allokiert (`fd(25)=331776 B`, `fd(26)=165888 B`) und in `7.031 ms` mit `ENN_RET_SUCCESS` ausgeführt (`out_nonzero=true`, `FNV1a=0xf8602fe576a395bb`).
   - Im HAL-Log (`ENN_FRAMEWORK` PID 5364) protokolliert der Dienst `NpuUserDriver::CommitSubGraph()` sowie `Unload Accelerator(1)` und `Accelerator(4)`.

---

## 9. `libenn_model.so` (`NncParseStrategy`) & `.tflite → .nnc` Übersetzungsbefunde [Hardwareverifiziert]

1. **Schema-Version-Check (`parser.cc:58`):**
   - Ein reines Umschreiben von `"TFL3"` → `"ENNC"` wird von `ENN_FRAMEWORK` mit `TFlite schema version is wrong(3) vs required(200)` abgelehnt (`open_ms = 5.27 ms`).
   - Das Patchen von Root-Table-Slot `0` (`Model.version`) auf `211` passiert `parser.cc:58` vollständig und lädt den Graphen in `NncParseStrategy` (z. B. `mlcata.tflite`: `graph_version = 211, model_version = 101`, `Operator[0..2] FULLY_CONNECTED`, `Operator[3] SOFTMAX`).
2. **`Operator` `TargetHw`-Feld (Slot `9`, VTable-Offset `0x16`):**
   - Disassemblierung von `enn::model::NncParseStrategy::parse_operators_impl` (`0x3ac70..0x3ac9c`) zeigt, dass jeder TFLite-`Operator` am VTable-Offset `0x16` (Slot `9`) das Feld `int8 TargetHw` trägt und an `get_suitable_accelerator(idx, BuiltinOperator, TargetHw)` (`0x3b430`) übergibt:
     - `0`: CPU (`Accelerator(0)`) — im Lazy-HAL `vendor.samsung_slsi.hardware.enn_aidl-service` **nicht** registriert (`Not supported Target Device to Open / Failed to Dispatch Open User Driver : 0`).
     - `1`: NPU (`Accelerator(1)`, `NpuUserDriver`, erfordert eingebettetes `NCP v26` Binary via `ENN_NPU (1013)`).
     - `2`: GPU (`Accelerator(2)`, `GpuUserDriver::Initialize(+)` ist im HAL aktiv!).
     - `3`: DSP (`Accelerator(3)`, auf S5E8855 im HAL als `not valid` gemeldet).
   - **Schlussfolgerung:** Standard-`.tflite`-Modelle ohne Slot `9` erhalten den Defaultwert `hw: 0` (CPU) und scheitern am fehlenden CPU-UserDriver im AIDL-HAL. Eine vollständige NPU-Neukompilierung eigener Graphen erfordert daher weiterhin `NCP v26`-Codegen (`nncontainer-gen` / `AiLiteCore`), während unsere `VulkanComputeBackend`-Pipeline (`10` SPIR-V-Shader inkl. `Conv2D`, `RMSNorm`, `RoPE`, `MatVec Q8_0`) direkt bis **49.03 GFLOPS** ohne `TargetHw`-Beschränkung liefert.
