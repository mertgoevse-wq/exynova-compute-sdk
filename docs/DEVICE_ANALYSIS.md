# Geräteanalyse – Samsung Galaxy A56 5G (SM-A566B)

**Stand:** 2026-11-25  
**Gerät:** SM-A566B (A56 EU)  
**ADB-Status:** ✅ Autorisiert  
**Kernel:** 6.6.127-android15-8  

---

## 1. Geräteübersicht

| Feld | Wert |
|------|------|
| Modell | Galaxy A56 5G |
| Produkt-ID | SM-A566B |
| SoC | Exynos 1580 (S5E8855 / erd8855) |
| CPU | Tri-Cluster: Cortex-A7xx (big) + Cortex-A5xx (LITTLE) |
| GPU | Xclipse 540 (RDNA-basiert) |
| NPU | Pablo-Plattform, bis 14.7 TOPS |
| Betriebssystem | Android 17 (SDK 37) |
| Build | CP2A.260605.016 / A566BXXSFDZK1 |
| Kernel | 6.6.127-android15-8-abA566BXXSFDZK1-4k |
| Userland | toybox |
| SELinux | Enforcing |
| Debuggable | Nein (release-keys) |

---

## 2. NPU-Subsystem (Pablo)

### 2.1 Kernel-Module (alle geladen)

| Modul | Größe (Bytes) | Konsumenten | Funktion |
|-------|---------------|-------------|----------|
| `npu` | 1 265 664 | 0 | Haupttreiber |
| `pablo_icpu` | 155 648 | 1 (fimc_is) | NPU Compute Unit |
| `pablo_hws` | 1 105 920 | 1 (fimc_is) | NPU Hardware Services |
| `pablo_libs` | 475 136 | 12 | Shared NPU-Libs |
| `pablo_smc` | 16 384 | 1 (fimc_is) | NPU SMC-Calls (Secure Monitor) |
| `votf` | 90 112 | 2 (gdc, fimc_is) | Vision/Tensor Optimization |
| `samsung_iommu_v9` | 61 440 | 23 (inkl. npu) | IOMMU-Treiber |
| `samsung_dma_heap` | 348 160 | 179 | DMA-Heap-Allokator |

### 2.2 Device Nodes

| Node | Typ | Major/Minor | Zugänglich |
|------|-----|-------------|------------|
| `/dev/vertex10` | Character Device | 82 / 10 | ✅ Ja |
| `/sys/class/misc/vertex10/` | Sysfs | — | Teilweise (manche Files: Permission Denied) |

### 2.3 Platform Devices (Device Tree)

```
117a0000.mailbox        ← NPU-HW-Kommunikation
11862080.pd_icpu        ← NPU Power Domain
17000030.devfreq_npu    ← NPU Devfreq (Governor: verweigert)
10e00000.sgpu           ← GPU (sichtbar)
11710000.vts            ← GPU Memory Management (5 Sub-Nodes vts_dma@0..4)
```

### 2.4 DMA Heaps (relevant für NPU)

| Heap | Nutzung |
|------|---------|
| `system` | Allgemeiner DMA-BUF |
| `system-direct` | Direkter Systemzugriff |
| `camera` / `camera-uncached` | Kamera-Pipelines |
| `camerapool` / `camerapool-uncached` | Camera-Pool |
| `secure_camera-secure` | Sichere Kamera-DMA |
| `vframe-secure` / `vscaler-secure` | Video Frame (NPU-relevant) |
| `dmabuf_container` | Container für DMA-BUFs |

---

## 3. GPU-Subsystem (Xclipse 540)

### 3.1 Kernel-Modul

| Modul | Größe | Konsumenten | Governor |
|-------|-------|-------------|----------|
| `sgpu` | 950 272 B | 29 | `sgpu_governor` |

### 3.2 Vulkan/Treiber

| Eigenschaft | Wert |
|-------------|------|
| Vulkan HAL | `/vendor/lib64/hw/vulkan.samsung.so` |
| Größe | 46 697 112 Bytes (~46 MB) |
| Alternative | `/system/vendor/lib64/hw/vulkan.samsung.so` |
| ro.hardware.vulkan | `samsung` |
| ro.hardware.egl | `samsung` |
| ro.hwui.use_vulkan | `true` |
| OpenGL ES Version | 196610 (3.2) |
| Renderer-String | `GL: Samsung Electronics Co., Ltd., ANGLE ((Samsung Xclipse 540) on Vulkan 1.3.304)` |
| GPU Memory Total | 275 252 kB |
| GPU Swap | 48 196 kB |

### 3.3 ANGLE-Layer (OpenGL ES → Vulkan)

Der Gerät verwendet **ANGLE** als Kompatibilitätsschicht zwischen OpenGL ES und dem nativen Vulkan-Treiber.
Alle OpenGL ES 3.2-Aufrufe werden transparent in Vulkan umgewandelt.

```
Renderer: ANGLE ((Samsung Xclipse 540) on Vulkan 1.3.304)
┌─────────────┐    ┌──────────┐    ┌───────────────┐
│ GL ES App   │ ─► │  ANGLE   │ ─► │ vulkan.samsung│
│  OpenGL ES  │    │ Transl.  │    │     .so       │
│  3.2        │    │ Layer    │    │ (AMD PAL)     │
└─────────────┘    └──────────┘    └───────────────┘
```

**Auswirkungen auf ExyNova:**
- Direct-Vulkan-Zugang ist der bevorzugte Weg (kein Overhead durch GL Translation)
- Vulkan-Kommandos können direkt an den Xclipse 540 gesendet werden
- Compute-Shaders sind über `VK_KHR_shader_float16_int8` + `VK_EXT_shader_core_properties` erreichbar

### 3.4 Dual-GPU DRM-Topologie

Das System verfügt über **zwei separate DRM-Karten**, was auf eine physische Aufteilung
der GPU-Funktionen hindeutet:

| DRM-Karte | Render-Node | Verbinder | Bemerkung |
|-----------|-------------|-----------|-----------|
| card0 (0x10e00000.sgpu) | renderD128 | DSI-1 (connected) | Haupt-GPU, Display-Ausgabe |
| card1 | renderD129 | DSI-1 (connected) + Writeback-1 (connected!) | Sekundär-GPU mit Writeback-Support |

**Writeback-Support (`card1-Writeback-1`)** ist ein entscheidender Befund:
- Ermöglicht das direkte Readback von GPU-Compute-Ergebnissen ohne Camera-Puffer
- Keine Notwendigkeit für complex dma-buf-imports aus dem Kamera-Pipeline
- Kann für Benchmarking und Debugging verwendet werden

### 3.5 Interrupt-Analyse (GICv3 IRQ 339)

| Komponente | IRQ | Unterbrechungen | Adresse |
|------------|-----|-----------------|---------|
| `amdgpu` (GPU-Hauptinterrupt) | 339 | **6 834 670** | — |
| `168c0000.drmdsm` (Display-State-Machine) | 334 | 4 923 010 | — |
| `16940000.drmdecon` (Display Controller) | 309–310 | ~5.9 Mio | Display Panel |
| 5× `drmdpp` (Display Post-Processing) | 316–333 | ~22 Mio | Kernpaar-abhängig |

Die GPU ist aktiv und generiert signifikante Interrupt-Last. Im Gegensatz dazu zeigt
`exynos-npu` (IRQ 341) aktuell **null Interrupts** — der NPU-Subtreiber ist im Leerlauf.

### 3.6 Power Domains

```
pd_g3dcore   (0x11862140)  ← GPU Kern Power Domain
pd_vts       (0x11861a40)  ← Video Timing Controller
pd_sdma      (0x11862100)  ← System DMA (für GPU/NPU gemeinsam)
```

### 3.7 OpenCL-Status (Korrigiert & Hardwareverifiziert)

Entgegen der ersten Annahme existiert OpenCL auf dem Galaxy A56 sehr wohl:
- `/vendor/etc/public.libraries.txt` exportiert `libOpenCL.so` explizit für Apps (`uses-native-library`).
- `/vendor/lib64/libOpenCL.so` (50.536 B) delegiert an `/vendor/lib64/libSGPUOpenCL.so` (70.012.152 B).
- Eine Live-OpenCL-Probe im `exynova_cli` und in der `ExyNovaHardwareLab`-App liefert `Samsung Mobile GPU Platform` mit `1` GPU-Device: `Samsung Xclipse 540` (Treiber `3.546, 1cda690147`). Vulkan Compute bleibt dennoch der primäre Hochleistungspfad für ExyNova, während OpenCL als zusätzliches Forschungsziel dokumentiert ist.

---

## 4. ENN (Exynos Neural Network) Framework

### 4.1 Bibliotheks-Katalog

| Bibliothek | Rolle |
|------------|-------|
| `libenn_public_api_cpp.so` | **C-API (Primärer Zugangsweg)** |
| `libenn_common_utils.so` | Gemeinsame Utils |
| `libenn_engine.so` | Kern-Engine (strings: Permission Denied) |
| `libenn_model.so` | Modell-Loader |
| `libenn_user.samsung_slsi.so` | Samsung SLSI User-Space Driver |
| `libenn_user_driver_cpu.so` | CPU-Backend-Treiber |
| `libenn_user_driver_gpu.so` | GPU-Backend-Treiber |
| `libenn_user_driver_unified.so` | Unified Multi-Backend |
| `libenn_user_lib.so` | Benutzerbibliothek |
| `libenn_wrapper.so` | JNI/Wrapper-Layer |
| `vendor.samsung_slsi.hardware.enn_aidl-V1-ndk.so` | **AIDL HAL** |

### 4.2 ENN C-API (aus `libenn_public_api_cpp.so`)

Namespace: `enn::api`

**Modell-Lifecycle:**
```cpp
// Modell öffnen (verschiedene Quellen)
int EnnOpenModel(const char* path, unsigned long* handle);
int EnnOpenModelFromMemory(const char* data, size_t len, unsigned long* handle);
int EnnOpenModelWithWeight(const char* path, ennsBuffer** weights, size_t n, unsigned long* handle);
int EnnOpenModelFromFd(int fd, unsigned long* handle);

// Modell schließen
int EnnCloseModel(unsigned long handle);
```

**Buffer-Management:**
```cpp
// Buffer erstellen (mit Host-Zugriff möglich!)
int EnnCreateBuffer(ennsBuffer** buf, size_t size, bool host_accessible);

// Alle Puffer allozieren
int EnnAllocateAllBuffers(unsigned long handle, ennsBuffer*** out_bufs,
                          NumberOfBuffersInfo* info, int direction, bool host_access);

// Buffer-Info abfragen
int EnnGetBuffersInfo(unsigned long handle, NumberOfBuffersInfo* info);
int EnnGetBufferInfoByIndex(ennsBufferInfo* info, unsigned long handle,
                            enns_buf_dir_e dir, unsigned int idx);
int EnnGetBufferMetaByIndex(ennsBufferMeta* meta, unsigned long handle,
                            enns_buf_dir_e dir, unsigned int idx);

// File Descriptor extrahieren (für DMA-BUF-Sharing!)
int EnnGetFileDescriptorFromEnnBuffer(ennsBuffer* buf, int* fd);
```

**Buffer setzen/aktualisieren:**
```cpp
int EnnSetBufferByIndex(unsigned long handle, enns_buf_dir_e dir,
                        unsigned int idx, ennsBuffer* buf, int step);
int EnnSetBuffers(unsigned long handle, ennsBuffer** bufs, int count);
int EnnPrepareBatch(unsigned long handle, NumberOfBuffersInfo* info);
int EnnUpdateBufferInfoByIndex(...);
int EnnGenerateBufferSpace(unsigned long handle, int direction);
```

**Ausführung:**
```cpp
// Synchron
int EnnExecuteModel(unsigned long handle, int flags);
int EnnExecuteModelWithFlag(unsigned long handle, int flags, int sync);

// Asynchron
int EnnExecuteModelAsync(unsigned long handle, int flags);
```

### 4.3 ENN AIDL HAL (`vendor.samsung_slsi.hardware.enn_aidl-V1-ndk.so`)

```
Interface: IEnnInterfaceAidl
Callback:  IEnnCallbackAidl

init(shared_ptr<IEnnCallbackAidl>) → int
open_model(LoadParameter) → SessionBufInfo
update_buffer(long sessionId, InferenceData) → long[]
execute_model(vector<long> sessionIds, int flags) → int
execute_model_cancel(vector<long> sessionIds) → int
explicit_map_model(long sessionId) → int
explicit_unmap_model(long sessionId) → int
close_model(long sessionId) → int
decrypt_model(LoadParameter) → int
custom_interface(int cmd, GeneralParameter) → int/long
custom_interface_ret_u64(int cmd, GeneralParameter) → long*
```

### 4.4 Performance-Konfiguration (`/vendor/etc/enn/custom_mode_config.json`)

Entdeckte Profile mit Frequenz-Locks und Latenz-Zielen:

| ID | Name | NPU Freq | CPU | GPU | MIF | Ziel-Latenz |
|----|------|----------|-----|-----|-----|-------------|
| 100001 | Boost-on-execute | — | MID: 1.344 GHz | 1210 MHz | 1.352 GHz | — |
| 100006 | Background Load | — | Affinity=112 | — | Off | — |
| 100008 | Pet Detector | — | Affinity=112 | — | 1.352 GHz | 15 ms |
| 100009 | Light Object Det. | — | Affinity=112 | — | — | 15 ms |
| 100010 | Video Reframe | **1066 MHz** | MID_LOW: 2.362 GHz | 999 MHz | **4.78 GHz** | — |
| 100026 | Portrait Blur | — | Affinity=112 | — | 1.539 GHz | 16 ms |
| 100027 | Portrait Human/Pet | — | Affinity=124 | — | — | 1 µs |
| 100100 | AI Highresolution | — | BIG: 3.072 GHz | — | 3.172 GHz | — |

**Wichtige Erkenntnisse:**
- LLC-Shared-Cache von 2048 KB zwischen NPU/DSP/SDMA
- `MEM_MO_SCEN_ID_CUSTOMIZED`: 0=default, 1=heavy, 2=performance
- NPU wird nur aktiv für Video Reframe (100010) und Portrait Detection minge-lockt
- Für allgemeine inference bleibt NPU-Frequenz dynamisch

---

## 5. Zugriffspfad-Analyse

### Empfohlener Primärpfad: ENN C-API

```
✅ libenn_public_api_cpp.so verfügbar
✅ EnnCreateBuffer mit host_accessible=true erlaubt DMA-BUF-Sharing
✅ EnnGetFileDescriptorFromEnnBuffer für inter-process buffer sharing
✅ Keine AIDL-/Service-Abhängigkeit nötig
✅ Modelle direkt vom Dateisystem oder aus Memory ladbar
✅ Async Execution unterstützt
```

###Fallback: ENN AIDL HAL

```
⚠️ Benötigt laufenden Vendor-Service
⚠️ Callback-basiert (asynchronous)
✅ Vollständig rekonstruierte Interface-Signaturen vorhanden
```

### Abgeschnitte Pfade

```
❌ NNAPI (Android Neural Networks API) — Framework vorhanden, aber Backend-Status unbekannt
❌ Direkter Vertex10-Zugriff über ioctl — SELinux/Permission-Einschränkungen
❌ Root-Zugriff — nicht erwünscht (SELinux enforcing, release-keys)
```

---

## 6. Kernel-Quellen-Status

| Repo | Pfad | Status | Nächster Schritt |
|------|------|--------|------------------|
| a56-kernel | research/third_party/a56-kernel | Geclont, SHA korrekt | Sparse Checkout fixen (Windows path limits) |
| a55-kernel | research/third_party/a55-kernel | Geclont | Vergleichend nutzen |
| a56-device | research/third_party/a56-device | Geclont | DTS für Exynos 1580 Nodes analysieren |
| enn | research/third_party/enn | Geclont | API-Header und Modellformat dokumentieren |

**Blocker:** Windows-git-path-limitation verhindert sparse checkout für Pfade mit besonders langen oder ungültigen Zeichensätzen (nouveau-Pfade). Workaround: Nur samsung relevante Pfade explizit includieren.

---

## 7. OpenCL-Status (Verifiziert)

OpenCL wurde über `/vendor/lib64/libOpenCL.so` (`libSGPUOpenCL.so`) auf dem Galaxy A56 bestätigt: `Samsung Mobile GPU Platform` / `Samsung Xclipse 540` (`3.546, 1cda690147`). Siehe Abschnitt 3.7 und [HARDWARE_EVIDENCE.md](HARDWARE_EVIDENCE.md).

---

## 8. Nächste Schritte (Phase 1 → Phase 5)

1. **[Phase 1]** Kernel-Quellen materialisieren (sparse checkout fix)
2. **[Phase 1]** Device Tree .dts für Exynos 1580 NPU/GPU-Nodes extrahieren
3. **[Phase 1]** ENN Header/Search in `enn`-Repo
4. **[Phase 5]** Vulkan-GPU-Probe: Shader-Extensions, compute queue validieren
5. **[Phase 6]** CPU-Reference-Backend implementieren
6. **[Phase 6]** Minimaler GPU-Compute-Kernel (Vulkan compute shader)
7. **[Phase 7]** Heterogeneous Runtime Architektur entwerfen

---

*Generiert durch ExyNova Hardware Recon Agent*
