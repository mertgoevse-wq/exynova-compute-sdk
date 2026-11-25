# Bekannte Blocker & Grenzen – ExyNova Compute SDK

| ID | Blocker | Schwere | Evidenz / Ursache | Status / Lösungspfad |
|---|---|---|---|---|
| **BLK-01** | **ENN in `adb shell` (`u:r:shell:s0`) blockiert** | Mittel | `IEnnInterfaceAidl::init()` schlägt mit `BR_FAILED_REPLY (-1 Operation not permitted)` fehl | **Gelöst über App-Kontext:** `ExyNovaHardwareLab`-APK (`untrusted_app` mit `<uses-native-library>`) führt ENN erfolgreich aus |
| **BLK-02** | **Kein NNAPI Vendor-HAL auf Android 17** | Hoch (permanent für NNAPI) | `probe_nnapi()` findet nur `nnapi-reference` (CPU) | NNAPI als `UNSUPPORTED` markiert; primärer NPU-Pfad läuft über Samsung ENN |
| **BLK-03** | **Direkter `/dev/vertex10`-IOCTL-Zugriff** | Hoch (SELinux) | `crw-r--r-- system system`, SELinux `Enforcing` | Kein Bypass; regulärer Zugriff über `libenn_public_api_cpp.so` / `IEnnInterfaceAidl/default` |
| **BLK-04** | **`third_party/a56-kernel` ohne `drivers/vision/npu`** | Mittel | Out-of-Tree-Treiber `npu.ko` nicht im GKI-OSS-Repo enthalten | `third_party/a55-kernel` (`S5E8845`) als Referenz genutzt |
| **BLK-05** | **NPU-Compiler für eigene Graphen (`IR -> .nnc / NCP v26`)** | Hoch (Forschung offen) | Eigene Modelle erfordern `NPUC`/`AiLiteCore` oder `NCP v26` Codegen | Bisher nur vorkompilierte `.nnc`-Container via `OpType::EnnPrecompiled` auf NPU ausführbar; eigene IR-Ops laufen verifiziert auf GPU (`Vulkan`) & CPU |
