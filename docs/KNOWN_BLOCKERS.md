# Bekannte Blocker & Grenzen – ExyNova Compute SDK

| ID | Blocker | Schwere | Evidenz / Ursache | Status / Lösungspfad |
|---|---|---|---|---|
| **BLK-01** | **ENN in `adb shell` (`u:r:shell:s0`) blockiert** | Mittel | `IEnnInterfaceAidl::init()` liefert `BR_FAILED_REPLY (-1 Operation not permitted)` | **Gelöst über App-Kontext:** `ExyNovaHardwareLab`-APK (`untrusted_app` + `<uses-native-library>`) führt ENN erfolgreich aus |
| **BLK-02** | **Kein NNAPI Vendor-HAL auf Android 17** | Hoch | `probe_nnapi()` meldet nur `nnapi-reference` (CPU) | NNAPI als `UNSUPPORTED` markiert; ENN + Vulkan Compute sind die aktiven Pfade |
| **BLK-03** | **Direkter `/dev/vertex10`-IOCTL-Zugriff** | Hoch | SELinux `Enforcing` beschränkt `/dev/vertex10` auf `hal_enn_default` | Regulärer Userspace-Zugriff über `libenn_public_api_cpp.so` |
| **BLK-04** | **`third_party/a56-kernel` ohne `drivers/vision/npu`** | Mittel | `npu.ko` ist Out-of-Tree | `third_party/a55-kernel` (`S5E8845`) als Referenz genutzt |
| **BLK-05** | **NPU-Codegen (`NCP v26`) für eigene LLMs / TFLite ohne `TargetHw`** | Hoch | Standard-TFLite-Ops ohne `Operator` Slot `9` (`0x16`) werden auf `hw: 0` (deaktivierter CPU-UserDriver) geleitet; `NpuUserDriver` erfordert `NCP v26`-Binary (`nncontainer-gen` / geschlossenes `AI LiteCore`) | **Lösung implementiert:** LLMs (`Q8_0`), Vision (`Conv2D`) & beliebige eigene Graphen laufen direkt auf der **Xclipse 540 Vulkan GPU (bis 49 GFLOPS)**; vorkompilierte `.nnc`-Modelle laufen auf der NPU |
