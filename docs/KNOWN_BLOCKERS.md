# Bekannte Blocker & Grenzen – ExyNova Compute SDK

| ID | Blocker | Schwere | Evidenz / Ursache | Aktueller Workaround / Nächster Schritt |
|---|---|---|---|---|
| **BLK-01** | **Galaxy A56 USB/ADB aktuell getrennt** | Hoch (temporär) | `adb devices -l` meldet aktuell kein Gerät (vermutlich Kabel/Standby nach vorangegangenen Dumps) | USB-Kabel neu verbinden, Display entsperren, dann `.\scripts\run_device_tests.ps1` ausführen |
| **BLK-02** | **Kein NNAPI Vendor-HAL auf Android 17** | Hoch (permanent für NNAPI) | `dumpsys neuralnetworks` fehlt, keine `/vendor/lib64/*neural*` | NNAPI-Pfad als `UNSUPPORTED` markiert; primärer NPU-Pfad läuft über Samsung ENN (`libenn_public_api_cpp.so`) |
| **BLK-03** | **Direkter `/dev/vertex10`-IOCTL-Zugriff** | Hoch (SELinux) | `crw-r--r-- system system`, SELinux `Enforcing` erlaubt `ioctl` nur für `hal_enn_default` | Kein Umgehen von SELinux; regulärer Zugriff über `libenn_public_api_cpp.so` / `IEnnInterfaceAidl/default` |
| **BLK-04** | **`third_party/a56-kernel` ohne `drivers/vision/npu`** | Mittel | Samsung GKI-Repo enthält Out-of-Tree-NPU-Treiber `npu.ko` nicht im OSS-Dump | `third_party/a55-kernel` (`S5E8845`) als Referenz für `vs4l.h` und `ncp_header_v26.h` genutzt |
| **BLK-05** | **NPU-Ausführung im `adb shell`-Kontext noch ungetestet** | Offen | `exynova_npu_probe` ist ARM64-kompiliert, konnte wegen BLK-01 noch nicht auf dem Gerät gestartet werden | Direkt nach USB-Reconnect testen; falls `shell`-Kontext blockiert, über Android-APK (`untrusted_app`) testen |
