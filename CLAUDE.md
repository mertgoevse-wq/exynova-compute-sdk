# ExyNova Compute SDK

Autonomes Hardware-Research-, Compiler- und Runtime-Projekt für Samsung Exynos 1580.

## Schnellstart

```bash
# Feature-Branch
git checkout feat/exynova-hardware-research

# Toolchain setzen (Windows)
$env:ANDROID_SDK_ROOT = "C:\Users\Win11 Pro\Android\Sdk"
$env:ANDROID_NDK_HOME = "C:\Users\Win11 Pro\Android\Sdk\ndk\27.2.12479018"
$env:PATH += ";C:\Users\Win11 Pro\Android\Sdk\cmake\3.22.1\bin"

# Device-Profil sammeln
.\tools\collect_device_profile.ps1

# Host-Builds
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=$env:ANDROID_NDK_HOME\build\cmake\android.toolchain.cmake
cmake --build build -j4
```

## Dokumentation

- [HOST_ENVIRONMENT.md](docs/HOST_ENVIRONMENT.md)
- [BUILD_REQUIREMENTS.md](docs/BUILD_REQUIREMENTS.md)
- [PROJECT_STATUS.md](docs/PROJECT_STATUS.md)
- [HANDOFF.md](docs/HANDOFF.md)

## Phasen

0. Bootstrap & Bestandsaufnahme
1. Tiefgehende Geräteanalyse
2. Vergleichende Exynos-Forschung
3. Erweiterte Quellen und Skills
4. NPU Reverse Engineering
5. GPU Engineering (Xclipse 540)
6. ExyNova Compiler
7. Heterogeneous Runtime
8. SDK & Android Native API
9. Hardware Lab App
10. Windows Compute Lab
11. Wissenschaftliche Hardwareverifikation
12. Hypothesengetrieben Try & Error
13. Ressourcen- und Tokenoptimierung
14. GitHub, CI und Open Source

## Agenten-Rollen

Siehe [AGENTS.md](AGENTS.md) für die multidisziplinären Forschungsrollen.
