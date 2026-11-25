# Build-Anforderungen – ExyNova Compute SDK

**Stand:** 2026-11-25

## Minimum Required

| Komponente | Mindestversion | Zweck |
|------------|---------------|-------|
| Android NDK | 27.0 | Native Compilation für ARM64 |
| CMake | 3.22 | Build-System |
| LLVM/Clang | NDK-integriert | ARM64 Cross-Compilation |
| Python | 3.10+ | Skripte, Tests |
| Git | 2.40+ | Versionskontrolle |

## Recommended

| Komponente | Version | Zweck |
|------------|---------|-------|
| Ninja | 1.11+ | Schnelle Native Builds |
| Node.js | 20+ | CI-Skripte, optional |
| Java/JDK | 17+ | Android Build (optional) |

## Environment Setup (Windows)

```powershell
# Einmalig setzen (oder in $PROFILE)
$SDK = "C:\Users\Win11 Pro\Android\Sdk"
$NDK = "$SDK\ndk\27.2.12479018"
$CMAKE = "$SDK\cmake\3.22.1\bin"

$env:ANDROID_SDK_ROOT = $SDK
$env:ANDROID_NDK_HOME = $NDK
$env:PATH = "$NDK\toolchains\llvm\prebuilt\windows-x86_64\bin;$CMAKE;$env:PATH"
```

## Build-Ziele

### Host-Builds (Windows)
```powershell
cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release
cmake --build build/host -j4
```

### Android-Builds (ARM64)
```powershell
cmake -S . -B build/android `
  -DCMAKE_TOOLCHAIN_FILE="$env:ANDROID_NDK_HOME\build\cmake\android.toolchain.cmake" `
  -DANDROID_ABI=arm64-v8a `
  -DANDROID_PLATFORM=android-34 `
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/android -j4
```

## Ressourcenbeschränkungen

- **RAM:** 16 GB → Native Builds mit maximal 4 Worker
- **SSD:** ~70 GB frei → Große Downloads vermeiden
- **Kein WSL/Docker:** Alles native Windows
