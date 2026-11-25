# Host-Umgebung – ExyNova Compute SDK

**Datum:** 2026-11-25  
**Gerät:** Dell Latitude 5530  
**Betriebssystem:** Windows 11 Pro (Build 10.0.26300)

## CPU

| Eigenschaft | Wert |
|-------------|------|
| Modell | Intel Core i5-1245U (Alder Lake-U) |
| Physische Kerne | 10 (2 P-Core + 8 E-Core) |
| Logische Prozessoren | 12 |
| Max. P-Core-Turbo | 4,4 GHz |
| Max. E-Core-Turbo | 3,3 GHz |

## Speicher

| Eigenschaft | Wert |
|-------------|------|
| RAM | 16 GB DDR4-3200, Dual-Channel (2×8 GB SK Hynix) |
| SSD | ~512 GB |
| Freier SSD-Speicher | ~70,5 GB |
| Auslagerungsdatei | initial 32 GB, max. 64 GB |

## GPU

| Eigenschaft | Wert |
|-------------|------|
| Modell | Intel Iris Xe Graphics |
| Treiber | 32.0.101.7088 |

## Installierte Werkzeuge

| Werkzeug | Version | Pfad | Status |
|----------|---------|------|--------|
| Git | 2.56.1 | Systemweit | ✅ Vorhanden |
| GitHub CLI | — | Systemweit | ✅ Verbunden (mertgoevse-wq) |
| ADB | 1.0.41 | WinGet-Paket | ✅ Vorhanden |
| PowerShell | 7.7+ | Systemweit | ✅ Vorhanden |
| Java | OpenJDK 25.0.5 LTS | Temurin | ✅ Vorhanden |
| Python | 3.14.7 | Systemweit | ✅ Vorhanden |
| Node.js | 24.22.1 | Systemweit | ✅ Vorhanden |
| npm | — | Node.js | ✅ Vorhanden |
| Android SDK | — | `C:\Users\Win11 Pro\Android\Sdk` | ✅ Vorhanden |
| CMake | 3.22.1 | Android SDK | ⚠️ Nicht im PATH |
| NDK | 27.0 / 27.1 / 27.2 | Android SDK | ⚠️ Nicht im PATH |
| LLVM/Clang | (NDK-integriert) | NDK 27.x | ⚠️ Nicht im PATH |
| MSBuild | — | VS 2022 Community | ⚠️ Nicht im PATH |
| Ninja | — | — | ❌ Fehlt |
| Visual Studio Build Tools | — | — | ⚠️ Unvollständig |
| WSL | — | Deinstalliert | ❌ Entfernbar |

## Empfohlene Installationen

```powershell
# Ninja (für schnelle Native Builds)
winget install --id Google.Ninja

# CMake (neuere Version, falls nötig)
winget install --id Kitware.CMake

# Falls benötigt: LLVM für Windows
winget install --id LLVM.LLVM
```

## PowerShell-Konfiguration

```powershell
# Toolchain-Umgebung setzen (temporär oder in $PROFILE)
$env:ANDROID_SDK_ROOT = "C:\Users\Win11 Pro\Android\Sdk"
$env:ANDROID_NDK_HOME = "C:\Users\Win11 Pro\Android\Sdk\ndk\27.2.12479018"
$env:PATH += ";$env:ANDROID_NDK_HOME\toolchains\llvm\prebuilt\windows-x86_64\bin"
$env:PATH += ";$env:ANDROID_SDK_ROOT\cmake\3.22.1\bin"
$env:PATH += ";$env:ANDROID_SDK_ROOT\platform-tools"
```
