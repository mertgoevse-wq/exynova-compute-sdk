#!/usr/bin/env pwsh
# Requires: PowerShell 7+, ADB authorized device
param(
    [string]$OutputDir = "$PSScriptRoot\..\local_artifacts",
    [switch]$Verbose
)

$ErrorActionPreference = "Stop"

# Path-Traversal-Schutz: resolved absolut und verbleibt innerhalb des Projekts
$projectRoot = (Resolve-Path "$PSScriptRoot\..").Path
$resolvedOut = Resolve-Path -LiteralPath $OutputDir -ErrorAction SilentlyContinue
if (-not $resolvedOut) {
    # Erster Lauf — Target existiert noch nicht; auflösen via Parent
    $parent  = Split-Path $OutputDir -Parent
    $resolvedParent = Resolve-Path -LiteralPath $parent -ErrorAction SilentlyContinue
    if (-not $resolvedParent) { throw "Unresolved OutputDir: $OutputDir" }
    $safeBase = Join-Path $resolvedParent.Path (Split-Path $OutputDir -Leaf)
} else {
    $safeBase = $resolvedOut.Path
}
if (-not $safeBase.StartsWith($projectRoot + '\')) {
    throw "OutputDir '$OutputDir' liegt außerhalb des Projekt-Root ($projectRoot)"
}
$OutputDir = $safeBase

$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$deviceOut = Join-Path $OutputDir "device-$timestamp"
New-Item -ItemType Directory -Force -Path $deviceOut | Out-Null

function Run-ADB {
    param([string[]]$Args)
    $outputFile = Join-Path $deviceOut "tmp_$(($args | ForEach-Object { $_ -replace '/','_' -replace '-','_' }) -join '_').txt"
    $proc = Start-Process adb -ArgumentList $Args -NoNewWindow -Wait -PassThru -RedirectStandardOutput $outputFile
    if ($Verbose) { Write-Host "adb $($Args -join ' ') [exit=$($proc.ExitCode)]" }
}

# 1. Grundlegende Geräteinformationen
Run-ADB -Args @("shell", "getprop", "ro.product.model")
Run-ADB -Args @("shell", "getprop", "ro.board.platform")
Run-ADB -Args @("shell", "getprop", "ro.build.version.release")
Run-ADB -Args @("shell", "getprop", "ro.build.version.sdk")
Run-ADB -Args @("shell", "getprop", "ro.build.fingerprint")
Run-ADB -Args @("shell", "getprop", "ro.build.tags")
Run-ADB -Args @("shell", "uname", "-a")
Run-ADB -Args @("shell", "getenforce")
Run-ADB -Args @("shell", "cat", "/proc/cpuinfo")
Run-ADB -Args @("shell", "cat", "/proc/meminfo")
Run-ADB -Args @("shell", "cat", "/proc/version")
Run-ADB -Args @("shell", "getprop", "ro.hardware")
Run-ADB -Args @("shell", "getprop", "ro.chipname")
Run-ADB -Args @("shell", "getprop", "ro.soc.manufacturer")
Run-ADB -Args @("shell", "getprop", "ro.soc.model")

# 2. Hardware-Schnittstellen
Run-ADB -Args @("shell", "ls", "-la", "/dev/vertex*")
Run-ADB -Args @("shell", "ls", "-la", "/vendor/etc/enn")
Run-ADB -Args @("shell", "ls", "/dev/msm_mdpp*")
Run-ADB -Args @("shell", "ls", "/sys/class/devfreq/")
Run-ADB -Args @("shell", "cat", "/sys/class/misc/vertex0/device/version")
Run-ADB -Args @("shell", "cat", "/sys/kernel/debug/dma_buf/status")

# 3. Services & HALs
Run-ADB -Args @("shell", "dumpsys", "npu")
Run-ADB -Args @("shell", "dumpsys", "neuralnetworks")
Run-ADB -Args @("shell", "service", "list") | Select-Object -First 50
Run-ADB -Args @("shell", "lshal") | Select-Object -First 30
Run-ADB -Args @("shell", "getprop", "ro.vendor.api.level")
Run-ADB -Args @("shell", "getprop", "ro.vendor.api_level")

# 4. Treiber & Module
Run-ADB -Args @("shell", "lsmod")
Run-ADB -Args @("shell", "cat", "/proc/modules")
Run-ADB -Args @("shell", "ls", "/vendor/lib*/hw/*gpu*")
Run-ADB -Args @("shell", "ls", "/vendor/lib*/hw/*display*")
Run-ADB -Args @("shell", "find", "/vendor", "-name", "*enn*", -o, "-name", "*npu*", -o, "-name", "*vision*") 2>$null

# 5. GPU-Informationen
Run-ADB -Args @("shell", "getprop", "ro.hardware.vulkan")
Run-ADB -Args @("shell", "getprop", "debug.hwui.renderer")
Run-ADB -Args @("shell", "dumpsys", "SurfaceFlinger") | Select-String -Pattern "Vulkan|GPU| renderer" | Select-Object -First 10

# 6. Partitionen & Speicher
Run-ADB -Args @("shell", "df", "-h")
Run-ADB -Args @("shell", "mount")

# Zusammenfassung schreiben
$body = @"
# Device Profile – $timestamp
**Gerät:** $(Get-Content "$deviceOut\tmp_ro.product.model.txt" -ErrorAction SilentlyContinue)
**Plattform:** $(Get-Content "$deviceOut\tmp_ro.board.platform.txt" -ErrorAction SilentlyContinue)
**Android Version:** $(Get-Content "$deviceOut\tmp_ro.build.version.release.txt" -ErrorAction SilentlyContinue)
**Kernel:** $(Get-Content "$deviceOut\tmp_uname_-a.txt" -ErrorAction SilentlyContinue)
**SELinux:** $(Get-Content "$deviceOut\tmp_getenforce.txt" -ErrorAction SilentlyContinue)

## Vollständige Rohdaten
Alle `adb shell`-Ausgaben gespeichert unter `$deviceOut\`.

---
Generiert von collect_device_profile.ps1 | ExyNova Compute SDK
"@

$body | Out-File -FilePath "$deviceOut\README.md" -Encoding utf8
Write-Host "Device profile saved to: $deviceOut" -ForegroundColor Green
