<#
.SYNOPSIS
    Deploys and runs compiled ExyNova ARM64 binaries on a connected Samsung Galaxy A56 via ADB.
#>
param(
    [string]$BuildDir = "build-android",
    [string]$RemoteDir = "/data/local/tmp/exynova",
    [string]$LogFile = "local_artifacts/device_test_run.log",
    [string]$BenchJson = "local_artifacts/a56_bench_results.json"
)

$ErrorActionPreference = 'Continue'

$devOut = adb devices -l 2>&1
Write-Output $devOut
if (-not ($devOut -match '\sdevice\s')) {
    Write-Error "Kein autorisiertes Android-Gerät per ADB verbunden (Status 'device' nicht gefunden). Bitte USB-Kabel prüfen / Display entsperren."
    exit 1
}

New-Item -ItemType Directory -Force -Path (Split-Path $LogFile) | Out-Null
$bins = @("test_vulkan_compute", "exynova_npu_probe", "exynova_cli")
foreach ($b in $bins) {
    $p = Join-Path $BuildDir $b
    if (-not (Test-Path $p)) {
        Write-Error "Binary nicht gefunden: $p (zuerst Android-Build ausführen)"
        exit 2
    }
}

adb shell "mkdir -p $RemoteDir" | Out-Null
foreach ($b in $bins) {
    adb push (Join-Path $BuildDir $b) "$RemoteDir/"
}
adb shell "chmod +x $RemoteDir/test_vulkan_compute $RemoteDir/exynova_npu_probe $RemoteDir/exynova_cli"

$sections = @()
$sections += "=== ExyNova Device Verification ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) ==="
$sections += "`n--- [1/4] test_vulkan_compute ---"
$sections += (adb shell "$RemoteDir/test_vulkan_compute" 2>&1)
$sections += "EXIT_VULKAN=$LASTEXITCODE"

$sections += "`n--- [2/4] exynova_npu_probe ---"
$sections += (adb shell "$RemoteDir/exynova_npu_probe" 2>&1)
$sections += "EXIT_NPU=$LASTEXITCODE"

$sections += "`n--- [3/4] exynova_cli probe / compile / run ---"
$sections += (adb shell "$RemoteDir/exynova_cli probe" 2>&1)
$sections += (adb shell "$RemoteDir/exynova_cli compile $RemoteDir/demo.exyn gpu" 2>&1)
$sections += (adb shell "$RemoteDir/exynova_cli run $RemoteDir/demo.exyn gpu" 2>&1)

$sections += "`n--- [4/4] exynova_cli bench (256x256, 10 iters) ---"
$sections += (adb shell "$RemoteDir/exynova_cli bench --size 256 --iters 10" 2>&1)

$sections | Set-Content -Encoding UTF8 $LogFile
adb shell "$RemoteDir/exynova_cli bench --size 256 --iters 10 --json" | Set-Content -Encoding UTF8 $BenchJson

$sections | ForEach-Object { Write-Output $_ }
Write-Output "`nLogs gespeichert unter: $LogFile & $BenchJson"
