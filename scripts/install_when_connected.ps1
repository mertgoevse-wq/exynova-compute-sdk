<#
.SYNOPSIS
    Installs the built ExyNova Android APK (and optionally pushes local .exyllm models) once a Galaxy A56 is connected via USB ADB.
#>
$ErrorActionPreference = 'Stop'

$Apk = "local_artifacts\ExyNovaHardwareLab-debug.apk"
if (-not (Test-Path $Apk)) {
    Write-Output "APK not found at $Apk — building now..."
    powershell -ExecutionPolicy Bypass -File scripts\build_android_apk.ps1
}

$devs = adb devices | Select-String "\bdevice$"
if (-not $devs) {
    Write-Host "Kein Android-Geraet per USB verbunden. Bitte Galaxy A56 mit USB-Debugging anschliessen und erneut ausfuehren." -ForegroundColor Yellow
    exit 1
}

Write-Output "Installing $Apk onto connected device..."
adb install -r $Apk

$RemoteDir = "/sdcard/Android/data/com.exynova.lab/files"
adb shell mkdir -p $RemoteDir

if (Test-Path "local_artifacts\models") {
    $existing = (adb shell ls $RemoteDir 2>$null) -join "`n"
    Get-ChildItem "local_artifacts\models\*.exyllm" | ForEach-Object {
        if ($existing -notmatch [regex]::Escape($_.Name)) {
            Write-Output "Pushing $($_.Name)..."
            adb push $_.FullName "$RemoteDir/$($_.Name)"
            $tok = "$($_.FullName).tok"
            if (Test-Path $tok) {
                adb push $tok "$RemoteDir/$($_.Name).tok"
            }
        }
    }
}

Write-Output "Launching ExyNova Lab..."
adb shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard"
adb shell am start -W -S -n com.exynova.lab/.MainActivity
