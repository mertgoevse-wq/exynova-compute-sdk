<#
.SYNOPSIS
    Starts the ExyNova Lab v2 Windows Desktop server and opens it in Edge/Chrome app mode (or default browser).
#>
param(
    [int]$Port = 8765,
    [string]$BindHost = "127.0.0.1",
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ServerScript = Join-Path $RepoRoot "windows\exynova_desktop.py"

if (-not (Test-Path $ServerScript)) {
    throw "Missing server script: $ServerScript"
}

$PythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $PythonCmd) {
    $PythonCmd = Get-Command python3 -ErrorAction SilentlyContinue
}
if (-not $PythonCmd) {
    throw "Python 3 not found in PATH."
}

$Url = "http://${BindHost}:${Port}"
Write-Output "Starting ExyNova Lab v2 Desktop on $Url ..."

$Proc = Start-Process -FilePath $PythonCmd.Source `
    -ArgumentList @("`"$ServerScript`"", "--host", $BindHost, "--port", "$Port") `
    -WorkingDirectory $RepoRoot `
    -PassThru

$Ready = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 200
    try {
        $Resp = Invoke-WebRequest -Uri "$Url/api/status" -UseBasicParsing -TimeoutSec 2
        if ($Resp.StatusCode -eq 200) {
            $Ready = $true
            break
        }
    } catch {
        if ($Proc.HasExited) {
            throw "Desktop server exited prematurely with code $($Proc.ExitCode)."
        }
    }
}

if (-not $Ready) {
    throw "Timed out waiting for $Url/api/status"
}

if (-not $NoBrowser) {
    $EdgeCandidates = @(
        "$env:ProgramFiles(x86)\Microsoft\Edge\Application\msedge.exe",
        "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe"
    )
    $ChromeCandidates = @(
        "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
        "$env:ProgramFiles(x86)\Google\Chrome\Application\chrome.exe"
    )

    $BrowserExe = ($EdgeCandidates + $ChromeCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1)
    if ($BrowserExe) {
        Write-Output "Launching app window via $BrowserExe --app=$Url"
        Start-Process -FilePath $BrowserExe -ArgumentList "--app=$Url" | Out-Null
    } else {
        Write-Output "Opening $Url in default browser..."
        Start-Process $Url | Out-Null
    }
}

Write-Output "ExyNova Lab v2 Desktop running (PID $($Proc.Id)) at $Url"
