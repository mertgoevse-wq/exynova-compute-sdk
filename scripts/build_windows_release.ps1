<#
.SYNOPSIS
    Stages the ExyNova Windows portable release bundle, builds ZIP + SHA256SUMS.txt,
    and compiles the Inno Setup 6 installer if iscc.exe is available.
#>
[CmdletBinding()]
param(
    [string]$Version = "1.0.0",
    [string]$OutputRoot = "",
    [switch]$SkipZip,
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    $OutputRoot = Join-Path $RepoRoot "local_artifacts\releases\windows"
}

$PortableDir = Join-Path $OutputRoot "ExyNova-Windows-Portable"
$ZipPath = Join-Path $OutputRoot "ExyNova-Windows-Portable.zip"
$SumsPath = Join-Path $OutputRoot "SHA256SUMS.txt"
$IssPath = Join-Path $RepoRoot "installer\windows\exynova.iss"

if (-not (Test-Path $IssPath)) {
    throw "Missing Inno Setup script: $IssPath"
}

function Copy-TreeClean {
    param(
        [Parameter(Mandatory = $true)][string]$SourceDir,
        [Parameter(Mandatory = $true)][string]$DestDir
    )
    if (-not (Test-Path $SourceDir)) {
        throw "Required source directory missing: $SourceDir"
    }
    New-Item -ItemType Directory -Path $DestDir -Force | Out-Null
    $Items = Get-ChildItem -Path $SourceDir -Recurse -Force
    foreach ($Item in $Items) {
        if ($Item.FullName -match "__pycache__" -or $Item.Extension -eq ".pyc") {
            continue
        }
        $RelPath = $Item.FullName.Substring($SourceDir.Length).TrimStart("\", "/")
        $TargetPath = Join-Path $DestDir $RelPath
        if ($Item.PSIsContainer) {
            New-Item -ItemType Directory -Path $TargetPath -Force | Out-Null
        } else {
            $ParentDir = Split-Path -Parent $TargetPath
            if (-not (Test-Path $ParentDir)) {
                New-Item -ItemType Directory -Path $ParentDir -Force | Out-Null
            }
            Copy-Item -Path $Item.FullName -Destination $TargetPath -Force
        }
    }
}

Write-Output "Staging ExyNova Windows Portable bundle in $PortableDir ..."
if (Test-Path $PortableDir) {
    Remove-Item -Path $PortableDir -Recurse -Force
}
New-Item -ItemType Directory -Path $PortableDir -Force | Out-Null

# Top-level docs & license
foreach ($RootFile in @("LICENSE", "README.md")) {
    $Src = Join-Path $RepoRoot $RootFile
    if (-not (Test-Path $Src)) {
        throw "Required root file missing: $Src"
    }
    Copy-Item -Path $Src -Destination (Join-Path $PortableDir $RootFile) -Force
}

# Native CLI binary
$BinOutDir = Join-Path $PortableDir "bin"
New-Item -ItemType Directory -Path $BinOutDir -Force | Out-Null
$CliExeCandidates = @(
    (Join-Path $RepoRoot "build-host\Release\exynova_cli.exe"),
    (Join-Path $RepoRoot "build-host\exynova_cli.exe")
)
$CliExe = $CliExeCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($CliExe) {
    Copy-Item -Path $CliExe -Destination (Join-Path $BinOutDir "exynova_cli.exe") -Force
} else {
    Write-Warning "exynova_cli.exe not found in build-host; staging Python CLI wrapper only."
}

# Desktop & CLI & Subsystems
$WinDest = Join-Path $PortableDir "windows"
New-Item -ItemType Directory -Path $WinDest -Force | Out-Null
Copy-Item -Path (Join-Path $RepoRoot "windows\exynova_desktop.py") -Destination (Join-Path $WinDest "exynova_desktop.py") -Force
Copy-TreeClean -SourceDir (Join-Path $RepoRoot "windows\controllers") -DestDir (Join-Path $WinDest "controllers")
Copy-TreeClean -SourceDir (Join-Path $RepoRoot "windows\static") -DestDir (Join-Path $WinDest "static")

Copy-TreeClean -SourceDir (Join-Path $RepoRoot "apps\cli") -DestDir (Join-Path $PortableDir "apps\cli")
Copy-TreeClean -SourceDir (Join-Path $RepoRoot "apps\studio_web") -DestDir (Join-Path $PortableDir "apps\studio_web")
Copy-TreeClean -SourceDir (Join-Path $RepoRoot "apps\node_bridge") -DestDir (Join-Path $PortableDir "apps\node_bridge")

foreach ($PkgDir in @("compiler", "contracts", "extensions", "harness", "integrations")) {
    Copy-TreeClean -SourceDir (Join-Path $RepoRoot $PkgDir) -DestDir (Join-Path $PortableDir $PkgDir)
}

Copy-TreeClean -SourceDir (Join-Path $RepoRoot "tools\music") -DestDir (Join-Path $PortableDir "tools\music")

$ScriptsDest = Join-Path $PortableDir "scripts"
New-Item -ItemType Directory -Path $ScriptsDest -Force | Out-Null
foreach ($ScriptFile in @("exynova.cmd", "start_desktop_lab.ps1")) {
    $SrcScript = Join-Path $RepoRoot ("scripts\" + $ScriptFile)
    if (Test-Path $SrcScript) {
        Copy-Item -Path $SrcScript -Destination (Join-Path $ScriptsDest $ScriptFile) -Force
    }
}

$StagedFiles = Get-ChildItem -Path $PortableDir -Recurse -File
$ManifestObj = [ordered]@{
    name = "ExyNova"
    version = $Version
    platform = "windows-x64"
    license = "Apache-2.0"
    generated_utc = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    has_native_cli_exe = [bool]$CliExe
    file_count = $StagedFiles.Count
}
$ManifestJson = $ManifestObj | ConvertTo-Json -Depth 4
$ManifestPath = Join-Path $PortableDir "RELEASE_MANIFEST.json"
[System.IO.File]::WriteAllText($ManifestPath, $ManifestJson, [System.Text.UTF8Encoding]::new($false))

$HashTargets = New-Object System.Collections.Generic.List[string]
if (-not $SkipZip) {
    if (Test-Path $ZipPath) {
        Remove-Item -Path $ZipPath -Force
    }
    Compress-Archive -Path (Join-Path $PortableDir "*") -DestinationPath $ZipPath -CompressionLevel Optimal -Force
    $HashTargets.Add($ZipPath)
    Write-Output "Created portable archive: $ZipPath"
}

$InstallerCompiled = $false
if (-not $SkipInstaller) {
    $IsccCmd = Get-Command iscc.exe -ErrorAction SilentlyContinue
    $IsccPath = $null
    if ($IsccCmd) {
        $IsccPath = $IsccCmd.Source
    } else {
        $IsccCandidates = @(
            "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
            "${env:ProgramFiles}\Inno Setup 6\ISCC.exe"
        )
        $IsccPath = $IsccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    }

    if ($IsccPath) {
        Write-Output "Compiling Inno Setup installer with $IsccPath ..."
        & $IsccPath "/DMyAppVersion=$Version" "/DSourceRoot=$RepoRoot" "/DBinDir=$BinOutDir" "/O$OutputRoot" $IssPath
        if ($LASTEXITCODE -ne 0) {
            throw "Inno Setup compiler failed with exit code $LASTEXITCODE"
        }
        $SetupExe = Join-Path $OutputRoot ("ExyNova-Setup-$Version-win64.exe")
        if (Test-Path $SetupExe) {
            $HashTargets.Add($SetupExe)
        }
        $InstallerCompiled = $true
    } else {
        Write-Output "Inno Setup iscc.exe not installed; staged portable bundle + .iss verified"
    }
}

$SumLines = New-Object System.Collections.Generic.List[string]
foreach ($Target in $HashTargets) {
    if (Test-Path $Target) {
        $Hash = (Get-FileHash -Path $Target -Algorithm SHA256).Hash.ToLowerInvariant()
        $Name = Split-Path -Leaf $Target
        $SumLines.Add("$Hash  $Name")
    }
}
if (Test-Path (Join-Path $BinOutDir "exynova_cli.exe")) {
    $CliHash = (Get-FileHash -Path (Join-Path $BinOutDir "exynova_cli.exe") -Algorithm SHA256).Hash.ToLowerInvariant()
    $SumLines.Add("$CliHash  ExyNova-Windows-Portable/bin/exynova_cli.exe")
}
[System.IO.File]::WriteAllLines($SumsPath, $SumLines, [System.Text.UTF8Encoding]::new($false))
Write-Output "Wrote checksums: $SumsPath"
