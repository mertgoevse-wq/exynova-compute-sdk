<#
.SYNOPSIS
    Builds, packages, aligns, and signs the ExyNova Hardware Lab Android APK (arm64-v8a).
#>
$ErrorActionPreference = 'Stop'

$SdkRoot    = "C:\Users\Win11 Pro\Android\Sdk"
$BuildTools = "$SdkRoot\build-tools\36.0.0"
$Platform   = "$SdkRoot\platforms\android-36\android.jar"
$Ndk        = "$SdkRoot\ndk\27.2.12479018"

$Aapt2     = "$BuildTools\aapt2.exe"
$D8        = "$BuildTools\d8.bat"
$ZipAlign  = "$BuildTools\zipalign.exe"
$ApkSigner = "$BuildTools\apksigner.bat"

Write-Output "=== [1/5] Build Android ARM64 Native Targets (including libexynova_jni.so) ==="
if (-not (Test-Path "build-android\build.ninja")) {
    cmake -S . -B build-android -G Ninja `
      -DCMAKE_TOOLCHAIN_FILE="$Ndk/build/cmake/android.toolchain.cmake" `
      -DANDROID_ABI=arm64-v8a `
      -DANDROID_PLATFORM=android-34 `
      -DANDROID_STL=c++_static `
      -DCMAKE_BUILD_TYPE=Release `
      -DEXYNOVA_BUILD_HOST_TOOLS=OFF `
      -DEXYNOVA_BUILD_ANDROID=ON
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }
}
cmake --build build-android -j 4
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

$JniSo = "build-android\libexynova_jni.so"
if (-not (Test-Path $JniSo)) { throw "Missing $JniSo" }

Write-Output "`n=== [2/5] Compile Resources & Link Manifest with aapt2 ==="
$Stage = "build-android\apk_stage"
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
New-Item -ItemType Directory -Force -Path "$Stage\gen", "$Stage\res_flat", "$Stage\classes", "$Stage\dex", "$Stage\apk\lib\arm64-v8a" | Out-Null

if (Test-Path "android\res") {
    & $Aapt2 compile --dir "android\res" -o "$Stage\res.zip"
    if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed" }
    & $Aapt2 link --proto-format -o "$Stage\base_proto.apk" `
        --manifest "android\AndroidManifest.xml" `
        -R "$Stage\res.zip" `
        -I $Platform `
        --java "$Stage\gen" `
        --min-sdk-version 34 `
        --target-sdk-version 35 `
        --auto-add-overlay
} else {
    & $Aapt2 link --proto-format -o "$Stage\base_proto.apk" `
        --manifest "android\AndroidManifest.xml" `
        -I $Platform `
        --java "$Stage\gen" `
        --min-sdk-version 34 `
        --target-sdk-version 35 `
        --auto-add-overlay
}
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed" }

# Convert proto APK -> standard binary APK via aapt2 convert
& $Aapt2 convert --output-format binary -o "$Stage\unaligned.apk" "$Stage\base_proto.apk"
if ($LASTEXITCODE -ne 0) { throw "aapt2 convert failed" }

Write-Output "`n=== [3/5] Compile Java Sources & Dex with d8 ==="
$JavaFiles = Get-ChildItem -Recurse -Path "android\src" -Filter "*.java" | Select-Object -ExpandProperty FullName
$GenFiles  = Get-ChildItem -Recurse -Path "$Stage\gen" -Filter "*.java" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName
$AllJava   = @($JavaFiles) + @($GenFiles)
& javac --release 17 -cp $Platform -d "$Stage\classes" @AllJava
if ($LASTEXITCODE -ne 0) { throw "javac failed" }

$ClassFiles = Get-ChildItem -Recurse -Path "$Stage\classes" -Filter "*.class" | Select-Object -ExpandProperty FullName
& $D8 --min-api 34 --lib $Platform --output "$Stage\dex" @ClassFiles
if ($LASTEXITCODE -ne 0) { throw "d8 failed" }

Write-Output "`n=== [4/5] Package classes.dex & libexynova_jni.so (STORE / uncompressed for extractNativeLibs=false) ==="
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
Copy-Item $JniSo "$Stage\apk\lib\arm64-v8a\libexynova_jni.so"
Copy-Item "$Stage\dex\classes.dex" "$Stage\apk\classes.dex"

$zip = [System.IO.Compression.ZipFile]::Open("$Stage\unaligned.apk", [System.IO.Compression.ZipArchiveMode]::Update)
try {
    foreach ($pair in @(
        @{ Entry = "classes.dex"; Path = "$Stage\apk\classes.dex"; Level = [System.IO.Compression.CompressionLevel]::Optimal },
        @{ Entry = "lib/arm64-v8a/libexynova_jni.so"; Path = "$Stage\apk\lib\arm64-v8a\libexynova_jni.so"; Level = [System.IO.Compression.CompressionLevel]::NoCompression }
    )) {
        $existing = $zip.GetEntry($pair.Entry)
        if ($existing) { $existing.Delete() }
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $pair.Path, $pair.Entry, $pair.Level) | Out-Null
    }
} finally {
    $zip.Dispose()
}

Write-Output "`n=== [5/5] Align (16KB page-aligned .so) & Sign Debug APK ==="
$AlignedApk = "$Stage\aligned.apk"
$FinalApk   = "local_artifacts\ExyNovaHardwareLab-debug.apk"
New-Item -ItemType Directory -Force -Path "local_artifacts" | Out-Null

& $ZipAlign -f -P 16 4 "$Stage\unaligned.apk" $AlignedApk

$Keystore = "local_artifacts\debug.keystore"
if (-not (Test-Path $Keystore)) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    cmd /c "keytool -genkeypair -keystore `"$Keystore`" -storepass android -alias androiddebugkey -keypass android -keyalg RSA -keysize 2048 -validity 10000 -dname `"CN=ExyNova Debug,O=ExyNova,C=DE`" >nul 2>&1"
    $ErrorActionPreference = $prevEap
    if ($LASTEXITCODE -ne 0) { throw "keytool failed with exit code $LASTEXITCODE" }
}

& $ApkSigner sign --ks $Keystore --ks-pass pass:android --ks-key-alias androiddebugkey --key-pass pass:android `
    --out $FinalApk $AlignedApk

& $ApkSigner verify --print-certs $FinalApk
Get-Item $FinalApk | Select-Object Name, Length
