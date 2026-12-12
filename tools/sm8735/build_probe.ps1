# Build only. Native binaries from probe.c must already exist under work/sm8735.
param(
    [Parameter(Mandatory)][string]$Qairt,
    [string]$Jdk = $env:JAVA_HOME,
    [string]$Android = "$env:LOCALAPPDATA\Android\Sdk",
    [string]$Platform = 'android-36',
    [string]$BuildTools = '36.0.0',
    [switch]$Gpu
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:JAVA_HOME = $Jdk
$bt = "$Android\build-tools\$BuildTools"
$jar = "$Android\platforms\$Platform\android.jar"
$work = (Resolve-Path "$PSScriptRoot\..\..\work\sm8735").Path
$out = Join-Path $work 'apk'
$apk = "$work\sm8735-probe.apk"
$key = "$work\probe.keystore"
if ($Gpu) {
    $out = "$work\stage-a\apk"
    $apk = "$work\stage-a\sm8735-stage-a.apk"
}
$null = New-Item -ItemType Directory -Force "$out\classes"
& "$bt\aapt2.exe" link -I $jar --manifest "$PSScriptRoot\AndroidManifest.xml" -o "$out\unsigned.apk"
& "$Jdk\bin\javac.exe" --release 11 -encoding UTF-8 -classpath $jar -d "$out\classes" "$PSScriptRoot\Main.java"
& "$bt\d8.bat" --lib $jar --min-api 29 --output $out "$out\classes\com\hexanima\npu\sm8735\probe\Main.class"
$libs = @(
    "$work\libprobe.so", "$work\libprobecli.so",
    "$Qairt\lib\aarch64-android\libQnnHtp.so", "$Qairt\lib\aarch64-android\libQnnSystem.so",
    "$Qairt\lib\aarch64-android\libQnnHtpV73Stub.so", "$Qairt\lib\hexagon-v73\unsigned\libQnnHtpV73Skel.so"
)
if ($Gpu) { $libs += "$work\stage-a\libgpu.so" }
$zip = [IO.Compression.ZipFile]::Open("$out\unsigned.apk", 'Update')
try {
    $null = [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, "$out\classes.dex", 'classes.dex')
    foreach ($file in $libs) {
        $entry = 'lib/arm64-v8a/' + [IO.Path]::GetFileName($file)
        $null = [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $file, $entry)
    }
} finally { $zip.Dispose() }
if (!(Test-Path $key)) {
    & "$Jdk\bin\keytool.exe" -genkeypair -keystore $key -storepass:env HEXANIMA_SIGN_PASS -keypass:env HEXANIMA_SIGN_PASS -alias probe -keyalg RSA -keysize 2048 -validity 3650 -dname CN=HexAnimaProbe
}
& "$bt\zipalign.exe" -f 4 "$out\unsigned.apk" "$out\aligned.apk"
& "$bt\apksigner.bat" sign --ks $key --ks-pass env:HEXANIMA_SIGN_PASS --out $apk "$out\aligned.apk"
& "$bt\apksigner.bat" verify --verbose $apk
$zip = [IO.Compression.ZipFile]::OpenRead($apk)
try {
    $names = $zip.Entries.FullName
    $native = @($names | Where-Object { $_ -like '*.so' })
    if (($names -match '\\') -or ($native -cnotmatch '^lib/arm64-v8a/[^/]+\.so$') -or $native.Count -ne $libs.Count) {
        throw "Invalid APK entries $native"
    }
    foreach ($file in $libs) {
        $entry = 'lib/arm64-v8a/' + [IO.Path]::GetFileName($file)
        if ($native -cnotcontains $entry) { throw "Missing $entry" }
        $entry
    }
} finally { $zip.Dispose() }
Get-FileHash -Algorithm SHA256 -LiteralPath $apk | Format-List
