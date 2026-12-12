# Stage the OpenCL CLI alongside byte-identical Stage D code. Build/sign separately.
param([Parameter(Mandatory)][string]$Serial)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
$work="$PSScriptRoot\..\..\work\sm8735"
$original="$work\stage-d\d3\HexAnima-SM8735.apk"
if ((Get-FileHash $original).Hash -ne '5daa20e0fe60827f3d4f7acb16e00bf624c99fc7fa5c08ee05e3222bf6fa1b77') {
    throw 'Expected the verified Stage D APK'
}
$dest="$work\stage-e\jnilibs\lib\arm64-v8a"
$null=New-Item -ItemType Directory -Force $dest
$zip=[IO.Compression.ZipFile]::OpenRead($original)
try {
    $entries=@($zip.Entries | Where-Object { $_.FullName -cmatch '^lib/arm64-v8a/[A-Za-z0-9_+.-]+\.so$' })
    if ($entries.Count -ne 9) { throw 'Stage D native library count' }
    foreach($entry in $entries) {
        $target=Join-Path $dest $entry.Name
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$target,$true)
        $stream=$entry.Open()
        try { $hash=(Get-FileHash -InputStream $stream).Hash } finally { $stream.Dispose() }
        if ((Get-FileHash $target).Hash -ne $hash) { throw $target }
        "Stage D identical $($entry.Name) $hash"
    }
} finally { $zip.Dispose() }
$bin='/data/local/tmp/hexanima-sm8735/stage-e/opencl'
$runtime=(adb.exe -s $Serial shell "sha256sum $bin/libc++_shared.so").Split(' ')[0]
if ((Get-FileHash "$dest/libc++_shared.so").Hash -ne $runtime) { throw 'C++ runtime mismatch' }
$gpu=(adb.exe -s $Serial shell "sha256sum $bin/libsdcli_gpu.so").Split(' ')[0]
adb.exe -s $Serial pull "$bin/libsdcli_gpu.so" "$dest/"
if ((Get-FileHash "$dest/libsdcli_gpu.so").Hash -ne $gpu) { throw 'GPU CLI transfer mismatch' }
"OpenCL libsdcli_gpu.so $gpu"
