# Create the local runtime pack manifest. -Deploy uploads the runtime pack to the CLI test directory.
param([Parameter(Mandatory)][string]$Models, [string]$Serial, [switch]$Deploy)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$c="$root/work/sm8735/stage-c"
$base='/data/local/tmp/hexanima-sm8735/stage-c'
if ($Deploy) {
    if (!$Serial -or (adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
    adb.exe -s $Serial shell "mkdir -p $base/pack"
}
$file="$Models/anima-base-v1.0.safetensors"
if ((Get-Item $file).Length -ne 4182218328) { throw 'Expected original Anima Base v1.0' }
$reader=[IO.BinaryReader]::new([IO.File]::OpenRead($file))
try {
    $header=$reader.ReadUInt64()
    if ($header -ne 80464) { throw 'Unexpected Anima header' }
    $reader.BaseStream.Position=0
    [IO.File]::WriteAllBytes("$c/anima.hdr",$reader.ReadBytes(8+$header))
} finally { $reader.Dispose() }
if (!(Test-Path "$c/small.bin")) {
    python "$root/phone/extract_small.py" $file "$c/small.bin" > "$c/extract.log"
}
$files=@("$c/anima.hdr","$c/small.bin","$Models/taew2_1.safetensors","$Models/qwen_3_06b_base.safetensors")
foreach ($i in 0..27) { $files+="$c/blocks/blk$i.bin" }
$sum=[int64]0
$hashes=foreach ($path in $files) {
    $f=Get-Item -LiteralPath $path
    $sum+=$f.Length
    $hash=(Get-FileHash -Algorithm SHA256 -LiteralPath $f.FullName).Hash.ToLowerInvariant()
    "$hash  $($f.Name)"
}
if ($sum -gt 5400000000 -or ($hashes | ForEach-Object { $_.Substring(0,64) } | Sort-Object -Unique).Count -ne 32) { throw 'Unexpected pack contents' }
[IO.File]::WriteAllText("$c/pack.sha256", ($hashes -join "`n") + "`n", [Text.Encoding]::ASCII)
"runtime bytes=$sum"
if ($Deploy) {
    foreach ($path in $files) { adb.exe -s $Serial push $path "$base/pack/" }
    adb.exe -s $Serial push "$c/pack.sha256" "$base/"
    adb.exe -s $Serial shell "cd $base/pack && sha256sum -c ../pack.sha256"
}
