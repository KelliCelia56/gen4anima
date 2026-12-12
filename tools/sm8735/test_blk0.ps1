# PowerShell 7.3+. Only stage one graph and the four inputs, never the CPU reference or checkpoints.
param(
    [Parameter(Mandatory)][string]$Serial,
    [Parameter(Mandatory)][string]$Run,
    [string]$Samples = "$PSScriptRoot\..\..\work\sm8735\stage-b\samples",
    [switch]$Turbo
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
$base = '/data/local/tmp/hexanima-sm8735/stage-b'
$bin = "$base/chainrun"
if ($Turbo) {
    $base = '/data/local/tmp/hexanima-sm8735/stage-d'
    $bin = "$base/bin/libchainrun.so"
}
$test = 'test.' + [guid]::NewGuid().ToString('N').Substring(0,10)
$d = "$base/$test"
$local = Join-Path $Run $test
$null = New-Item -ItemType Directory $local
if (!(Test-Path "$Run/blk0.bin" -PathType Leaf)) { throw 'Missing blk0.bin' }
adb.exe -s $Serial shell "test -x $bin && mkdir $d"
adb.exe -s $Serial push "$Run/blk0.bin" "$PSScriptRoot/run_blk0.sh" "$d/"
foreach ($s in 'cal0','cal1','cal2','cal3','hold0') {
    adb.exe -s $Serial shell "mkdir $d/$s"
    $files = @('x','emb','lora','ctx') | ForEach-Object { "$Samples/$s/$_.raw" }
    adb.exe -s $Serial push @files "$d/$s/"
}
$PSNativeCommandUseErrorActionPreference = $false
adb.exe -s $Serial shell "su -c 'cd $d && sh run_blk0.sh'" 2>&1 | Tee-Object "$local/shell.log"
$rc = $LASTEXITCODE
$PSNativeCommandUseErrorActionPreference = $true
"device=$d rc=$rc" | Tee-Object "$local/device.log"
adb.exe -s $Serial pull "$d/status.log" "$local/"
$ids = Get-Content "$local/status.log" | Select-String 'pid=(\d+)' | ForEach-Object { $_.Matches[0].Groups[1].Value }
$filter = '\s+(' + ($ids -join '|') + ')\s+\d+\s+\w\s+.*(chainrun|QnnHtp|cdsprpc|fastrpc|adsprpc)'
adb.exe -s $Serial logcat -d -v threadtime | Select-String $filter | Set-Content "$local/logcat.log"
foreach ($name in 'binaries.sha256','main.log','main.in') {
    adb.exe -s $Serial pull "$d/$name" "$local/"
}
if ($rc) { throw "Device rc=$rc. See $local" }
foreach ($name in 'reload.log','reload.in','outputs','hashes.sha256') {
    adb.exe -s $Serial pull "$d/$name" "$local/"
}
python "$PSScriptRoot/check_blk0.py" "$Samples" --outputs "$local/outputs" --timing | Tee-Object "$local/delta.log"
if ($LASTEXITCODE) { throw "blk0 failed rc=$LASTEXITCODE" }
Write-Output "Evidence: $local"
