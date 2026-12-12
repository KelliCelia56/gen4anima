# Compile from the local Termux installation in an isolated ADB scratch tree.
param([Parameter(Mandatory)][string]$Serial,[string[]]$Targets=@('terun','animad','kup'))
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$OutputEncoding=[Text.UTF8Encoding]::new($false)
$repo=(Resolve-Path "$PSScriptRoot/../..").Path
$g='/data/local/tmp/hexanima-sm8735/stage-g'
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') {throw 'Expected onyx'}
adb.exe -s $Serial shell "mkdir -p $g/src $g/bin && chmod 700 $g"
$files=@('chainrun/terun.cpp','chainrun/u16_io.h','chainrun/q8_encoder.h','chainrun/neon_boundary.h','chainrun/transport.h',
         'flux3/runner/kup.cpp','phone/animad.cpp','phone/lora_side.h','hexagon/mega/blk_wlayout.h',
         'hexagon/mega/lora_fold.h')|ForEach-Object {Join-Path $repo $_}
adb.exe -s $Serial push @files "$g/src/"
foreach ($target in $Targets) {
    if ($target -notin @('terun','animad','kup')) { throw 'Unknown target' }
    $body=@'
set -eu
cd /data/local/tmp/hexanima-sm8735/stage-g
t=/data/data/com.termux/files/usr
export PREFIX=$t PATH=$t/bin:$PATH LD_LIBRARY_PATH=$t/lib TMPDIR=$PWD HOME=$PWD
arch=armv8.2-a+fp16+dotprod
if [ @T@ = terun ]; then arch=armv8.2-a+fp16+dotprod+i8mm; fi
clang++ -std=c++17 -O3 -march=$arch -Isrc -I../src/QNN src/@T@.cpp -o bin/lib@T@.so -ldl -llog
sha256sum bin/lib@T@.so
exit 0
'@
    ($body.Replace('@T@',$target)+[char]10).Replace([string][char]13,'') | adb.exe -s $Serial shell "su -c 'sh -s'"
    $local="$repo/work/sm8735/stage-g/native"
    $null=New-Item -Force -ItemType Directory -Path $local
    adb.exe -s $Serial pull "$g/bin/lib$target.so" "$local/lib$target.so"
}
