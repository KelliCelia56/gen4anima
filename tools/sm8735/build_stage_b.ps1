# Compile only in the dedicated device directory. Reuses the existing Phase 1 QNN headers.
param([Parameter(Mandatory)][string]$Serial, [switch]$StageC)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$OutputEncoding = [Text.UTF8Encoding]::new($false)
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$b = '/data/local/tmp/hexanima-sm8735/stage-b'
if ($StageC) { $b = '/data/local/tmp/hexanima-sm8735/stage-c' }
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
adb.exe -s $Serial shell "mkdir -p $b/src"
$src = @("$root/chainrun/chainrun.cpp", "$root/phone/animad.cpp", "$root/phone/lora_side.h",
         "$root/hexagon/mega/lora_fold.h", "$root/hexagon/mega/blk_wlayout.h")
$src+=@("$root/chainrun/transport.h","$root/chainrun/neon_boundary.h")
adb.exe -s $Serial push @src "$b/src/"
$cmd = @'
set -e
cd /data/local/tmp/hexanima-sm8735/stage-b
t=/data/data/com.termux/files/usr
export PATH=$t/bin:$PATH LD_LIBRARY_PATH=$t/lib TMPDIR=$PWD HOME=$PWD
clang++ -std=c++17 -O2 -I../src/QNN src/chainrun.cpp -o chainrun -ldl -llog
clang++ -std=c++17 -O3 -march=armv8.2-a+fp16+dotprod -Isrc src/animad.cpp -o animad -llog
sha256sum chainrun animad
if [ "${PWD##*/}" = stage-c ]; then
    mkdir -p bin
    cp chainrun bin/libchainrun.so
    cp animad bin/libanimad.so
    cp -L "$t/lib/libc++_shared.so" bin/
    for name in libQnnHtp.so libQnnSystem.so libQnnHtpV73Stub.so libQnnHtpV73Skel.so; do
        cp "../sdk/$name" bin/
    done
    llvm-readelf -d chainrun animad | grep NEEDED
fi
exit 0
'@
$cmd = $cmd.Replace('/data/local/tmp/hexanima-sm8735/stage-b', $b)
($cmd + [char]10).Replace([string][char]13,'') | adb.exe -s $Serial shell "su -c 'sh -s'"
