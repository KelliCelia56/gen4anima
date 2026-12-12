# Device-only native build. The original C pack and binaries are read-only.
param([Parameter(Mandatory)][string]$Serial, [switch]$D1)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$OutputEncoding=[Text.UTF8Encoding]::new($false)
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$d='/data/local/tmp/hexanima-sm8735/stage-d'
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
adb.exe -s $Serial shell "mkdir -p $d/src $d/bin && chmod 700 $d"
$files=@("$root/chainrun/chainrun.cpp","$root/chainrun/vaerun.cpp","$root/phone/animad.cpp",
         "$root/phone/lora_side.h","$root/hexagon/mega/lora_fold.h","$root/hexagon/mega/blk_wlayout.h")
$files+=@("$root/chainrun/transport.h","$root/chainrun/neon_boundary.h")
adb.exe -s $Serial push @files "$d/src/"
adb.exe -s $Serial push "$root/phone/anima.sh" "$root/phone/anima_v73.sh" "$d/"
$cmd=@'
set -eu
cd /data/local/tmp/hexanima-sm8735/stage-d
t=/data/data/com.termux/files/usr
export PREFIX=$t PATH=$t/bin:$PATH LD_LIBRARY_PATH=$t/lib TMPDIR=$PWD HOME=$PWD
compile() {
  clang++ -std=c++17 -O3 -march=armv8.2-a+fp16+dotprod -Isrc -I../src/QNN "src/$1.cpp" -o "bin/lib$1.so" -ldl -llog
}
compile animad
compile vaerun
if [ @D1@ = 1 ]; then cp ../stage-c/bin/libchainrun.so bin/; else compile chainrun; fi
sha256sum bin/*.so
exit 0
'@
$cmd=$cmd.Replace('@D1@',[string][int]$D1.IsPresent)
($cmd+[char]10).Replace([string][char]13,'') | adb.exe -s $Serial shell "su -c 'sh -s'"
