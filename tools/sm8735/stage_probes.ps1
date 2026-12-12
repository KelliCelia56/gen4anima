# PowerShell 7.3+. Build native ARM64 probes with the existing on-device Termux clang.
# No APK installation. No device writes outside /data/local/tmp/hexanima-sm8735.
param(
    [Parameter(Mandatory)][string]$Serial,
    [Parameter(Mandatory)][string]$SdkDir,
    [ValidateSet('Qnn','Hmx')][string]$Stage = 'Qnn'
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$OutputEncoding = [Text.UTF8Encoding]::new($false)
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$work = "$root\work\sm8735"
$null = New-Item -ItemType Directory -Force $work
$tmp = '/data/local/tmp/hexanima-sm8735'
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx' -or
    (adb.exe -s $Serial shell getprop ro.soc.model).Trim() -ne 'SM8735') {
    throw 'Expected the onyx SM8735 test phone'
}
if ($Stage -eq 'Qnn') {
    $q = "$SdkDir\qairt\2.51.0.260929"
    adb.exe -s $Serial shell "mkdir -p $tmp/src $tmp/sdk"
    adb.exe -s $Serial push "$PSScriptRoot/probe.c" "$PSScriptRoot/graph.h" "$tmp/src/"
    adb.exe -s $Serial push "$q/include/QNN" "$tmp/src/"
    $files = @(
        "$q/lib/aarch64-android/libQnnHtp.so", "$q/lib/aarch64-android/libQnnSystem.so",
        "$q/lib/aarch64-android/libQnnHtpV73Stub.so", "$q/lib/aarch64-android/libQnnHtpPrepare.so",
        "$q/lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so", "$q/bin/aarch64-android/qnn-net-run"
    )
    adb.exe -s $Serial push @files "$tmp/sdk/"
    $build = @'
chmod 755 sdk/qnn-net-run
clang -std=gnu11 -Wall -Wextra -O2 -Isrc/QNN src/probe.c -ldl -llog -Wl,-z,max-page-size=16384 -o libprobecli.so
clang -std=gnu11 -Wall -Wextra -O2 -Isrc/QNN src/probe.c -ldl -llog -Wl,-z,max-page-size=16384 -fPIC -shared -DPROBE_JNI -o libprobe.so
clang -std=gnu11 -O2 -Wall -Wextra -DPROBE_GRAPH -Isrc/QNN src/probe.c -ldl -llog -o graph
sha256sum sdk/libQnn*.so
'@
} else {
    $mega = "$root\hexagon\mega"
    $hf = "$work\hfcheck"
    $files = @(
        "$mega/out/mega.h", "$mega/out/mega_stub.c", "$mega/out_hyb/libmega_skel.so",
        "$mega/mega_test.c", "$mega/bench_main.c", "$mega/ktest_main.c",
        "$hf/hfcheck.h", "$hf/hfcheck_stub.c", "$hf/libhfcheck_skel.so", "$PSScriptRoot/hfcheck_main.c"
    )
    adb.exe -s $Serial shell "mkdir -p $tmp/hmx"
    adb.exe -s $Serial push "$SdkDir/Hexagon_SDK/6.7.0.0/incs" "$tmp/hmx/"
    adb.exe -s $Serial push @files "$tmp/hmx/"
    $build = @'
cd hmx
for prog in mega_test bench_main ktest_main; do
    clang -O2 -Iincs -Iincs/stddef -I. "$prog.c" mega_stub.c -L/vendor/lib64 -lcdsprpc -o "$prog"
done
clang -Wall -O2 -Iincs -Iincs/stddef -I. hfcheck_main.c hfcheck_stub.c -L/vendor/lib64 -lcdsprpc -o hfcheck
sha256sum libmega_skel.so libhfcheck_skel.so
'@
}
$setup = @'
set -e
cd /data/local/tmp/hexanima-sm8735
t=/data/data/com.termux/files/usr
export PATH=$t/bin:$PATH LD_LIBRARY_PATH=$t/lib TMPDIR=$PWD HOME=$PWD
'@
(($setup, $build, 'exit 0', '') -join [char]10).Replace([string][char]13, '') |
    adb.exe -s $Serial shell "su -c 'sh -s'"
if ($Stage -eq 'Qnn') {
    adb.exe -s $Serial pull "$tmp/libprobecli.so" "$work/"
    adb.exe -s $Serial pull "$tmp/libprobe.so" "$work/"
}
