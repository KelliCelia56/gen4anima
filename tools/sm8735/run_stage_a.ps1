# PowerShell 7.3+. Requires the existing stage_probes.ps1 -Stage Qnn files.
# No download, install, power policy change outside the QNN process, or model access.
param(
    [Parameter(Mandatory)][string]$Serial,
    [string]$GpuHeaders,
    [switch]$Range64
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$OutputEncoding = [Text.UTF8Encoding]::new($false)
$base = '/data/local/tmp/hexanima-sm8735'
$tempDir = "$base/stage-a"
$work = [IO.Path]::GetFullPath("$PSScriptRoot\..\..\work\sm8735\stage-a")
$null = New-Item -ItemType Directory -Force $work
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
adb.exe -s $Serial shell "test -x $base/sdk/qnn-net-run && test -f $base/src/QNN/QnnInterface.h && mkdir -p $tempDir/src"
$src = @('probe.c','graph.h','matmul.h') | ForEach-Object { "$PSScriptRoot/$_" }
adb.exe -s $Serial push @src "$tempDir/src/"
adb.exe -s $Serial push "$PSScriptRoot/replay_matmul.sh" "$tempDir/"
$build = @'
set -e
cd /data/local/tmp/hexanima-sm8735/stage-a
t=/data/data/com.termux/files/usr
export PATH=$t/bin:$PATH LD_LIBRARY_PATH=$t/lib TMPDIR=$PWD HOME=$PWD
clang -std=gnu11 -O3 -Wall -Wextra -DPROBE_GRAPH -DPROBE_MATMUL -I../src/QNN src/probe.c -ldl -llog -lm -o matmul
'@
if ($GpuHeaders) {
    adb.exe -s $Serial shell "mkdir -p $tempDir/include"
    foreach ($sub in 'CL','vulkan','vk_video') {
        adb.exe -s $Serial push "$GpuHeaders/$sub" "$tempDir/include/"
    }
    adb.exe -s $Serial push "$PSScriptRoot/gpu.c" "$tempDir/src/"
    $build += [char]10 + @'
clang -std=gnu11 -Wall -Wextra -O2 -Iinclude src/gpu.c -ldl -llog -Wl,-z,max-page-size=16384 -o gpu
clang -std=gnu11 -Wall -Wextra -O2 -Iinclude src/gpu.c -ldl -llog -Wl,-z,max-page-size=16384 -DPROBE_JNI -shared -fPIC -o libgpu.so
sha256sum gpu libgpu.so
'@
}
(($build, 'exit 0', '') -join [char]10).Replace([string][char]13,'') |
    adb.exe -s $Serial shell "su -c 'sh -s'"
$mode = if ($Range64) { 'MM_RANGE64=1 ' } else { '' }
$log = Join-Path $work ("bench-" + [guid]::NewGuid().ToString('N') + '.log')
$PSNativeCommandUseErrorActionPreference = $false
adb.exe -s $Serial shell "su -c '$($mode)sh $tempDir/replay_matmul.sh'" | Tee-Object $log
$rc = $LASTEXITCODE
$PSNativeCommandUseErrorActionPreference = $true
$first = Get-Content $log -TotalCount 1
if ($first -notmatch '^results=/data/local/tmp/hexanima-sm8735/stage-a/(results\.[A-Za-z0-9]+)$') {
    throw "Unexpected run path, rc=$rc, see $log"
}
$leaf = $Matches[1]
$out = Join-Path $work $leaf
adb.exe -s $Serial pull "$tempDir/$leaf" "$work/"
Move-Item -LiteralPath $log -Destination "$out/bench.log"
if ($rc) { throw "Device rc=$rc, see $out" }
$ids = Get-Content "$out/w*/create.log","$out/w*/status.log" | Select-String 'pid=(\d+)' |
    ForEach-Object { $_.Matches[0].Groups[1].Value }
$pattern = '\s+(' + ($ids -join '|') + ')\s+\d+\s+\w\s+(matmul|qnn-net-run|HexAnimaProbe)\s*:.*' +
    '(Successfully opened file .*libQnnHtpV73Skel|opened handle .*libQnnHtpV73Skel|graph op=|burst warmup|setPowerConfig rc|verifySkelVersion|mapped=|done exit=)'
adb.exe -s $Serial logcat -d -v threadtime | Select-String $pattern | Set-Content "$out/htp-logcat.log"
$opts = @()
if ($Range64) { $opts += '--range64' }
python "$PSScriptRoot/check_matmul.py" "$out" @opts | Tee-Object "$out/check.log"
if ($GpuHeaders) {
    adb.exe -s $Serial pull "$tempDir/libgpu.so" "$work/"
    adb.exe -s $Serial shell "su -c 'cd $tempDir && ./gpu'" | Tee-Object "$out/gpu-cli.log"
}
Write-Output "Evidence: $out"
