# Run the installed, provisioned debug package. No APK install, model download or root in the app.
param([Parameter(Mandatory)][string]$Serial,[ValidateSet('c','d2','d3','e')][string]$Stage='c',
      [switch]$Base,[ValidateSet(0,512,768)][int]$GpuWidth=0)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$pkg='com.hexanima.npu.sm8735'
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
$dir="/data/user/0/$pkg/files"
adb.exe -s $Serial shell "run-as $pkg test -e files/common_v73/.ready"
$gpu=($GpuWidth -ne 0)
if ($gpu -and ($Stage -ne 'e' -or $Base)) { throw 'App GPU presets require Stage E Turbo' }
$turbo=($Stage -in 'd3','e' -and !$Base)
if ($Stage -eq 'e') {
    if (!(adb.exe -s $Serial shell "dumpsys package $pkg | grep 'versionName=1.0-e'")) { throw 'Install Stage E first' }
    $et='/data/local/tmp/hexanima-sm8735/stage-e'
    adb.exe -s $Serial shell "mkdir -p $et"
    adb.exe -s $Serial push "$PSScriptRoot/watch_gpu.sh" "$PSScriptRoot/watch_npu_rss.sh" "$et/"
}
if ($gpu) { adb.exe -s $Serial shell "run-as $pkg test -e files/gpu_anima/.ready" }
elseif ($turbo) { adb.exe -s $Serial shell "run-as $pkg test -e files/turbo_v5/.ready" }
if (!$gpu -and $Stage -ne 'c') { adb.exe -s $Serial shell "run-as $pkg test -s files/decoder_v73/vae.bin" }
$prev=(adb.exe -s $Serial shell "run-as $pkg ls files") -join ' '
if ((adb.exe -s $Serial shell "pidof $pkg || true")) {
    # Only restart this test activity after a previous run has exited.
    if (adb.exe -s $Serial shell "ps -A -o ARGS | grep '^/system/bin/sh $dir/run-' || true") {
        throw 'A test job is still active'
    }
    adb.exe -s $Serial shell "am force-stop $pkg"
}
$since=(adb.exe -s $Serial shell "date '+%m-%d %H:%M:%S.%3N'").Trim()
$marker=if ($GpuWidth -eq 512){'run-gpu-once'}elseif($GpuWidth -eq 768){'run-hd-once'}elseif ($turbo){'run-turbo-once'}else{'run-once'}
adb.exe -s $Serial shell "run-as $pkg touch files/$marker"
adb.exe -s $Serial shell "am start -W -n $pkg/com.hexanima.npu.StageCActivity"
$end=(Get-Date).AddMinutes(12)
do {
    $ids=adb.exe -s $Serial shell "run-as $pkg ls files"
    $id=@($ids | Where-Object { $_ -match '^run-[0-9]+$' -and !$prev.Contains($_) }) | Select-Object -First 1
    if (!$id) { Start-Sleep -Seconds 1 }
} while (!$id -and (Get-Date) -lt $end.AddMinutes(-11))
if (!$id) { throw 'No new test directory after app start' }
$remote="$dir/$id"
$area=if($Stage -eq 'c'){'stage-c\app-'}else{"stage-d\$Stage-app-"}
if ($Stage -eq 'd3' -and $Base) { $area='stage-d\d3-base-app-' }
if ($Stage -eq 'e') {
    $area=if ($gpu) {"stage-e\gpu-$GpuWidth-app-"} else {'stage-e\npu-app-'}
}
$out=(New-Item -ItemType Directory "$PSScriptRoot\..\..\work\sm8735\$area$id").FullName
"device=$Serial A=$remote output=$out"
$ok=$false
$system=@'
cd @REMOTE@ || exit 1
date
getprop ro.soc.model
getprop ro.product.device
getprop ro.build.version.sdk
getenforce
for p in $(sed -n 's/.*worker=\([0-9]*\) .*backend=.*/\1/p' animad.log) $(sed -n 's/.*pid=\([0-9]*\).*/\1/p' job.log); do
    echo "pid=$p"
    grep -E '^(Name|Uid|VmRSS)' /proc/$p/status
    tr -d '\000' </proc/$p/attr/current; echo
    grep -E 'libQnnHtp.so|libQnnHtpV73Stub.so|libQnnSystem.so|libsdcli.so|libanimad.so|libchainrun.so|libvaerun.so' /proc/$p/maps | awk '{print $NF}' | sort -u
done
exit 0
'@
$system=$system.Replace('@REMOTE@',$remote).Replace([string][char]13,'')
$observer=$null
try {
    if ($Stage -eq 'e') {
        $observerScript=if($gpu){'watch_gpu.sh'}else{'watch_npu_rss.sh'}
        $observer=Start-ThreadJob -ArgumentList $Serial,$et,$observerScript,$id,$out -ScriptBlock {
            param($device,$base,$script,$run,$folder)
            adb.exe -s $device shell "su -c 'sh $base/$script $run'" 2> "$folder/observe.log" |
                Set-Content "$folder/memory.tsv" -Encoding utf8
            if ($LASTEXITCODE) { throw "observer rc=$LASTEXITCODE" }
        }
    }
    while ((Get-Date) -lt $end) {
        $lines=adb.exe -s $Serial shell "logcat -d -v threadtime -T '$since' -s HexAnima:I"
        if ($gpu -and !(Test-Path "$out/start.log") -and ($lines -match "start .*$id ")) {
            $lines | Select-String "start .*$id " | ForEach-Object {$_.Line} | Set-Content "$out/start.log"
        }
        if ($lines -match 'sha256=[0-9a-f]{64}') { $ok=$true; break }
        if ($lines -match 'finish .* rc=[1-9]|E HexAnima.*Stage [CDE]') { break }
        if (!$gpu -and $Stage -ne 'c' -and !(Test-Path "$out/system.log") -and
            (adb.exe -s $Serial shell "su -c 'grep -q ^animad.*pid= $remote/job.log && grep ^sd-cli.*pid= $remote/job.log || true'")) {
            ($system+[char]10) | adb.exe -s $Serial shell "su -c 'sh -s'" | Set-Content "$out/system.log" -Encoding utf8
        }
        Start-Sleep -Seconds 3
    }
} finally {
    if ($gpu) {
        $trace=adb.exe -s $Serial shell "logcat -d -v threadtime -T '$since' -s HexAnima:I"
        if ((Test-Path "$out/start.log") -and !($trace -match "start .*$id ")) {
            $trace=@(Get-Content "$out/start.log") + $trace
        }
        $trace | Set-Content "$out/logcat.log" -Encoding utf8
    } else {
        adb.exe -s $Serial shell "logcat -d -v threadtime -T '$since' | grep -Ei 'HexAnima|animad|QNN|FastRPC|adsprpc|cdsprpc|chainrun|megarun|terun|vaerun' || true" |
            Set-Content "$out/logcat.log" -Encoding utf8
    }
    $names=adb.exe -s $Serial shell "su -c 'ls $remote'"
    foreach ($f in 'job.log','animad.log','sdcli.log','result.png','req','gpu.pid','gpu.exit','args.txt') {
        if ($names -contains $f) { adb.exe -s $Serial pull "$remote/$f" "$out/" }
    }
    if ($gpu -and (Test-Path "$out/gpu.pid")) {
        $gpuPid=[int](Get-Content "$out/gpu.pid")
        adb.exe -s $Serial shell "logcat -d -v threadtime -T '$since' --pid=$gpuPid" | Set-Content "$out/driver.log"
    }
    if ($null -ne $observer) {
        try {
            if (Wait-Job $observer -Timeout 12) { Receive-Job $observer }
            else { Write-Warning 'Memory observer did not finish' }
        } finally { Remove-Job $observer -Force }
    }
    Get-Content "$out/job.log" -Tail 10
}
if (!$ok) { throw "App did not report a successful PNG. See $out" }
$expected=if ($turbo) {1} else {0}
$pattern=if($gpu){"backend=gpu_opencl .*variant=turbo_v5 .* size=$($GpuWidth)x"}else{" turbo=$expected\b"}
if (!(Select-String -Path "$out/job.log" -Pattern $pattern -Quiet)) { throw "Unexpected variant. See $out" }
Write-Output $out
