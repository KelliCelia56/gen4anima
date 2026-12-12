param([Parameter(Mandatory)][string]$Serial,
      [ValidateSet('vulkan','opencl')][string]$Driver='opencl',
      [ValidateSet(512,768)][int]$Width=512, [switch]$OfflineReference,
      [ValidateSet('default','flash','regular')][string]$HdAttention='default')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$OutputEncoding=[Text.UTF8Encoding]::new($false)
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
$base='/data/local/tmp/hexanima-sm8735/stage-e'
$id="gpu-$Driver-$Width-"+[guid]::NewGuid().ToString('N').Substring(0,8)
if ($OfflineReference) { $id=$id.Replace("gpu-$Driver-","gpu-fused-") }
$out=(New-Item -ItemType Directory "$PSScriptRoot\..\..\work\sm8735\stage-e\$id").FullName
"Serial=$Serial A=$base/$id output=$out"
$launch="$PSScriptRoot/../../phone/anima_gpu.sh"
if ($HdAttention -ne 'default') {
    if ($Width -ne 768 -or $Driver -ne 'opencl' -or $OfflineReference) { throw 'Only for HD OpenCL Turbo A/B' }
    # Override one option on a CLI-only copy. Never modify the packaged script.
    $source=Get-Content $launch -Raw
    $pattern='then flash=on(,diffusion=off)?;'
    if ([regex]::Matches($source,$pattern).Count -ne 1) { throw 'Unexpected GPU launcher' }
    $setting=if($HdAttention -eq 'flash'){'on'}else{'on,diffusion=off'}
    $launch="$out/anima_gpu.sh"
    [IO.File]::WriteAllText($launch,($source -replace $pattern,"then flash=$setting;").Replace([string][char]13,''),[Text.UTF8Encoding]::new($false))
}
adb.exe -s $Serial push "$PSScriptRoot/watch_gpu.sh" $launch "$PSScriptRoot/../../phone/anima.sh" "$base/"
$cmd=@'
set -eu
cd /data/local/tmp/hexanima-sm8735/stage-e
export A=$PWD/@ID@ S=/data/user/0/com.hexanima.npu.sm8735/files/common_v73 BIN=$PWD/@DRIVER@ HEXARCH=v73
export ANIMA_GPU_CACHE=$PWD/cache ANIMA_BACKEND=gpu_@DRIVER@ ANIMA_VARIANT=@VARIANT@ W=@WIDTH@ H=@HEIGHT@
mkdir "$A"
since=$(date '+%m-%d %H:%M:%S.%3N')
{ date; id; getprop ro.soc.model; getprop ro.product.device; getprop ro.build.version.sdk; getenforce
  sha256sum "$BIN"/*.so anima*.sh; } > "$A/system.log"
sh watch_gpu.sh @ID@ >"$A/memory.tsv" 2>"$A/observe.log" </dev/null &
observer=$!
rc=0
sh anima.sh "a red fox sitting under a pine tree, snow, soft sunlight, anime illustration" 12345 "$A/result.png" >"$A/job.log" 2>&1 || rc=$?
wait "$observer" || echo "observer_rc=$?" >> "$A/observe.log"
echo "job rc=$rc" >>"$A/job.log"
tail -14 "$A/job.log" | cut -c1-220
if [ -s "$A/gpu.pid" ]; then
    pid=$(cat "$A/gpu.pid")
    logcat -d -v threadtime -T "$since" --pid="$pid" >"$A/logcat.log" || true
fi
exit "$rc"
'@
$cmd=$cmd.Replace('@VARIANT@',$(if($OfflineReference){'fused_control'}else{'turbo_v5'}))
$cmd=$cmd.Replace('@ID@',$id).Replace('@DRIVER@',$Driver).Replace('@WIDTH@',[string]$Width).Replace('@HEIGHT@',$(if($Width -eq 512){'768'}else{'1024'}))
try {
    ($cmd+[char]10).Replace([string][char]13,'') | adb.exe -s $Serial shell "su -c 'sh -s'"
} finally {
    adb.exe -s $Serial pull "$base/$id/." "$out/"
}
Write-Output $out
