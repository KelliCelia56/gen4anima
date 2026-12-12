param([Parameter(Mandatory)][string]$Serial,
      [ValidateSet('d1','d2','d3')][string]$Stage='d2', [switch]$CpuVae,[switch]$LegacyIO,
      [switch]$Schedule, [ValidateSet('auto','0','1')][string]$Overlap='auto')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$OutputEncoding=[Text.UTF8Encoding]::new($false)
$base='/data/local/tmp/hexanima-sm8735/stage-d'
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
$id=$Stage+'-cli-'+[guid]::NewGuid().ToString('N').Substring(0,8)
if ($Schedule) {
    if ($Stage -ne 'd2' -or $CpuVae) { throw 'Use the D2 Base NPU VAE for the scheduler check' }
    $id='schedule-'+$id
}
$out=(New-Item -ItemType Directory "$PSScriptRoot\..\..\work\sm8735\stage-d\$id").FullName
$remote="$base/$id"
"device=$Serial A=$remote output=$out"
$cmd=@'
set -eu
cd /data/local/tmp/hexanima-sm8735/stage-d
export A="$PWD/@ID@" S="/data/user/0/com.hexanima.npu.sm8735/files/common_v73" BIN="$PWD/bin"
export HEXARCH=v73 V=@V@ ANIMAD_VAE_BIN="$PWD/d1/vae.bin" ANIMA_TRANSPORT=@IO@
if [ @PROBE@ = 1 ]; then export STEPS=4 CFG=1.0; fi
if [ @OVERLAP@ != auto ]; then export ANIMA_OVERLAP=@OVERLAP@; fi
if [ @STAGE@ = d3 ]; then
    export ANIMA_VARIANT=turbo_v5 ANIMA_TURBO_DIR="$PWD/turbo_v5"
    if [ ! -f "$ANIMA_TURBO_DIR/blk0.bin" ]; then export ANIMA_TURBO_DIR="$(dirname "$S")/turbo_v5"; fi
fi
mkdir "$A"
since=$(date '+%m-%d %H:%M:%S.%3N')
{ date; id; getprop ro.soc.model; getprop ro.product.device; getprop ro.build.version.sdk; getenforce
  sha256sum bin/*.so anima.sh anima_v73.sh d1/vae.bin; } > "$A/system.log"
rc=0
sh anima.sh "a red fox sitting under a pine tree, snow, soft sunlight, anime illustration" 12345 "$A/result.png" > "$A/job.log" 2>&1 || rc=$?
echo "job rc=$rc" >> "$A/job.log"
cat "$A/job.log"
logcat -d -T "$since" -v threadtime | grep -Ei 'HexAnima|animad|QNN|FastRPC|adsprpc|cdsprpc|chainrun|megarun|terun|vaerun' > "$A/logcat.log" || true
exit "$rc"
'@
$cmd=$cmd.Replace('@ID@',$id).Replace('@STAGE@',$Stage).Replace('@V@',$(if ($CpuVae){'0'}else{'1'}))
$cmd=$cmd.Replace('@IO@',$(if ($LegacyIO -or $Stage -eq 'd1'){'files'}else{'shared'}))
$cmd=$cmd.Replace('@PROBE@',[string][int]$Schedule.IsPresent)
$cmd=$cmd.Replace('@OVERLAP@',$Overlap)
try {
    ($cmd+[char]10).Replace([string][char]13,'') | adb.exe -s $Serial shell "su -c 'sh -s'"
} finally {
    $names=adb.exe -s $Serial shell "su -c 'ls $remote'"
    foreach ($f in 'job.log','system.log','animad.log','sdcli.log','logcat.log','result.png','req') {
        if ($names -contains $f) { adb.exe -s $Serial pull "$remote/$f" "$out/" }
    }
}
Write-Output $out
