# One cold CLI run. Reusing this command creates a fresh private request and three new workers.
param([Parameter(Mandatory)][string]$Serial, [switch]$FromApp,
      [ValidateRange(1,100)][int]$Steps=20, [ValidateSet('1','3.5')][string]$Cfg='3.5')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$OutputEncoding=[Text.UTF8Encoding]::new($false)
$base='/data/local/tmp/hexanima-sm8735/stage-c'
$pack="$base/pack"
if ($FromApp) { $pack='/data/user/0/com.hexanima.npu.sm8735/files/common_v73' }
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
$id='cli-'+[guid]::NewGuid().ToString('N').Substring(0,8)
$out=(New-Item -ItemType Directory "$PSScriptRoot\..\..\work\sm8735\stage-c\$id").FullName
$remote="$base/$id"
"device=$Serial A=$remote output=$out"
adb.exe -s $Serial push "$PSScriptRoot/../../phone/anima.sh" "$PSScriptRoot/../../phone/anima_v73.sh" "$base/"
$cmd=@'
set -eu
cd /data/local/tmp/hexanima-sm8735/stage-c
export A="$PWD/@ID@" S="@PACK@" BIN="$PWD/bin" HEXARCH=v73 V=0 STEPS=@STEPS@ CFG=@CFG@
mkdir "$A"
since=$(date '+%m-%d %H:%M:%S.%3N')
{
  date; id; getprop ro.soc.model; getprop ro.product.device; getprop ro.build.version.sdk; getenforce
  sha256sum bin/*.so anima.sh anima_v73.sh
} > "$A/system.log"
rc=0
sh anima.sh "a red fox sitting under a pine tree, snow, soft sunlight, anime illustration" 12345 "$A/result.png" > "$A/job.log" 2>&1 || rc=$?
echo "job rc=$rc" >> "$A/job.log"
cat "$A/job.log"
logcat -d -T "$since" -v threadtime | grep -Ei 'HexAnima|animad|QNN|FastRPC|adsprpc|cdsprpc|chainrun|megarun|terun|vaerun' > "$A/logcat.log" || true
exit "$rc"
'@
$cmd=$cmd.Replace('@ID@',$id).Replace('@PACK@',$pack).Replace('@STEPS@',[string]$Steps).Replace('@CFG@',$Cfg)
try {
    ($cmd+[char]10).Replace([string][char]13,'') | adb.exe -s $Serial shell "su -c 'sh -s'"
} finally {
    # Never pull the sparse 4GB header file. Only collect named outputs.
    $names=adb.exe -s $Serial shell "su -c 'ls $remote'"
    foreach ($f in 'job.log','system.log','animad.log','sdcli.log','logcat.log','result.png','req') {
        if ($names -contains $f) { adb.exe -s $Serial pull "$remote/$f" "$out/" }
    }
}
Write-Output $out
