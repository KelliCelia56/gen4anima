# Reload genuine per-layer binaries and compare a replayed trajectory to the PyTorch oracle.
param([Parameter(Mandatory)][string]$Serial, [ValidateRange(1,28)][int]$Blocks=28,
      [ValidateRange(0,3)][int]$Sample=0)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$OutputEncoding=[Text.UTF8Encoding]::new($false)
$work=(Resolve-Path "$PSScriptRoot/../../work/sm8735").Path
$c="$work/stage-c"
$cal="$work/stage-b/samples/cal$Sample"
$base='/data/local/tmp/hexanima-sm8735/stage-c'
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
$id="replay$Blocks-$Sample-"+[guid]::NewGuid().ToString('N').Substring(0,8)
$dir="$base/$id"
$null=New-Item -ItemType Directory "$c/$id"
adb.exe -s $Serial shell "mkdir $dir"
adb.exe -s $Serial push "$cal/x.raw" "$cal/emb.raw" "$cal/lora.raw" "$cal/ctx.raw" "$dir/"
$cmd=@'
set -eu
cd /data/local/tmp/hexanima-sm8735/stage-c
base=$PWD
cd @ID@
export LD_LIBRARY_PATH="$base/bin:/system/lib64:/vendor/lib64" ADSP_LIBRARY_PATH="$base/bin"
export CHAINRUN_TRACE=1 CHAINRUN_REQUIRE_BURST=1
pos=0
src=x.raw
while [ "$pos" -lt @N@ ]; do
    count=$((@N@-pos))
    [ "$count" -le 10 ] || count=10
    dst=y$pos.raw
    rc=0
    printf 'run %s emb.raw lora.raw ctx.raw %s\nquit\n' "$src" "$dst" | \
        "$base/bin/libchainrun.so" libQnnHtp.so libQnnSystem.so - "$base/pack" "$pos" "$count" > "$pos.log" 2>&1 || rc=$?
    echo "start=$pos count=$count rc=$rc"
    tail -2 "$pos.log"
    [ "$rc" = 0 ] && [ -s "$dst" ] && grep -q '^done ' "$pos.log" || exit 1
    pos=$((pos+count))
    src=$dst
done
mv "$src" result.raw
exit 0
'@
$cmd=$cmd.Replace('@ID@',$id).Replace('@N@',[string]$Blocks)
try {
    ($cmd + [char]10).Replace([string][char]13,'') | adb.exe -s $Serial shell "su -c 'sh -s'" | Tee-Object "$c/$id/replay.log"
} finally {
    adb.exe -s $Serial pull "$dir/." "$c/$id/"
}
@'
import sys, numpy as np
x,y,r=[np.fromfile(f,'<f4').astype(np.float64) for f in sys.argv[1:]]
assert x.size==y.size==r.size==2048*1536 and np.isfinite(y).all() and y.any()
for tag,a,b in [('out',y,r),('delta',y-x,r-x)]:
 print(tag,'maxabs',abs(a-b).max(),'relL2',np.linalg.norm(a-b)/np.linalg.norm(b),
       'cos',a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
'@ | python - "$cal/x.raw" "$c/$id/result.raw" "$c/cal/$Blocks/cal$Sample.raw" | Tee-Object "$c/$id/accuracy.log"
Write-Output $id
