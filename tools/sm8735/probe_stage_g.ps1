# Device-side standalone probes. Run te0 first. Do not enable a failed model in the APK.
param([Parameter(Mandatory)][string]$Serial,[ValidateSet('te0','te3','q8','sr')][string]$Probe)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') {throw 'Expected onyx'}
$g=(Resolve-Path "$PSScriptRoot/../../work/sm8735/stage-g").Path
$root='/data/local/tmp/hexanima-sm8735/stage-g'
$jni="$g/../stage-e/jnilibs/lib/arm64-v8a"
$d="$root/probe-$Probe-$([guid]::NewGuid().ToString('N'))"
$cmd=@()
$inputs=@()
$outputs=@()
$te="$g/te"
if ($Probe -eq "sr") {
    $base="$g/sr"
    $runner="../bin/libkup.so libQnnHtp.so libQnnSystem.so kup_anime_v73_t128.bin"
    $inputs=@("$base/input.rgb","$base/kup_anime_v73_t128.bin")
    $outputs=@("out2.rgb","out4.rgb")
    $cmd=@("run input.rgb 512 768 out2.rgb 1","run input.rgb 512 768 out4.rgb 0")
} else {
    if ($Probe -eq "q8") {
        $base=$te
        python "$PSScriptRoot/check_stage_g_q8.py" $te prepare
        $inputs=@("$te/qwen3-encoder-q8_0.gguf","$te/bf16.offsets","$env:ANIMA_MODELS/qwen_3_06b_base.safetensors")
        $runner="ANIMAD_TE_BF16=./qwen_3_06b_base.safetensors ../bin/libterun.so --q8 qwen3-encoder-q8_0.gguf"
    } else {
        $last=[int]$Probe.Substring(2)
        if ($last) { python "$PSScriptRoot/check_stage_g_te.py" $te 0 }
        $base="$te/run$last"
        $runner="../bin/libterun.so libQnnHtp.so libQnnSystem.so"
        foreach ($i in 0..$last) { $inputs+="$te/te$i/te$i.bin"; $runner+=" te$i.bin" }
    }
    foreach ($name in "fox","long","alt") {
        if ($Probe -eq "q8") {
            $inputs+="$te/$name.q8.in"
            $outputs+="$name.q8"
            $cmd+="run $name.q8.in $name.q8"
        } else {
            $inputs+="$te/te0/$name.raw"
            $outputs+="$name.out"
            $cmd+="run $name.raw $name.out"
        }
    }
}
$null=New-Item -Force -ItemType Directory -Path $base
adb.exe -s $Serial shell "mkdir -p $d $root/bin && chmod 700 $root"
$libs=@('libQnnHtp.so','libQnnSystem.so','libQnnHtpV73Stub.so','libQnnHtpV73Skel.so','libc++_shared.so')|ForEach-Object {"$jni/$_"}
adb.exe -s $Serial push @libs "$root/bin/"
adb.exe -s $Serial push @inputs "$d/"
$cmd+='quit'
$lines=$cmd -join '\n'
adb.exe -s $Serial shell "cd $d && export LD_LIBRARY_PATH=$root/bin:/system/lib64:/vendor/lib64 ADSP_LIBRARY_PATH=$root/bin && printf '$lines\n' | $runner 2>&1" | Tee-Object "$base/probe-$Probe.log"
foreach ($file in $outputs) { adb.exe -s $Serial pull "$d/$file" "$base/" }
if ($Probe -eq "sr") { python "$PSScriptRoot/check_stage_g_sr.py" $base }
elseif ($Probe -eq "q8") { python "$PSScriptRoot/check_stage_g_q8.py" $te verify }
else { python "$PSScriptRoot/check_stage_g_te.py" $te $last }
