# Adds only the validated CPU-TE and HTP-SR artifacts. Never overwrite an existing file.
param([Parameter(Mandatory)][string]$Serial)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$root=(Resolve-Path "$PSScriptRoot/../../work/sm8735/stage-g").Path
$remote='/data/local/tmp/hexanima-sm8735/stage-g'
$pkg='com.hexanima.npu.sm8735'
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') {throw 'Expected onyx'}
$artifacts=@{'te'=@('qwen3-encoder-q8_0.gguf','bf16.offsets','te_embed.f16');'upscale'=@('kup_anime_v73_t128.bin')}
foreach ($pack in $artifacts.Keys) {
    $dir="files/${pack}_v73"
    adb.exe -s $Serial shell "run-as $pkg mkdir -p $dir"
    foreach($file in $artifacts[$pack]) {
        $src=if ($pack -eq 'te') {"te/$file"} else {"sr/$file"}
        $sha=(Get-FileHash -LiteralPath "$root/$src").Hash.ToLower()
        $dest="$dir/$file"
        adb.exe -s $Serial push "$root/$src" "$remote/deploy.tmp"
        adb.exe -s $Serial shell "if ! run-as $pkg test -e $dest; then cat $remote/deploy.tmp | run-as $pkg sh -c 'cat > $dest.part && mv $dest.part $dest'; fi"
        $data=adb.exe -s $Serial shell "run-as $pkg sha256sum $dest"
        if (($data -split ' ')[0] -cne $sha) {throw "Hash mismatch $dest"}
        $data
    }
    adb.exe -s $Serial shell "run-as $pkg touch $dir/.ready"
}
adb.exe -s $Serial shell "rm -f $remote/deploy.tmp"
