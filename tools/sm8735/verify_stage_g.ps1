# Read-only checks before and after tests. No content, credentials or paths to chats.
param([Parameter(Mandatory)][string]$Serial,[ValidateSet("before","after")][string]$When="after",
      [ValidateSet("original","retest","isolated")][string]$Window="original")
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$root=(Resolve-Path "$PSScriptRoot/../../work/sm8735/stage-g").Path
if ($Window -ne "original") {
    $root=Join-Path $root $Window
    $null=New-Item -ItemType Directory -Force -Path $root
}
if ($When -eq "before" -and (Test-Path "$root/initial.log")) {throw "Baseline already exists, preserve it"}
$pkg='com.hexanima.npu.sm8735'
$manifest="$root/packs-$When.log"
$packs=@(& "$PSScriptRoot/verify_stage_e_packs.ps1" -Serial $Serial)
$gpu=adb.exe -s $Serial shell "run-as $pkg sha256sum files/gpu_anima/anima-base-v1.0.safetensors files/gpu_anima/anima_turbo_4step_v5.safetensors"
if ($gpu.Count -ne 2 -or $gpu[0] -notmatch '^bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e ' -or
    $gpu[1] -notmatch '^5b9964b41d313ff9c627d7a20df5342bb60b6f049cbcd0267de699884367119c ') {throw 'GPU packs changed'}
$packs+=$gpu
$packs|Set-Content -Encoding utf8NoBOM -LiteralPath $manifest
if (($packs -match '^[a-f0-9]{64} ').Count -ne 64) {throw 'File count mismatch'}
$t='/data/data/com.termux/files/home/st4'
$now=adb.exe -s $Serial shell "su -c 'date;sha256sum $t/config.yaml $t/data/default-user/settings.json;ss -ltnp|grep -e :8000 -e :7860;getenforce'"
$path=if ($When -eq 'before') {"$root/initial.log"} else {"$root/final.log"}
$now|Set-Content -Encoding utf8NoBOM -LiteralPath $path
function Get-TavernProof([string[]]$Lines) {
    $hashes=@($Lines -match '^[a-f0-9]{64} .+/(config.yaml|settings.json)$')
    $pidLine=($Lines -match '127\.0\.0\.1:8000.+pid=(\d+),') -join ''
    if ($hashes.Count -ne 2 -or $pidLine -notmatch 'pid=(\d+),') {throw 'Missing configuration hashes or server'}
    $hashes
    "Node PID=$($Matches[1])"
}
$proof=Get-TavernProof $now
if ($When -eq "after") {
    $before=Get-Content "$root/packs-before.log"
    if (Compare-Object $before $packs) { throw 'Model pack drift' }
    $original=Get-TavernProof (Get-Content "$root/initial.log")
    "PASS 64/64 model SHA-256"
    if ($original[-1] -cne $proof[-1]) { throw 'Server PID changed' }
    "PASS $($proof[-1]) unchanged"
    foreach ($name in 'config.yaml','settings.json') {
        $item=@($proof | Where-Object { $_.EndsWith("/$name") })
        if ($item.Count -ne 1 -or $original -cnotcontains $item[0]) {
            throw "SHA-256 changed since $Window baseline for $name. Do not overwrite live settings."
        }
        "PASS $name SHA-256"
    }
    "PASS 64/64 model SHA-256, 2/2 configuration SHA-256, $($proof[-1]) unchanged"
}
