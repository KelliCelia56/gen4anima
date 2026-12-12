# Copy just the 28 verified contexts and the matching small.bin. No APK install.
param([Parameter(Mandatory)][string]$Serial)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$z=(Resolve-Path "$PSScriptRoot/../../work/sm8735/stage-d/d3").Path
$dt='/data/local/tmp/hexanima-sm8735/stage-d'
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
python "$PSScriptRoot/check_build.py" "$z" --turbo | Tee-Object "$z/check-build.log"
$gate=Get-Content -Raw "$z/test0.log"
if ($gate -notmatch 'identical=1' -or $gate -notmatch 'hold0 N=' -or
    ([regex]::Matches($gate,'cos_delta=([0-9.]+)').Count -ne 5)) { throw 'Missing block-0 results' }
foreach ($match in [regex]::Matches($gate,'cos_delta=([0-9.]+)')) {
    if ([double]$match.Groups[1].Value -lt 0.995) { throw 'Failed block-0 gate' }
}
if (!(Select-String -LiteralPath "$z/extract.log" -Pattern 'fused_in_scope=3/3 total=1347 final_layer.linear=True' -Quiet)) {
    throw 'Missing output layer'
}
$files=@("$z/small.bin") + @(0..27 | ForEach-Object {"$z/blocks/blk$_.bin"})
$sum=foreach($path in $files) {
    $h=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    "$h  $(Split-Path -Leaf $path)"
}
[IO.File]::WriteAllText("$z/turbo_v5.sha256", ($sum -join "`n")+"`n", [Text.Encoding]::ASCII)
adb.exe -s $Serial shell "mkdir -p $dt/turbo_v5"
adb.exe -s $Serial push "$z/turbo_v5.sha256" "$PSScriptRoot/import_stage_d.sh" "$dt/"
foreach ($path in $files) {
    $name=Split-Path -Leaf $path
    $remote="$dt/turbo_v5/$name"
    $current=adb.exe -s $Serial shell "if [ -e '$remote' ]; then sha256sum '$remote'; fi"
    if ($current) {
        if ($sum -notcontains "$(($current -split ' ')[0])  $name") {throw "Refusing to replace an existing file $name"}
    } else {
        adb.exe -s $Serial push "$path" "$remote"
    }
}
adb.exe -s $Serial shell "cd $dt/turbo_v5 && sha256sum -c ../turbo_v5.sha256 && touch .ready" |
    Tee-Object "$z/verified.log"
