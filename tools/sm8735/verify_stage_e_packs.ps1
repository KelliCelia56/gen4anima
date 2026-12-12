param([Parameter(Mandatory)][string]$Serial)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$pkg='com.hexanima.npu.sm8735'
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
$work="$PSScriptRoot\..\..\work\sm8735"
foreach ($pack in 'common_v73','decoder_v73','turbo_v5') {
    $manifest=switch($pack) {
        common_v73 { "$work\stage-c\pack.sha256" }
        decoder_v73 { "$work\stage-d\d1\hashes.sha256" }
        turbo_v5 { "$work\stage-d\d3\turbo_v5.sha256" }
    }
    $expected=@{}
    foreach ($line in Get-Content $manifest) {
        $h,$name=$line -split '\s+'
        if ($pack -eq 'decoder_v73' -and $name -ne 'vae.bin') { continue }
        if ($h -notmatch '^[\da-f]{64}$' -or $name -notmatch '^[\w.-]+$') { throw $line }
        $expected["files/$pack/$name"]=$h
    }
    $n=@{common_v73=32; decoder_v73=1; turbo_v5=29}[$pack]
    if ($expected.Count -ne $n) { throw "incomplete $manifest" }
    $files=($expected.Keys | Sort-Object) -join ' '
    $rows=@(adb.exe -s $Serial shell "run-as $pkg sha256sum $files")
    foreach ($line in $rows) {
        $h,$name=$line -split '\s+'
        if ($expected[$name] -ne $h) { throw "Mismatch $line" }
        $expected.Remove($name)
        $line
    }
    if ($expected.Count -ne 0) { throw "missing $pack" }
    "$pack verified $n/$n"
}
