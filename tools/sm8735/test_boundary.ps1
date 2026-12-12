param([Parameter(Mandatory)][string]$Serial)
$w="$PSScriptRoot/../../work/sm8735"
$c="$w/stage-c"
$d="$w/stage-d"
$dt="/data/local/tmp/hexanima-sm8735/stage-d"
$OutputEncoding=[Text.UTF8Encoding]::new($false)
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
$null=New-Item -ItemType Directory -Force "$d/d2"
function Invoke-DroidRoot([string]$script) {
    ($script.TrimEnd() + [char]10).Replace([string][char]13,"") | adb.exe -s $Serial shell "su -c 'sh -s'"
}
$ErrorActionPreference='Stop';$PSNativeCommandUseErrorActionPreference=$true
$log=Get-Content "$c/cli-13356b31/animad.log"
$enc=@{}
foreach($name in 'x','y'){$enc[$name]=@($log|ForEach-Object{if($_ -match "tensor=$name U16 .*scale=([^ ]+) offset=(-?\d+)"){ "$($Matches[1]) $($Matches[2])" }})}
if ($enc.x.Count -ne 28 -or $enc.y.Count -ne 28) { throw "Expected 28 boundary pairs" }
$lines=foreach($i in 0..26){"$($enc.y[$i]) $($enc.x[$i+1])"}
$lines+='1 -32768 2 -32767','1 -32768 2 -32768','16 -32768 1 -3'
$lines|Set-Content "$d/d2/enc.txt" -Encoding ascii
adb.exe -s $Serial push "$PSScriptRoot/test_boundary.cpp" "$d/d2/enc.txt" "$dt/src/"
Invoke-DroidRoot @'
set -e
cd /data/local/tmp/hexanima-sm8735/stage-d
t=/data/data/com.termux/files/usr
export PREFIX=$t PATH=$t/bin:$PATH LD_LIBRARY_PATH=$t/lib TMPDIR=$PWD HOME=$PWD
clang++ -std=c++17 -O3 -march=armv8.2-a+fp16+dotprod -Isrc src/test_boundary.cpp -o test_boundary
./test_boundary < src/enc.txt
echo "rc=0"
exit 0
'@ | Tee-Object "$d/d2/neon.log"
