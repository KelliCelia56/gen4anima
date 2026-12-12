# Rebuild sd-cli and the direct ggml smoke test from local, pinned archives.
# No package or APK installation. All remote writes stay in the private Stage E tree.
param([Parameter(Mandatory)][string]$Serial,
      [ValidateSet('vulkan','opencl')][string]$Driver='opencl',
      [string]$DebDir='D:\CodeWork\SDKs\HexAnima\GPU\debs',
      [switch]$Prepare)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$OutputEncoding=[Text.UTF8Encoding]::new($false)
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
$work="$PSScriptRoot\..\..\work\sm8735"
$out="$work\stage-e"
$null=New-Item -ItemType Directory -Force $out
$base='/data/local/tmp/hexanima-sm8735/stage-e'
function Invoke-GpuBuildScript([string]$Body) {
    ("set -eu`ncd $base`n$Body`nexit 0`n").Replace([string][char]13,'') | adb.exe -s $Serial shell "su -c 'sh -s'"
}
if ($Prepare) {
    $pins=@'
e21e2252c118718d9d44b060fda5eefc4c9401546b8d8461927ecba1ba4dda54  glslang_16.7.0_aarch64.deb
d653656f52a26969456f1989df9814737443078b67d4aa47a95d8dc7a8a5679a  opencl-headers_2026.05.29_all.deb
a1908e703c39083960184496999eebad11af0b09f5969a9f04fa7aaa8e928a9c  shaderc_2026.5_aarch64.deb
889ca2a9406163bfe471527d0dd0d0c6bd66b3b7493884b21ac74619abd39282  spirv-headers_1.4.363.0_all.deb
62885cbfac50e3789794fa555851f5d332fe284aebb9be9a03879d5579f3c30a  spirv-tools_1.4.363.0_aarch64.deb
9df74f148fa7265dcee56a24977e68a9ed0a20e05325810dc33c3f132744d01e  vulkan-headers_1.4.370_all.deb
cf93f23a319878860b808e9ef8379a83e107de82ba893e1956a8362161a3e4b3  ggml.tar.gz
5598d3f79ab322a9175a9cb57065962e5bf81c53bd594f4cd7c2c02c963d06d2  stable-diffusion.cpp.tar.gz
'@
    adb.exe -s $Serial shell "mkdir -p $base/sdk"
    foreach ($line in ($pins -split '\r?\n')) {
        $hash,$name=$line -split '\s+'
        $folder=if($name.EndsWith('.deb')){$DebDir}else{"$work\stage-c"}
        $path=Join-Path $folder $name
        if ((Get-FileHash -LiteralPath $path).Hash -ne $hash) { throw "Unexpected archive $path" }
        $target=if($name.EndsWith('.deb')){"$base/sdk/"}else{"$base/"}
        adb.exe -s $Serial push $path $target
    }
    Invoke-GpuBuildScript @'
t=/data/data/com.termux/files/usr
export TMPDIR=$PWD HOME=$PWD PATH=$t/bin:$PATH LD_LIBRARY_PATH=$t/lib PREFIX=$t
for f in sdk/*.deb; do dpkg-deb -x "$f" sdk; done
u=$PWD/sdk$t
export PATH=$u/bin:$PATH LD_LIBRARY_PATH=$u/lib:$LD_LIBRARY_PATH
glslc --version
ls "$u"/include/vulkan/vulkan.hpp "$u"/include/CL/opencl.h
mkdir -p src/ggml
tar -xzf stable-diffusion.cpp.tar.gz --strip-components=1 --exclude='*/assets/*' --exclude='*/docs/*' -C src
tar -xzf ggml.tar.gz --strip-components=1 -C src/ggml
'@ | Tee-Object "$out/prepare.log"
}
adb.exe -s $Serial push "$PSScriptRoot/prepare_gpu.py" "$PSScriptRoot/build_gpu.sh" "$PSScriptRoot/gpu_smoke.cpp" "$PSScriptRoot/smoke_gpu.sh" "$base/"
$body=@'
started=$(date +%s%3N)
rc=0
sh build_gpu.sh @DRIVER@ >build-@DRIVER@.log 2>&1 || rc=$?
echo "build @DRIVER@ rc=$rc wall_ms=$(($(date +%s%3N)-started))" >>build-@DRIVER@.log
tail -12 build-@DRIVER@.log |cut -c1-220
[ "$rc" = 0 ] || exit "$rc"
export HOME=$PWD TMPDIR=$PWD XDG_CACHE_HOME=$PWD/cache
LD_LIBRARY_PATH="$PWD/@DRIVER@:/system/lib64:/vendor/lib64" ./@DRIVER@/libsdcli_gpu.so --list-devices 2>&1
echo list_rc=$?
sh smoke_gpu.sh @DRIVER@ 2>&1
echo smoke_rc=$?
'@
try {
    Invoke-GpuBuildScript $body.Replace('@DRIVER@',$Driver) | Tee-Object "$out/rebuild-$Driver.log"
} finally {
    adb.exe -s $Serial pull "$base/build-$Driver.log" "$out/"
}
