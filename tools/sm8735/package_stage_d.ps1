# Stage the device-built runtime and build an APK. This script never installs it.
param([Parameter(Mandatory)][string]$Serial,
      [Parameter(Mandatory)][string]$Jdk,
      [ValidateSet('d2','d3')][string]$Stage='d3')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
if ((adb.exe -s $Serial shell getprop ro.product.device).Trim() -ne 'onyx') { throw 'Expected onyx' }
$dt='/data/local/tmp/hexanima-sm8735/stage-d'
$dst="$PSScriptRoot/../../work/sm8735/stage-d/$Stage"
$jni=(New-Item -ItemType Directory -Force "$dst/jnilibs/lib/arm64-v8a").FullName
foreach($lib in 'libanimad.so','libchainrun.so','libsdcli.so','libvaerun.so','libc++_shared.so',
                'libQnnHtp.so','libQnnSystem.so','libQnnHtpV73Stub.so','libQnnHtpV73Skel.so'){
    adb.exe -s $Serial pull "$dt/bin/$lib" "$jni/"
}
& "$PSScriptRoot/build_stage_c.ps1" -Jdk $Jdk -Stage $Stage 2>&1 | Tee-Object "$dst/apk-build.log"
