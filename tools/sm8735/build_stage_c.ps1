# Build + verify only. Does not connect to the phone.
param(
    [Parameter(Mandatory)][string]$Jdk,
    [string]$Android = "$env:LOCALAPPDATA\Android\Sdk",
    [string]$Platform = 'android-36',
    [string]$BuildTools = '36.0.0',
    [ValidateSet('c','d2','d3','e','f','g')][string]$Stage='c'
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$env:JAVA_HOME=$Jdk
$env:PATH="$Jdk\bin;$env:PATH"
$root=(Resolve-Path "$PSScriptRoot\..\..").Path
$work="$root\work\sm8735"
$c="$work\stage-c"
if ($Stage -in 'e','f','g') { $c="$work\stage-$Stage" }
elseif ($Stage -ne 'c') { $c="$work\stage-d\$Stage" }
$bt="$Android\build-tools\$BuildTools"
$jar="$Android\platforms\$Platform\android.jar"
$out="$c\apk-"+[guid]::NewGuid().ToString('N').Substring(0,8)
$key="$work\probe.keystore"
$apk="$c\HexAnima-SM8735.apk"
$jni="$c\jnilibs\lib\arm64-v8a"
$libs=@('libanimad.so','libchainrun.so','libsdcli.so','libc++_shared.so','libQnnHtp.so',
        'libQnnSystem.so','libQnnHtpV73Stub.so','libQnnHtpV73Skel.so')
if ($Stage -ne 'c') { $libs+='libvaerun.so' }
$assets=@('anima.sh','anima_v73.sh')
if ($Stage -in 'e','f','g') { $libs+='libsdcli_gpu.so'; $assets+='anima_gpu.sh' }
if ($Stage -in 'f','g') {
    $baseline="$work\stage-e\HexAnima-SM8735.apk"
    if ((Get-FileHash $baseline).Hash -ne 'a8e9793dd62b72509009c9811d6ab0561d7963073b368a87d48fece73b10ba8f') {
        throw 'Expected the validated Stage E APK'
    }
    if (!(Test-Path -LiteralPath $key)) { throw 'Stage E signing key required' }
    $jni="$work\stage-e\jnilibs\lib\arm64-v8a"
}
$added=@()
if ($Stage -eq 'g') {
    $libs+=@('libterun.so','libkup.so')
    $added=@('libterun.so','libanimad.so','libkup.so')
}
$paths=@{}
foreach ($lib in $libs) {
    $paths[$lib]=if ($lib -in $added) {"$c\native\$lib"} else {"$jni\$lib"}
}
$classes="$out\classes"
$src="$root\app\src\com\hexanima\npu"
$null=New-Item -ItemType Directory -Path $classes
foreach ($lib in $libs) { if (!(Test-Path -LiteralPath $paths[$lib])) { throw "Missing $lib" } }
$manifest="$PSScriptRoot\app\LegacyManifest.xml"
$sources=@("$src\L.java","$src\Compat.java","$PSScriptRoot\app\StageCActivity.java")
if ($Stage -in 'f','g') {
    $manifest="$PSScriptRoot\app\AndroidManifest.xml"
    $sources=(Get-ChildItem "$PSScriptRoot\app\StageF*.java").FullName
} else {
    $xml=(Get-Content -Raw -LiteralPath $manifest).Replace('1.0-c',"1.0-$Stage")
    $manifest="$out\AndroidManifest.xml"
    Set-Content -LiteralPath $manifest -Value $xml -Encoding utf8NoBOM
}
& "$bt\aapt2.exe" link -I $jar --manifest $manifest -o "$out\unsigned.apk"
& "$Jdk\bin\javac.exe" -J-Xmx256m "-J-Dfile.encoding=UTF-8" --release 11 -encoding UTF-8 -classpath $jar -d $classes @sources
$compiled=(Get-ChildItem $classes -Filter '*.class' -File -Recurse).FullName
& "$bt\d8.bat" --lib $jar --min-api 31 --output $out @compiled
$zip=[IO.Compression.ZipFile]::Open("$out\unsigned.apk",'Update')
try {
    $null=[IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,"$out\classes.dex",'classes.dex')
    foreach ($s in $assets) {
        $null=[IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,"$root\phone\$s","assets/$s")
    }
    foreach ($lib in $libs) {
        $null=[IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,$paths[$lib],"lib/arm64-v8a/$lib")
    }
} finally { $zip.Dispose() }
if (!(Test-Path -LiteralPath $key)) {
    & "$Jdk\bin\keytool.exe" -genkeypair -keystore $key -storepass:env HEXANIMA_SIGN_PASS -keypass:env HEXANIMA_SIGN_PASS -alias probe -keyalg RSA -keysize 2048 -validity 3650 -dname CN=HexAnimaProbe
}
& "$bt\zipalign.exe" -f -P 16 4 "$out\unsigned.apk" "$out\aligned.apk"
& "$bt\apksigner.bat" sign --ks $key --ks-pass env:HEXANIMA_SIGN_PASS --out $apk "$out\aligned.apk"
& "$bt\apksigner.bat" verify --verbose $apk
if ($Stage -in 'f','g') {
    $certs=foreach ($path in @($baseline,$apk)) {
        & "$bt\apksigner.bat" verify --print-certs $path | Select-String 'certificate SHA-256 digest:' | ForEach-Object { $_.Line }
    }
    if ($certs.Count -ne 2 -or $certs[0] -cne $certs[1]) { throw 'Stage E signer mismatch' }
    "Same signer as E. $($certs[1])"
    $ref=[IO.Compression.ZipFile]::OpenRead($baseline)
}
& "$bt\zipalign.exe" -c -P 16 4 $apk
$package=(& "$bt\aapt2.exe" dump packagename $apk).Trim()
if ($package -cne 'com.hexanima.npu.sm8735') { throw "Wrong package $package" }
"package=$package"
$zip=[IO.Compression.ZipFile]::OpenRead($apk)
try {
    $names=$zip.Entries.FullName
    foreach ($s in $assets) {
        if ($names -cnotcontains "assets/$s") { throw "Missing script $s" }
    }
    if ($names -match '\.(bin|gguf|safetensors|onnx|dlc|f16|keystore|jks|pem|zip)$') {throw 'Forbidden APK entry'}
    $native=@($names | Where-Object { $_ -like '*.so' })
    if (($names -match '\\') -or ($native -cnotmatch '^lib/arm64-v8a/[^/]+\.so$') -or $native.Count -ne $libs.Count) {
        throw 'Invalid APK library layout'
    }
    foreach ($lib in $libs) {
        $entry="lib/arm64-v8a/$lib"
        if ($native -cnotcontains $entry) { throw "Missing $entry" }
        $stream=$zip.GetEntry($entry).Open()
        try { $sha=(Get-FileHash -Algorithm SHA256 -InputStream $stream).Hash }
        finally { $stream.Dispose() }
        if ($sha -ne (Get-FileHash -LiteralPath $paths[$lib]).Hash) { throw "Bad hash $entry" }
        if ($Stage -in 'f','g' -and $lib -notin $added) {
            $original=$ref.GetEntry($entry).Open()
            try { if ($sha -ne (Get-FileHash -Algorithm SHA256 -InputStream $original).Hash) { throw "Stage E mismatch $entry" } }
            finally { $original.Dispose() }
        }
        "$entry $sha"
    }
} finally { $zip.Dispose(); if ($Stage -in 'f','g') { $ref.Dispose() } }
Get-FileHash -Algorithm SHA256 -LiteralPath $apk | Format-List
