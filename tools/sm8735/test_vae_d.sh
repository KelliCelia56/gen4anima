#!/system/bin/sh
set -eu
cd /data/local/tmp/hexanima-sm8735/stage-d
t=/data/data/com.termux/files/usr
export PREFIX=$t PATH=$t/bin:$PATH LD_LIBRARY_PATH=$t/lib TMPDIR=$PWD HOME=$PWD
clang++ -O3 -std=c++17 -march=armv8.2-a+fp16+dotprod -I../src/QNN src/vaerun.cpp -o bin/libvaerun.so -ldl -llog
export PATH=/system/bin LD_LIBRARY_PATH=$PWD/bin:/system/lib64:/vendor/lib64 ADSP_LIBRARY_PATH=$PWD/bin
export CHAINRUN_TRACE=1 CHAINRUN_REQUIRE_BURST=1
cd d1
sha256sum vae.bin ../bin/libvaerun.so
since=$(date '+%m-%d %H:%M:%S.%3N')
for run in 1 2; do
    {
        for f in fox boat city flower; do echo "run $f/z.bin $f/y$run.raw"; done
        echo quit
    } | ../bin/libvaerun.so libQnnHtp.so libQnnSystem.so vae.bin >"vae$run.log" 2>&1 || { echo "vaerun rc=$?"; cat "vae$run.log"; exit 1; }
    echo "vaerun rc=0" >> "vae$run.log"
    cat "vae$run.log"
    test "$(grep -c '^done ' "vae$run.log")" = 4
done
logcat -d -T "$since" -v threadtime | grep -Ei 'vaerun|libQnnHtpV73Skel.so' > logcat.log || true
for f in fox boat city flower; do cmp "$f/y1.raw" "$f/y2.raw";sha256sum "$f/y1.raw" "$f/y2.raw"; done
