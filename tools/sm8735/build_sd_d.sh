#!/system/bin/sh
# Incremental build from the verified C Ninja tree. Only run commands in the D copy.
set -eu
base=/data/local/tmp/hexanima-sm8735
c=$base/stage-c
cd "$base/stage-d"
d=$PWD
t=/data/data/com.termux/files/usr
export PREFIX=$t PATH=$t/bin:$PATH LD_LIBRARY_PATH=$t/lib TMPDIR=$d HOME=$d CCACHE_DISABLE=1
mkdir -p bin
if [ ! -d sd-src ]; then cp -r "$c/sd-src" .; fi
if [ ! -d sd-build ]; then cp -r "$c/sd-build" .; fi
(cd "$c/sd-build" && ninja -t deps | awk '/^[^ ]/{target=$1} /\/tae.hpp$/{print target}') > deps.txt
test "$(cat deps.txt)" = 'CMakeFiles/stable-diffusion.dir/src/pipeline/model_builders.cpp.o:'
(cd "$c/sd-build" && ninja -t commands sd-cli) | \
    grep -E ' -c [^ ]*/model_builders.cpp$| -f libstable-diffusion.a | -o bin/sd-cli ' | \
    sed "s|$c/|$d/|g" > rebuild.cmd
wc -l rebuild.cmd
test "$(wc -l <rebuild.cmd)" -eq 3
cd sd-src
if ! grep -q 'SD_VAE_MODE' src/model/vae/tae.hpp; then
    sed 's/\r$//' ../sd-vae-hook.patch | patch --batch --fuzz=0 -p3
fi
grep -q 'SD_VAE_MODE' src/model/vae/tae.hpp
cd ../sd-build
sh -e ../rebuild.cmd
cp bin/sd-cli ../bin/libsdcli.so
llvm-strip ../bin/libsdcli.so
cd ..
for f in libanimad.so libchainrun.so libc++_shared.so libQnnHtp.so libQnnSystem.so libQnnHtpV73Stub.so libQnnHtpV73Skel.so; do
    if [ ! -e bin/"$f" ]; then cp "$c/bin/$f" "bin/$f"; fi
done
sha256sum bin/*.so
