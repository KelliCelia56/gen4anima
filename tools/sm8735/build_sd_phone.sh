#!/system/bin/sh
# Termux toolchain, root build under the isolated device test directory only.
set -eu
cd /data/local/tmp/hexanima-sm8735/stage-c
t=/data/data/com.termux/files/usr
export PREFIX=$t PATH=$t/bin:$PATH LD_LIBRARY_PATH=$t/lib TMPDIR=$PWD HOME=$PWD
export XDG_CACHE_HOME="$PWD/cache" CCACHE_DISABLE=1
mkdir -p bin sd-src
if [ ! -s sd-src/CMakeLists.txt ]; then
    tar -xzf sd-arm.tar.gz -C sd-src
fi
cmake -S sd-src -B sd-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
    -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_CCACHE=OFF \
    -DSD_BUILD_EXAMPLES=ON -DSD_WEBP=OFF -DSD_WEBM=OFF -DSD_VULKAN=OFF -DSD_OPENCL=OFF \
    -DCMAKE_C_FLAGS="-O3" -DCMAKE_CXX_FLAGS="-O3"
cmake --build sd-build --target sd-cli -j3
cp sd-build/bin/sd-cli bin/libsdcli.so
cp -L "$t/lib/libc++_shared.so" bin/libc++_shared.so
llvm-strip bin/libsdcli.so
llvm-readelf -d bin/libsdcli.so | grep NEEDED
sha256sum bin/libsdcli.so bin/libc++_shared.so
