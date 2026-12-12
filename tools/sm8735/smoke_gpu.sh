#!/system/bin/sh
set -eu
cd /data/local/tmp/hexanima-sm8735/stage-e
t=/data/data/com.termux/files/usr
export PATH=$t/bin:$PATH LD_LIBRARY_PATH=$t/lib HOME=$PWD PREFIX=$t TMPDIR=$PWD XDG_CACHE_HOME=$PWD/cache
case "$1" in
  vulkan) opts=/system/lib64/libvulkan.so;;
  opencl) opts="-DUSE_CL /vendor/lib64/libOpenCL.so";;
  *) exit 64;;
esac
gg=build-$1/ggml/src
clang++ -std=c++17 -O2 -march=armv8.2-a+fp16+dotprod -Isrc/ggml/include gpu_smoke.cpp \
  -Wl,--start-group "$gg"/*.a "$gg/ggml-$1/libggml-$1.a" -Wl,--end-group $opts -ldl -llog -o "$1/smoke"
cp -L "$t/lib/libc++_shared.so" "$1/libc++_shared.so"
export PATH=/system/bin LD_LIBRARY_PATH=$PWD/$1:/system/lib64:/vendor/lib64 ANIMA_GPU_TRACE=1
cd "$1"
ulimit -c 0
./smoke
