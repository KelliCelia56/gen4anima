#!/system/bin/sh
# Local Termux build, no package installation or writes to Stage C/D.
set -eu
cd /data/local/tmp/hexanima-sm8735/stage-e
t=/data/data/com.termux/files/usr
u="$PWD/sdk$t"
export PREFIX=$t HOME=$PWD TMPDIR=$PWD XDG_CACHE_HOME=$PWD/cache CCACHE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
export PATH=$u/bin:$t/bin:$PATH LD_LIBRARY_PATH=$u/lib:$t/lib
vk=OFF cl=OFF
case "$1" in
    vulkan) vk=ON;;
    opencl) cl=ON;;
    *) exit 64;;
esac
dir=build-$1
mkdir -p "$dir" "$1" cache
python prepare_gpu.py src
cmake -S src -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_CCACHE=OFF \
  -DSD_BUILD_EXAMPLES=ON -DSD_WEBP=OFF -DSD_WEBM=OFF -DCMAKE_PREFIX_PATH="$u" \
  -DSD_VULKAN=$vk -DGGML_VULKAN=$vk -DVulkan_LIBRARY=/system/lib64/libvulkan.so \
  -DVulkan_INCLUDE_DIR="$u/include" -DVulkan_GLSLC_EXECUTABLE="$u/bin/glslc" \
  -DSPIRV-Headers_DIR="$u/share/cmake/SPIRV-Headers" \
  -DSD_OPENCL=$cl -DGGML_OPENCL=$cl -DOpenCL_LIBRARY=/vendor/lib64/libOpenCL.so \
  -DOpenCL_INCLUDE_DIR="$u/include" -DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON \
  -DCMAKE_C_FLAGS="-O3 -I$u/include" -DCMAKE_CXX_FLAGS="-O3 -I$u/include"
if [ "${2:-}" = probe ]; then
    cmake --build "$dir" --target ggml -j2
    exit 0
fi
cmake --build "$dir" --target sd-cli -j3
cp "$dir/bin/sd-cli" "$1/libsdcli_gpu.so"
llvm-strip "$1/libsdcli_gpu.so"
cp -L "$t/lib/libc++_shared.so" "$1/libc++_shared.so"
llvm-readelf -d "$1/libsdcli_gpu.so" | grep NEEDED
sha256sum "$1"/*.so
