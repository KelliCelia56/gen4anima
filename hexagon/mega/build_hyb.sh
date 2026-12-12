#!/bin/bash
# libmega_skel.so for Hexagon v73+ chips (Snapdragon 8 Gen 2 / 3 / Elite: V73, V75, V79): all kernel code is compiled for v69 exactly like the v69 skel (the v79 compiler changes the qfloat code and breaks softmax, the v69 code runs unchanged on these DSPs),
# only the HMX drain (hmxacc.S, hmxv73.c) is built for v73. Generate matching RPC code here.
set -euo pipefail
cd "$(dirname "$0")"
S=${HEXAGON_SDK_ROOT:?Set HEXAGON_SDK_ROOT to the absolute 6.7.0.0 SDK directory}
T=${HEXAGON_TOOLS_ROOT:-$S/tools/HEXAGON_Tools/21.0.04/Tools}
Q=${QHL_HMX_ROOT:-$S/libs/qhl_hmx}
qaic=${QAIC:-$S/ipc/fastrpc/qaic/Ubuntu/qaic}
if [[ ! -x "$qaic" && -z "${QAIC:-}" ]]; then qaic=$S/ipc/fastrpc/qaic/bin/qaic; fi
export LD_LIBRARY_PATH="$T/lib:$T/lib/QCLD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p out out_hyb
rpc=(-I"$S/incs/stddef" -I"$S/incs" -I"$S/ipc/fastrpc/incs")
"$qaic" -mdll "${rpc[@]}" mega.idl -o out
inc=("${rpc[@]}" -I"$S/rtos/qurt/computev69/include/qurt" -I"$S/rtos/qurt/computev69/include/posix"
     -Iout -I"$Q/inc/qhblas_hmx" -I"$S/libs/qhl_hvx/inc/internal" -I"$S/utils/examples")
objects=()
for f in mega_imp.c gemm.c stream.c copybw.c powermax.c kern.c ktest.c pool.c gemm2.c gtest.c blk.c out/mega_skel.c "$Q"/src/qhblas_hmx/*.c "$Q"/src/qhblas_hmx/*.S hmx8.S hmxacc.S hmxv73.c; do
  A=69; case $f in hmxacc.S|hmxv73.c) A=73;; esac
  obj="out_hyb/${f##*/}.o"
  "$T/bin/hexagon-clang" -G0 -mv$A -mhvx -mhvx-length=128B -mhmx -O2 -fPIC -DUSE_OS_QURT -D_HAS_EXCEPTIONS=0 -w "${inc[@]}" -c "$f" -o "$obj"
  objects+=("$obj")
done
"$T/bin/hexagon-clang" -G0 -mv69 -shared -fPIC -Wl,-Bsymbolic -nodefaultlibs -o out_hyb/libmega_skel.so "${objects[@]}" -Wl,--start-group "$T/target/hexagon/lib/v69/G0/pic/libgcc.a" -Wl,--end-group
ls -la out_hyb/libmega_skel.so
