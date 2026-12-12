#!/bin/bash
# Run from WSL. All code in this control, including the SDK's raw GEMM, targets V73.
set -euo pipefail
cd "$(dirname "$0")/../.."
S=${HEXAGON_SDK_ROOT:?Set HEXAGON_SDK_ROOT}
T=${HEXAGON_TOOLS_ROOT:-$S/tools/HEXAGON_Tools/21.0.04/Tools}
Q=${QHL_HMX_ROOT:-$S/libs/qhl_hmx}
export LD_LIBRARY_PATH="$T/lib:$T/lib/QCLD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
out=work/sm8735/hfcheck
mkdir -p "$out"
inc=(-I"$S/incs/stddef" -I"$S/incs" -I"$S/ipc/fastrpc/incs")
"${QAIC:-$S/ipc/fastrpc/qaic/Ubuntu/qaic}" -mdll "${inc[@]}" tools/sm8735/hfcheck.idl -o "$out"
"$T/bin/hexagon-clang" -G0 -mv73 -mhvx -mhvx-length=128B -mhmx -O2 -fPIC -DUSE_OS_QURT \
    "${inc[@]}" -I"$S/rtos/qurt/computev73/include/qurt" -I"$S/rtos/qurt/computev73/include/posix" \
    -I"$Q/inc/qhblas_hmx" -I"$out" tools/sm8735/hfcheck.c "$out/hfcheck_skel.c" \
    "$Q/src/qhblas_hmx/qhblas_hmx_matrix_matrix_mpy_hf_sm.S" hexagon/mega/hmxacc.S \
    -shared -Wl,-Bsymbolic -nodefaultlibs "$T/target/hexagon/lib/v73/G0/pic/libgcc.a" \
    -o "$out/libhfcheck_skel.so"
"$T/bin/hexagon-readelf" -h "$out/libhfcheck_skel.so" | grep -E 'Machine|Flags'
sha256sum "$out/libhfcheck_skel.so"
