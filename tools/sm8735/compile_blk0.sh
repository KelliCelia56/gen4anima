#!/usr/bin/env bash
# Run in the activated QAIRT 2.51 Linux environment. No device operations here.
# BLK0_IO=fp32 reproduces the graph-internal Convert refusal on SM8735.
set -eu
: "${QNN_SDK_ROOT:?set QNN_SDK_ROOT to QAIRT 2.51}"
work=$(realpath "$1")
run=$(realpath -m "$2")
mkdir -p "$run"
cd "$run"
libs=$QNN_SDK_ROOT/lib/x86_64-linux-clang
timed() {
    local label=$1 rc=0 start
    shift
    start=$(date +%s%3N)
    printf '%q ' "$@" >> commands.log
    printf '\n' >> commands.log
    "$@" > "$label.log" 2>&1 || rc=$?
    echo "$label rc=$rc wall_ms=$(($(date +%s%3N)-start))" | tee -a status.log
    if [ "$rc" -ne 0 ]; then tail -25 "$label.log"; exit "$rc"; fi
}
case "${3:-all}" in
  all|convert)
    timed convert qairt-converter --input_network "$work/blk0.onnx" --output_path blk0.dlc \
        --onnx_skip_simplification --preserve_io_datatype
    [ "${3:-all}" != convert ] || exit 0
    ;&
  quantize)
    : > calibration.txt
    for i in 0 1 2 3; do
        d=$work/samples/cal$i
        for name in x emb lora ctx; do test -s "$d/$name.raw"; done
        printf 'x:=%s/x.raw emb:=%s/emb.raw lora:=%s/lora.raw ctx:=%s/ctx.raw\n' \
               "$d" "$d" "$d" "$d" >> calibration.txt
    done
    io=()
    case "${BLK0_IO:-native}" in
      native) ;;
      fp32) io=(--preserve_io_datatype) ;;
      *) exit 2 ;;
    esac
    timed quantize qairt-quantizer --input_dlc blk0.dlc --output_dlc blk0_w8a16.dlc \
        --input_list calibration.txt --weights_bitwidth 8 --act_bitwidth 16 --bias_bitwidth 32 \
        --use_per_channel_quantization "${io[@]}"
    [ "${3:-all}" != quantize ] || exit 0
    ;&
  context)
    cat > htp.json <<'EOF'
{"graphs":[{"vtcm_mb":8,"graph_names":["blk0"],"O":3.0}],"devices":[{"dsp_arch":"v73","soc_model":85,"cores":[{"perf_profile":"burst","rpc_control_latency":100}]}]}
EOF
    # QAIRT can infer v73 directly from SoC 85. This avoids the generic arch default warning.
    if [ "${SOC_ONLY:-0}" = 1 ]; then sed -i 's/"dsp_arch":"v73",//' htp.json; fi
    printf '{"backend_extensions":{"shared_library_path":"%s/libQnnHtpNetRunExtensions.so","config_file_path":"%s/htp.json"}}\n' \
            "$libs" "$PWD" > backend.json
    timed context qnn-context-binary-generator --backend "$libs/libQnnHtp.so" \
        --model "$libs/libQnnModelDlc.so" --dlc_path blk0_w8a16.dlc \
        --binary_file blk0 --output_dir "$PWD" --config_file backend.json --log_level info
    test -s blk0.bin
    sha256sum "$work/blk0.onnx" blk0.dlc blk0_w8a16.dlc blk0.bin | tee hashes.sha256
    ;;
  *) exit 2 ;;
esac
