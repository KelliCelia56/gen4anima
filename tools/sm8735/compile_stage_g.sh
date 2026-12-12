#!/usr/bin/env bash
# QNN_SDK_ROOT and Linux environment as in Stage B. One graph per directory.
set -euo pipefail
cd "$1"
name=$2
libs=$QNN_SDK_ROOT/lib/x86_64-linux-clang
export TMPDIR=$(mktemp -d /tmp/gen4anima.XXXXXX)
timed() {
    local stage=$1 rc=0 start=$(date +%s%3N)
    shift
    printf '%q ' "$@" >>commands.log; echo >> commands.log
    "$@" > "$stage.log" 2>&1 || rc=$?
    echo "$name $stage rc=$rc ms=$(($(date +%s%3N)-start))" | tee -a status.log
    if ((rc)); then tail -12 "$stage.log"; exit "$rc"; fi
}
test -s calibration.txt
timed convert qairt-converter --input_network "$name.onnx" --output_path "$name.dlc" --onnx_skip_simplification
timed quantize qairt-quantizer --input_dlc "$name.dlc" --output_dlc quant.dlc \
    --input_list calibration.txt --weights_bitwidth 8 --act_bitwidth 16 --bias_bitwidth 32 --use_per_channel_quantization
cat > htp.json <<EOF
{"graphs":[{"vtcm_mb":8,"graph_names":["$name"],"O":3.0}],"devices":[{"dsp_arch":"v73","soc_model":85,"cores":[{"perf_profile":"burst","rpc_control_latency":100}]}]}
EOF
printf '{"backend_extensions":{"shared_library_path":"%s/libQnnHtpNetRunExtensions.so","config_file_path":"%s/htp.json"}}\n' "$libs" "$PWD" > backend.json
timed context qnn-context-binary-generator --backend "$libs/libQnnHtp.so" --model "$libs/libQnnModelDlc.so" \
    --dlc_path quant.dlc --binary_file "$name" --output_dir "$PWD" --config_file backend.json --log_level info
sha256sum "$name.onnx" "$name.dlc" quant.dlc "$name.bin" >hashes.sha256
