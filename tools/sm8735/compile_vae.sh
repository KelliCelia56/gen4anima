#!/usr/bin/env bash
set -euo pipefail
cd "$1"
libs=$QNN_SDK_ROOT/lib/x86_64-linux-clang
timed(){
    local phase=$1 rc=0 start=$(date +%s%3N)
    shift
    printf '%q ' "$@" >> commands.log; echo >> commands.log
    "$@" > "$phase.log" 2>&1 || rc=$?
    echo "$phase rc=$rc wall_ms=$(($(date +%s%3N)-start))" | tee -a status.log
    if ((rc)); then tail -20 "$phase.log"; exit "$rc"; fi
}
timed convert qairt-converter --input_network vae.onnx --output_path vae.dlc --preserve_io_datatype
: > calibration.txt
for f in fox boat city; do
    test "$(stat -c%s "$f/z.bin")" = 393216
    echo "z:=$PWD/$f/z.bin" >> calibration.txt
done
timed quantize qairt-quantizer --input_dlc vae.dlc --output_dlc vae_w8a16.dlc \
    --input_list calibration.txt --weights_bitwidth 8 --act_bitwidth 16 --bias_bitwidth 32 --use_per_channel_quantization
cat > htp.json <<'EOF'
{"graphs":[{"vtcm_mb":8,"graph_names":["vae"],"O":3.0}],"devices":[{"dsp_arch":"v73","soc_model":85,"cores":[{"perf_profile":"burst","rpc_control_latency":100}]}]}
EOF
printf '{"backend_extensions":{"shared_library_path":"%s/libQnnHtpNetRunExtensions.so","config_file_path":"%s/htp.json"}}\n' "$libs" "$PWD" > backend.json
timed context qnn-context-binary-generator --backend "$libs/libQnnHtp.so" --model "$libs/libQnnModelDlc.so" \
    --dlc_path vae_w8a16.dlc --binary_file vae --output_dir "$PWD" --config_file backend.json --log_level info
sha256sum vae.onnx vae.dlc vae_w8a16.dlc vae.bin | tee hashes.sha256
