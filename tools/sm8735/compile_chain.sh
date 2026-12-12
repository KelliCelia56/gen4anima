#!/usr/bin/env bash
# Run under Linux with the Stage B environment. Separate temporary workspaces per worker.
set -euo pipefail
: "${QNN_SDK_ROOT:?}"
b=$(realpath "$1")
c=$(realpath "$2")
libs=$QNN_SDK_ROOT/lib/x86_64-linux-clang
mkdir -p "$c/blocks" "$c/build"
scratch=$(mktemp -d /tmp/hexanima-chain.XXXXXXXX)
export TMPDIR=$scratch
cd "$scratch"
timed(){
    local label=$1 start rc=0
    shift
    start=$(date +%s%3N)
    printf '%q ' "$@" >> "$log/commands.log"
    printf '\n' >> "$log/commands.log"
    "$@" > "$log/$label.log" 2>&1 || rc=$?
    echo "$name $label rc=$rc wall_ms=$(($(date +%s%3N)-start))" | tee -a "$log/status.log"
    if ((rc)); then tail -20 "$log/$label.log"; exit "$rc"; fi
}
for j in $(seq "${3:-1}" "${5:-1}" "${4:-27}"); do
    (( j >= 0 && j <= 27 ))
    name=blk$j
    if [[ -s $c/blocks/$name.bin && -s $c/build/$name/hashes.sha256 ]]; then continue; fi
    log=$c/build/$name
    mkdir -p "$log"
    echo "$(date -Is) dir=$scratch $name" | tee -a "$log/status.log"
    test -s "$c/cal/$j/ready"
    cp "$c/onnx/$name.onnx" .
    timed convert qairt-converter --input_network "$name.onnx" --output_path "$name.dlc" \
        --onnx_skip_simplification --preserve_io_datatype
    : > calibration.txt
    count=$(tr -d '\r\n' < "$c/cal/$j/ready")
    [[ $count =~ ^[1-9][0-9]*$ ]]
    for ((i=0; i<count; i++)); do
        d=$b/samples/cal$i
        printf 'x:=%s/cal/%s/cal%s.raw emb:=%s/emb.raw lora:=%s/lora.raw ctx:=%s/ctx.raw\n' \
            "$c" "$j" "$i" "$d" "$d" "$d" >> calibration.txt
    done
    cp calibration.txt "$log/"
    timed quantize qairt-quantizer --input_dlc "$name.dlc" --output_dlc "${name}_w8a16.dlc" \
        --input_list calibration.txt --weights_bitwidth 8 --act_bitwidth 16 --bias_bitwidth 32 \
        --use_per_channel_quantization
    cat > htp.json <<EOF
{"graphs":[{"vtcm_mb":8,"graph_names":["$name"],"O":3.0}],"devices":[{"dsp_arch":"v73","soc_model":85,"cores":[{"perf_profile":"burst","rpc_control_latency":100}]}]}
EOF
    printf '{"backend_extensions":{"shared_library_path":"%s/libQnnHtpNetRunExtensions.so","config_file_path":"%s/htp.json"}}\n' \
        "$libs" "$PWD" > backend.json
    cp htp.json backend.json "$log/"
    timed context qnn-context-binary-generator --backend "$libs/libQnnHtp.so" \
        --model "$libs/libQnnModelDlc.so" --dlc_path "${name}_w8a16.dlc" \
        --binary_file "$name" --output_dir "$PWD" --config_file backend.json --log_level info
    test -s "$name.bin"
    sha256sum "$name.onnx" "$name.dlc" "${name}_w8a16.dlc" "$name.bin" > "$log/hashes.sha256"
    cp "$name.bin" "$c/blocks/$name.tmp"
    mv "$c/blocks/$name.tmp" "$c/blocks/$name.bin"
    rm -f "$name.onnx" "$name.dlc" "${name}_w8a16.dlc" "$name.bin"
done
rm -f calibration.txt backend.json htp.json
# QAIRT leaves empty output and Python temporary directories.
for tmp in "$scratch"/tmp* "$scratch/output"; do
    if [[ -d $tmp ]]; then rmdir "$tmp" || true; fi
done
rmdir "$scratch" || true
