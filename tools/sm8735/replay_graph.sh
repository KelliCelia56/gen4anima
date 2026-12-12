#!/system/bin/sh
# Run after stage_probes.ps1 -Stage Qnn. Keep each result in a fresh directory.
set -eu
cd /data/local/tmp/hexanima-sm8735
base=$PWD
case "${1:-}" in int8|uint8|fp16) export DTYPE=$1 ;; *) exit 2 ;; esac
dir=$(mktemp -d "$base/replay-$DTYPE.XXXXXX")
cd "$dir"
echo "results=$dir"
export ADSP_LIBRARY_PATH="$base/sdk" LD_LIBRARY_PATH="$base/sdk:/system/lib64:/vendor/lib64"
echo 'x:=x.raw y:=y.raw' > inputs.txt
rc=0
"$base/graph" "$base/sdk" > create.log 2>&1 || rc=$?
grep -E 'rc=0x|SocModel|compare n=|context bytes=|done exit=' create.log || true
# Even on a numeric mismatch (23), check the serialized graph in two new processes.
case "$rc" in 0|23) ;; *) exit "$rc" ;; esac
for n in 1 2; do
    "$base/sdk/qnn-net-run" --backend "$base/sdk/libQnnHtp.so" --retrieve_context add.bin \
        --input_list inputs.txt --use_native_input_files --use_native_output_files --output_dir "out$n"
    cmp -s direct.raw "out$n/Result_0/sum_native.raw" || rc=24
done
sha256sum add.bin cpu.raw direct.raw out*/Result_0/*.raw
exit "$rc"
