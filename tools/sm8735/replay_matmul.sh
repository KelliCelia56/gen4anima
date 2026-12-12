#!/system/bin/sh
# Run as root with sh. Output is unique on each invocation, including failed ones.
set -eu
base=/data/local/tmp/hexanima-sm8735
cd "$base/stage-a"
run=$(mktemp -d "$PWD/results.XXXXXX")
echo "results=$run"
export ADSP_LIBRARY_PATH="$base/sdk" LD_LIBRARY_PATH="$base/sdk:/system/lib64:/vendor/lib64"
sha256sum ./matmul "$base"/sdk/* > "$run/binaries.sha256"
for shape in small mid large; do
    for dt in w8a16 w8a8; do
        cd "$run"
        mkdir "$dt-$shape"
        cd "$dt-$shape"
        echo "$dt-$shape"
        echo 'x:=x.raw' > inputs.txt
        rc=0
        DTYPE=$dt SHAPE=$shape "$base/stage-a/matmul" "$base/sdk" > create.log 2>&1 || rc=$?
        echo "create rc=$rc" > status.log
        grep -E 'graph op|graphAddNode rc=|graphFinalize rc=|setPowerConfig rc=|burst warmup=|done exit=' create.log || true
        if [ "$rc" -ne 0 ]; then tail -40 create.log; exit "$rc"; fi
        for n in 1 2; do
            start=$(date +%s%3N)
            "$base/sdk/qnn-net-run" --backend "$base/sdk/libQnnHtp.so" --retrieve_context mm.bin \
                --input_list inputs.txt --use_native_input_files --use_native_output_files \
                --perf_profile burst --output_dir "out$n" > "reload$n.log" 2>&1 < /dev/null &
            pid=$!
            wait "$pid" || rc=$?
            echo "reload$n pid=$pid rc=$rc wall_ms=$(($(date +%s%3N)-start))" >> status.log
            if [ "$rc" -ne 0 ]; then cat "reload$n.log"; exit "$rc"; fi
            cmp -s direct.raw "out$n/Result_0/y_native.raw" || rc=24
            echo "cmp$n rc=$rc" >> status.log
            if [ "$rc" -ne 0 ]; then exit "$rc"; fi
        done
        sha256sum mm.bin x.raw w.raw direct.raw out*/Result_0/*.raw > hashes.sha256
        cat status.log
    done
done
