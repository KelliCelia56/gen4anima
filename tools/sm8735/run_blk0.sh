#!/system/bin/sh
# Run in a fresh test directory with blk0.bin and five named input folders.
set -eu
base=/data/local/tmp/hexanima-sm8735
case "$PWD" in
    "$base"/stage-b/test.*) cmd="$base/stage-b/chainrun"; sdk="$base/sdk";;
    "$base"/stage-d/test.*) cmd="$base/stage-d/bin/libchainrun.so"; sdk="$base/stage-d/bin";;
    *) exit 2 ;;
esac
mkdir outputs
export LD_LIBRARY_PATH="$sdk:/system/lib64:/vendor/lib64" ADSP_LIBRARY_PATH="$sdk"
export CHAINRUN_TRACE=1 CHAINRUN_REQUIRE_BURST=1
command_row() {
    echo "run $1/x.raw $1/emb.raw $1/lora.raw $1/ctx.raw outputs/$2.raw"
}
execute() {
    label=$1
    shift
    start=$(date +%s%3N)
    rc=0
    "$cmd" libQnnHtp.so libQnnSystem.so "$@" . 0 1 \
        < "$label.in" > "$label.log" 2>&1 &
    pid=$!
    wait "$pid" || rc=$?
    echo "$label pid=$pid rc=$rc wall_ms=$(($(date +%s%3N)-start))" | tee -a status.log
    cat "$label.log"
    if [ "$rc" -ne 0 ]; then exit "$rc"; fi
    if grep -q '^error' "$label.log"; then exit 4; fi
}
sha256sum "$cmd" "$sdk"/libQnn*.so blk0.bin > binaries.sha256
{
    for i in 1 2 3; do command_row cal0 warm; done
    for i in 1 2 3 4 5 6 7 8 9 10 11; do command_row cal0 cal0; done
    for name in cal1 cal2 cal3 hold0; do command_row "$name" "$name"; done
    echo quit
} > main.in
execute main
{ command_row cal0 repeat; echo quit; } > reload.in
execute reload -
sha256sum outputs/*.raw > hashes.sha256
cmp outputs/warm.raw outputs/cal0.raw
cmp outputs/repeat.raw outputs/cal0.raw
echo 'warm/main/reload identical' | tee -a status.log
