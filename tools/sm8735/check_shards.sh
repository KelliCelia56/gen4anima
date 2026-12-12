#!/system/bin/sh
# Only exercise concurrent context loading. This intentionally aliases one validated graph.
set -eu
base=/data/local/tmp/hexanima-sm8735
cd "$base/stage-c"
dir=$(mktemp -d "$PWD/load.XXXXXX")
cd "$dir"
echo "dir=$dir"
export LD_LIBRARY_PATH="$base/sdk:/system/lib64:/vendor/lib64" ADSP_LIBRARY_PATH="$base/sdk"
export CHAINRUN_TRACE=1 CHAINRUN_REQUIRE_BURST=1
for i in $(seq 0 27); do ln -s "$1" "blk$i.bin"; done
shift
pids=""
finish() {
    for p in $pids; do
        rc=0
        kill "$p" 2>/dev/null || true
        wait "$p" || rc=$?
        echo "cleanup pid=$p rc=$rc"
    done
}
trap finish EXIT
start=$(date +%s%3N)
offset=0
for count in "$@"; do
    mkfifo "$offset.pipe"
    exec 4<>"$offset.pipe"
    "$base/stage-b/chainrun" libQnnHtp.so libQnnSystem.so . "$offset" "$count" <&4 4>&- >"$offset.log" 2>&1 &
    pid=$!
    pids="$pids $pid"
    exec 4>&-
    echo "first=$offset n=$count pid=$pid"
    limit=0
    until grep -q '^ready' "$offset.log"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            rc=0; wait "$pid" || rc=$?
            echo "failed first=$offset rc=$rc"
            tail -10 "$offset.log"
            exit 4
        fi
        limit=$((limit+1)); [ "$limit" -lt 300 ] || exit 5
        sleep .1
    done
    echo "ready first=$offset elapsed_ms=$(($(date +%s%3N)-start))"
    grep '^VmRSS:' "/proc/$pid/status" || true
    offset=$((offset+count))
done
test "$offset" -eq 28
for p in $pids; do kill -0 "$p"; done
echo "all_ready 28 contexts"
for pipe in *.pipe; do echo quit > "$pipe"; done
for p in $pids; do wait "$p"; echo "exit pid=$p rc=0"; done
pids=""
