#!/system/bin/sh
# Run after CLI acceptance and installing the isolated debug APK.
# Stream only the current Stage C model into the app as the app UID. No chmod on app data.
# Drop each redundant CLI staging copy only after comparing its digest and the D: manifest.
set -eu
pkg=com.hexanima.npu.sm8735
base=/data/local/tmp/hexanima-sm8735/stage-c
cd "$base/pack"
test "$(getprop ro.product.device)" = onyx
run-as "$pkg" id
run-as "$pkg" mkdir -p files/common_v73
dst=files/common_v73
set -- anima.hdr small.bin taew2_1.safetensors qwen_3_06b_base.safetensors
for i in $(seq 0 27); do set -- "$@" "blk$i.bin"; done
for f in "$@"; do
    expected=$(awk -v key="$f" '$2==key {print $1}' ../pack.sha256)
    [ "${#expected}" = 64 ] || exit 65
    if ! run-as "$pkg" test -f "$dst/$f"; then
        [ -f "$f" ] && [ ! -L "$f" ] || exit 66
        run-as "$pkg" sh -c 'umask 077; cat >"$1"' sh "$dst/$f.partial" < "$f"
        got=$(run-as "$pkg" sha256sum "$dst/$f.partial")
        [ "${got%% *}" = "$expected" ] || exit 67
        run-as "$pkg" mv "$dst/$f.partial" "$dst/$f"
    fi
    got=$(run-as "$pkg" sha256sum "$dst/$f")
    [ "${got%% *}" = "$expected" ] || { echo "mismatch $f"; exit 68; }
    echo "$got"
    if [ -f "$f" ]; then
        original=$(sha256sum "$f")
        [ "${original%% *}" = "$expected" ] && [ ! -L "$f" ] || exit 69
        rm "$f"
    fi
done
run-as "$pkg" touch "$dst/.ready"
echo "verified $# files"
