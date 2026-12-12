#!/system/bin/sh
# Import only the D additions. Never replace files in the Base model.
set -eu
pkg=com.hexanima.npu.sm8735
cd /data/local/tmp/hexanima-sm8735/stage-d
test "$(getprop ro.product.device)" = onyx
run-as "$pkg" test -f files/common_v73/.ready
import_file() {
    src=$1 dst=$2 expected=$3
    test -f "$src" && test ! -L "$src" && test "${#expected}" = 64 || exit 65
    if ! run-as "$pkg" test -f "$dst"; then
        run-as "$pkg" sh -c 'umask 077; cat > "$1"' sh "$dst.partial" < "$src"
        got=$(run-as "$pkg" sha256sum "$dst.partial")
        test "${got%% *}" = "$expected" || exit 67
        run-as "$pkg" mv "$dst.partial" "$dst"
    fi
    got=$(run-as "$pkg" sha256sum "$dst")
    test "${got%% *}" = "$expected" || exit 68
    echo "$got"
}
run-as "$pkg" mkdir -p files/decoder_v73
import_file d1/vae.bin files/decoder_v73/vae.bin "$(awk '$2=="vae.bin"{print $1}' d1/hashes.sha256)"
case "${1:-decoder}" in
    decoder) exit 0 ;;
    turbo_v5) ;;
    *) exit 64 ;;
esac
run-as "$pkg" mkdir -p files/turbo_v5
set -- small.bin
for i in $(seq 0 27); do set -- "$@" "blk$i.bin"; done
for f in "$@"; do
    expected=$(awk -v key="$f" '$2==key{print $1}' turbo_v5.sha256)
    import_file "turbo_v5/$f" "files/turbo_v5/$f" "$expected"
done
run-as "$pkg" touch files/turbo_v5/.ready
echo "verified $# Turbo files"
