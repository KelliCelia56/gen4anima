#!/system/bin/sh
# Anima Base v1.0 or its offline Turbo v5 fusion. One private request per process.
set -eu
umask 077
: "${A:?private run directory}" "${S:?local Anima pack}" "${BIN:?native library directory}"
case "$A:$S:$BIN" in /*:/*:/*) ;; *) echo 'Use absolute paths' >&2; exit 64;; esac
V=${V:-1}
case "$V" in 0|1) ;; *) echo 'V must be 0 or 1' >&2; exit 64;; esac
[ "${W:-512}x${H:-768}" = 512x768 ] || exit 64
variant=${ANIMA_VARIANT:-base}
case "$variant" in
    base)
        M=$S
        steps=${STEPS:-20}
        cfg=${CFG:-3.5}
        turbo=0 ;;
    turbo_v5)
        M=${ANIMA_TURBO_DIR:-$(dirname "$S")/turbo_v5}
        case "$M" in /*/turbo_v5) ;; *) echo 'Invalid Turbo pack path' >&2; exit 64;; esac
        [ "$S" != "$M" ] && [ -f "$M/.ready" ] || { echo "Missing verified Turbo v5 pack" >&2; exit 66; }
        steps=4
        cfg=1.0
        turbo=1 ;;
    *) echo "Unsupported Anima variant $variant" >&2; exit 64 ;;
esac
prompt=${1:?prompt}
seed=${2:-12345}
out=${3:-$A/result.png}
neg=${NEG:-blurry, low quality, low resolution}
set --
if [ "$turbo" = 1 ]; then set -- --scheduler discrete --flow-shift 3; fi
overlap=${ANIMA_OVERLAP:-$turbo}
case "$overlap" in 0|1) ;; *) echo "Invalid ANIMA_OVERLAP" >&2; exit 64;; esac
case "$cfg" in 1|1.0|1.00) calls=1;; *) calls=2;; esac
case "$steps" in *[!0-9]*|'') exit 64;; esac
[ "$steps" -ge 1 ] && [ "$steps" -le 100 ] || exit 64
mkdir -p "$A"
cd "$A"
export ANIMA_BACKEND=qnn_w8a16 ANIMAD_NOHMX=1 ANIMAD_NOGROUPS=1 ANIMAD_NOMLOCK=1
export ANIMA_TRANSPORT=${ANIMA_TRANSPORT:-shared}
export ANIMA_CPU_LLM=${ANIMA_CPU_LLM:-$S/qwen_3_06b_base.safetensors}
export ANIMAD_HOME=$A ANIMAD_BIN=$BIN ANIMAD_CHAIN_DIR=$M ANIMA_NOPREVIEW=1
export CHAINRUN_TRACE=1 CHAINRUN_REQUIRE_BURST=1
unset SD_VAE_MODE SD_VAE_DIR SD_SERVE ANIMAD_OPPKG ANIMAD_LOWRES ANIMAD_NAG MEGA_LORA
for f in "$M/small.bin" "$S/anima.hdr" "$S/taew2_1.safetensors" "$ANIMA_CPU_LLM" \
         "$BIN/libsdcli.so" "$BIN/libanimad.so" "$BIN/libchainrun.so"; do
    [ -s "$f" ] || { echo "Missing $f" >&2; exit 66; }
done
i=0
while [ "$i" -lt 28 ]; do
    [ -s "$M/blk$i.bin" ] || { echo "Missing $M/blk$i.bin" >&2; exit 66; }
    i=$((i+1))
done
# Only the header is needed by sd-cli in extern mode. The mapped DiT data is never evaluated.
dm=$A/anima-base-v1.0.safetensors
cp "$S/anima.hdr" "$dm"
truncate -s 4182218328 "$dm"
root=$A/req
d=$root/r0
mkdir "$root"
mkdir "$d"
if [ "$V" = 1 ]; then
    export ANIMAD_VAE_BIN=${ANIMAD_VAE_BIN:-$S/vae.bin}
    [ -s "$ANIMAD_VAE_BIN" ] && [ -x "$BIN/libvaerun.so" ] || { echo "Missing VAE context or worker" >&2; exit 66; }
    unset ANIMAD_CPU_VAE
    mkdir "$d/vae"
    export SD_VAE_MODE=extern SD_VAE_DIR="$d/vae"
else
    export ANIMAD_CPU_VAE=1
    if [ "${ANIMA_DUMP_VAE:-0}" = 1 ]; then
        mkdir "$d/vae"
        export SD_VAE_MODE=dump SD_VAE_DIR="$d/vae"
    fi
fi
libs=$BIN:/system/lib64:/vendor/lib64
started=$(date +%s%3N)
echo "backend=$ANIMA_BACKEND model=anima-base-v1.0 cpu_llm=$ANIMA_CPU_LLM V=$V seed=$seed steps=$steps cfg=$cfg size=512x768 sampler=euler turbo=$turbo variant=$variant"
if [ "$turbo" = 1 ]; then echo "fused=v5 strength=1.0 scheduler=discrete flow_shift=3 small=$M/small.bin"; fi
echo "prompt=$prompt negative=$neg"
LD_LIBRARY_PATH="$libs" ADSP_LIBRARY_PATH="$BIN" "$BIN/libanimad.so" "$M/small.bin" --serve "$root" \
    </dev/null >animad.log 2>&1 &
server=$!
client=
cleanup() {
    if [ -n "$client" ]; then kill "$client" 2>/dev/null || true; wait "$client" 2>/dev/null || true; fi
    if [ -n "$server" ]; then kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
check_server() {
    if ! kill -0 "$server" 2>/dev/null; then
        rc=0; wait "$server" || rc=$?
        server=
        echo "animad stopped early rc=$rc" >&2
        tail -20 animad.log >&2
        exit 70
    fi
}
wait_loaded() {
    i=0
    until grep -q 'animad: serving' animad.log 2>/dev/null; do
        check_server
        i=$((i+1)); [ "$i" -lt 1200 ] || exit 124
        sleep .1
    done
    loaded=$(date +%s%3N)
    echo "animad pid=$server load_ms=$((loaded-started)) overlap=$overlap"
}
if [ "$overlap" = 1 ]; then
    # This route always selects CPU Qwen. Let it run while animad loads the
    # contexts. The first denoiser response still synchronizes both processes.
    touch "$d/qh.cpu"
else
    wait_loaded
fi
echo "$steps $calls" > "$d/job"
mv "$d/job" "$d/start"
client_start=$(date +%s%3N)
LD_LIBRARY_PATH="$libs" ADSP_LIBRARY_PATH="$BIN" SD_NPU_DIR="$d" SD_NPU_MODE=extern \
    SD_TE_DIR="$d" SD_TE_MODE=extern "$BIN/libsdcli.so" \
    --diffusion-model "$dm" --llm "$ANIMA_CPU_LLM" --taesd "$S/taew2_1.safetensors" \
    --mmap -t 4 -W 512 -H 768 --sampling-method euler --cfg-scale "$cfg" --steps "$steps" "$@" \
    -p "$prompt" -n "$neg" -s "$seed" -o "$out" </dev/null >sdcli.log 2>&1 &
client=$!
echo "sd-cli pid=$client start_ms=$((client_start-started))"
if [ "$overlap" = 1 ]; then wait_loaded; fi
i=0
while kill -0 "$client" 2>/dev/null; do
    check_server
    i=$((i+1)); [ "$i" -lt $((1200+steps*calls*100)) ] || exit 124
    sleep .1
done
rc=0; wait "$client" || rc=$?
client=
done_ms=$(date +%s%3N)
echo "sd-cli rc=$rc elapsed_ms=$((done_ms-client_start))"
if [ "$rc" != 0 ] || [ ! -s "$out" ] || [ ! -e "$d/finished" ]; then
    tail -18 sdcli.log >&2; tail -8 animad.log >&2
    exit 71
fi
touch "$root/quit"
rc=0; wait "$server" || rc=$?
server=
n=$(grep -c 'graphExecute block=.* rc=0x0 ' animad.log || true)
echo "animad rc=$rc graphExecute_ok=$n expected=$((steps*calls*28)) elapsed_ms=$(($(date +%s%3N)-started))"
[ "$rc" = 0 ] && [ "$n" = "$((steps*calls*28))" ] || exit 72
sha256sum "$out"
