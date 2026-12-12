#!/system/bin/sh
# GPU-only, independent sd-cli. Keep the NPU extern protocol out of this process.
set -eu
umask 077
: "${A:?private job directory}" "${BIN:?native library directory}" "${S:?Anima common directory}"
G=${ANIMA_GPU_DIR:-$(dirname "$S")/gpu_anima}
case "$A:$S:$BIN:$G" in /*:/*:/*:/*) ;; *) echo "Use absolute paths" >&2; exit 64;; esac
W=${W:-512}
H=${H:-768}
case "$W:$H" in 512:768|768:1024) ;; *) echo "Unsupported test dimensions" >&2; exit 64;; esac
case "$ANIMA_BACKEND" in
    gpu_vulkan) device=Vulkan0; impl=Vulkan0;;
    gpu_opencl) device=GPUOpenCL; impl=OpenCL;;
    *) exit 64;;
esac
flash=auto
if [ "$W" = 768 ]; then flash=on,diffusion=off; fi
case "${1:-}" in load|stop|status) echo "GPU jobs are single-shot" >&2; exit 64;; esac
prompt=${1:?prompt}
seed=${2:-12345}
out=${3:-$A/result.png}
variant=${ANIMA_VARIANT:-turbo_v5}
case "$variant" in
    turbo_v5)
        steps=4 cfg=1.0
        test -s "$G/anima_turbo_4step_v5.safetensors" || exit 66
        prompt_arg="$prompt<lora:anima_turbo_4step_v5:1.0>" ;;
    fused_control) steps=4 cfg=1.0 prompt_arg=$prompt ;;
    base) steps=20 cfg=3.5 prompt_arg=$prompt ;;
    *) exit 64 ;;
esac
dm=$G/anima-base-v1.0.safetensors
if [ "$variant" = fused_control ]; then
    # Host-fused reference only. Never selected by the Activity.
    [ "$(id -u)" = 0 ] || exit 64
    dm=/data/local/tmp/hexanima-sm8735/stage-e/anima-v5-control.safetensors
fi
llm=$S/qwen_3_06b_base.safetensors
vae=$S/taew2_1.safetensors
for f in "$dm" "$llm" "$vae" "$BIN/libsdcli_gpu.so" "$G/.ready";do
    [ -f "$f" ] || { echo "Missing $f" >&2; exit 66; }
done
cache=${ANIMA_GPU_CACHE:-$A/cache}
case "$cache" in /*) ;; *) exit 64;; esac
mkdir -p "$A" "$cache/$impl"
cd "$A"
[ ! -e gpu.pid ] || { echo "Use a fresh job directory" >&2; exit 64; }
export TMPDIR="$A" HOME="$A" XDG_CACHE_HOME="$cache" GGML_OPENCL_KERNEL_CACHE_DIR="$cache/$impl"
export ANIMA_GPU_TRACE=1
unset SD_NPU_MODE SD_NPU_DIR SD_VAE_MODE SD_VAE_DIR SD_TE_MODE SD_TE_DIR SD_SERVE
ulimit -c 0
echo "backend=$ANIMA_BACKEND device=$device model=anima-base-v1.0 variant=$variant seed=$seed steps=$steps cfg=$cfg size=${W}x${H} sampler=euler shift=3"
echo "prompt=$prompt"
echo "TE=CPU DiT=$device VAE=$device tile=256x384 flash=$flash cache=$cache"
neg="blurry, low quality, low resolution"
set -- --diffusion-model "$dm" --llm "$llm" --taesd "$vae" --mmap --type f16 \
    --backend "te=cpu,diffusion=$device,vae=$device" --auto-fit off --flash-attn "$flash" --vae-tiling --vae-tile-size 256x384 \
    --lora-model-dir "$G" --lora-apply-mode at_runtime \
    --verbose -t 4 -W "$W" -H "$H" --sampling-method euler --cfg-scale "$cfg" --steps "$steps" \
    --scheduler discrete --flow-shift 3 -p "$prompt_arg" -n "$neg" -s "$seed" -o "$out"
printf '%s\n' "$BIN/libsdcli_gpu.so" "$@" > args.txt
start=$(date +%s%3N)
LD_LIBRARY_PATH="$BIN:/system/lib64:/vendor/lib64" "$BIN/libsdcli_gpu.so" "$@" </dev/null >sdcli.log 2>&1 &
child=$!
trap 'kill "$child" 2>/dev/null || true' INT TERM
echo "$child" >gpu.pid
echo "sd-cli pid=$child"
rc=0
wait "$child" || rc=$?
trap - INT TERM
echo "$rc" >gpu.exit
echo "sd-cli rc=$rc elapsed_ms=$(($(date +%s%3N)-start))"
if [ "$rc" -ne 0 ]; then tail -20 sdcli.log | cut -c1-240; exit "$rc"; fi
test -s "$out" || exit 71
if [ "$variant" = turbo_v5 ]; then
    grep -q '(1347 / 1347) LoRA tensors have been applied' sdcli.log &&
        grep -q 'E_COVERAGE total=1347 used=1347 skipped=0 multiplier=1' sdcli.log &&
        [ "$(grep -c '^E_APPLIED .*\.final_layer\.linear\.weight\.' sdcli.log)" = 3 ] || { echo "Incomplete v5 coverage" >&2; exit 73; }
fi
# Ignore benchmark graphs used for flash attention selection. Check the actual
# Anima feed-forward dimensions on every step and the TAEW dispatches.
tokens=$((W*H/256))
expected=$steps
if [ "$variant" = base ]; then expected=$((steps*2)); fi
awk -v gpu="$impl" -v n="$tokens" -v expect="$expected" -v variant="$variant" '
    /get_learned_condition completed/{phase=1}
    /sampling completed/{phase=2}
    /E_GRAPH backend=/ && phase {
        if (!index($0,"E_GRAPH backend="gpu" ")) bad=1
        if (phase==1) {
            if (variant=="turbo_v5") {
                # Depending on available memory, each step can be a single
                # graph or input + 28 individual blocks + output projection.
                if (index($0,"max_mnk="n",8192,2048") && /matmul=52 flash=0 /) {
                    if (!splitStep || ++blocks>28) bad=1
                } else if (index($0,"max_mnk="n",8192,2048") &&
                           /matmul=(1549 flash=0|1413 flash=68) /) {
                    if (splitStep) bad=1
                    dit++
                } else if (/matmul=88 flash=0 / && index($0,"max_mnk="n",2048,")) {
                    if (splitStep) bad=1
                    splitStep=1
                    blocks=0
                } else if (/matmul=5 flash=0 / && index($0,"max_mnk="n",64,2048")) {
                    if (!splitStep || blocks!=28) bad=1
                    splitStep=0
                    dit++
                } else bad=1
            } else if (index($0,"max_mnk="n",8192,2048")) dit++
        }
        if (phase==2 && /matmul=[1-9]/) vae++
    }
    END{exit (bad || splitStep || dit!=expect || !vae)}
' sdcli.log || { echo "GPU dispatch check failed" >&2; exit 72; }
sha256sum "$out"
