#!/system/bin/sh
# Replay the saved velocity trajectory and run three fresh samplings. Do not modify the C pack.
set -eu
base=/data/local/tmp/hexanima-sm8735
cd "$base/stage-d"
export S=/data/user/0/com.hexanima.npu.sm8735/files/common_v73
export BIN=$PWD/bin V=0 ANIMA_DUMP_VAE=1 ANIMA_BACKEND=qnn_w8a16
c=$base/stage-c/cli-13356b31
z=$PWD/d1/fox
mkdir -p "$z"
for i in $(seq 0 39); do
    cp "$c/req/r0/out_$i.bin" "$z/"
    touch "$z/out_$i.bin.done"
done
touch "$z/qh.cpu"
LD_LIBRARY_PATH="$BIN:/system/lib64:/vendor/lib64" SD_NPU_DIR="$z" SD_NPU_MODE=extern SD_TE_DIR="$z" \
    SD_TE_MODE=extern SD_VAE_DIR="$z" SD_VAE_MODE=dump "$BIN/libsdcli.so" \
    --diffusion-model "$c/anima-base-v1.0.safetensors" --llm "$S/qwen_3_06b_base.safetensors" \
    --taesd "$S/taew2_1.safetensors" --mmap -t 4 -W 512 -H 768 --sampling-method euler --cfg-scale 3.5 \
    --steps 20 -p "a red fox sitting under a pine tree, snow, soft sunlight, anime illustration" \
    -n "blurry, low quality, low resolution" -s 12345 -o "$z/result.png" </dev/null >"$z/sdcli.log" 2>&1
cmp "$c/result.png" "$z/result.png"
for i in $(seq 0 39); do cmp "$c/req/r0/x_$i.bin" "$z/x_$i.bin"; done
echo "fox 40 latents + PNG identical rc=0"
sha256sum "$z/result.png" "$z/z.bin" "$z/vae_ref.bin"
sample() {
    export A="$PWD/d1/$1" STEPS=8 CFG=1
    mkdir "$A"
    sh ./anima_v73.sh "$2" "$3" > "$A/job.log" 2>&1
    echo "$1 CPU decode rc=0"
    cp "$A/req/r0/vae/"* "$A/"
    sha256sum "$A/result.png" "$A/z.bin" "$A/vae_ref.bin"
}
sample boat "a blue sailboat on a calm lake at sunset, mountains, watercolor illustration" 24680
sample city "night city skyline, illuminated skyscrapers, rain reflections, anime illustration" 8877
sample flower "bright yellow sunflowers in a blue ceramic vase, morning sunlight, anime illustration" 455
