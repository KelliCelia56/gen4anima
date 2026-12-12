#!/usr/bin/env bash
# Prepare a one-invocation-per-image sd-cli for CPU Qwen, Euler and CPU/external TAEW.
# The long-lived process which owns the 28 contexts is animad --serve.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
c=$(realpath "$1")
cd "$c"
sha256sum -c <<'EOF'
5598d3f79ab322a9175a9cb57065962e5bf81c53bd594f4cd7c2c02c963d06d2  stable-diffusion.cpp.tar.gz
cf93f23a319878860b808e9ef8379a83e107de82ba893e1956a8362161a3e4b3  ggml.tar.gz
EOF
src=$(mktemp -d /tmp/sd8735.XXXXXX)
echo "$src" > sd-src.path
tar -xzf stable-diffusion.cpp.tar.gz --strip-components 1 --exclude='*/assets/*' --exclude='*/docs/*' -C "$src"
mkdir -p "$src/ggml"
tar -xzf ggml.tar.gz --strip-components 1 -C "$src/ggml"
cd "$src"
# In 984eb068 the two context lines after AnimaRunner changed (PECache).
# Replace just those two context lines.
sed -e 's/\r$//' -e '/^     struct AnimaRunner : public DiffusionModelRunner {/,+2{ s/^     public:$/         sd::PECache pe_cache_;/; s/^         std::vector<float> image_pe_vec;$/ /; }' \
    "$repo/patches/sd-npu-hook.patch" | patch --batch --fuzz=0 -p3
patch --batch --fuzz=0 -p3 < "$repo/patches/sd-te-hook.patch"
patch --batch --fuzz=0 -p3 < "$repo/patches/sd-vae-hook.patch"
grep -q 'SD_VAE_MODE' src/model/vae/tae.hpp
grep -q 'namespace npu_hook' src/model/diffusion/anima.hpp
grep -q 'qh.cpu' src/conditioning/conditioner.hpp
tar --exclude='*.orig' -czf "$c/sd-arm.tar.gz" .
sha256sum "$c/sd-arm.tar.gz"
