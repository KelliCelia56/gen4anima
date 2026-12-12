"""FP32 oracle on real sd-cli noise and sigma. No quantized activations are used as reference."""
import argparse
from pathlib import Path
import time
import torch
import numpy as np
from safetensors import safe_open
from anima_b_ref import BASE, image_rope, context, prelude, block, velocity


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path)
    ap.add_argument("request", type=Path, help="sd-cli inputs and animad output directory")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--prompt", default="a red fox sitting under a pine tree, snow, soft sunlight, anime illustration")
    ap.add_argument("--ref-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    start = time.perf_counter()
    i = args.index
    def rd(key):
        return np.fromfile(args.request / f"{key}_{i}.bin", "<f4")
    latent = torch.from_numpy(rd("x").reshape(16,96,64))
    sigma = rd("t").item()
    with safe_open(args.models / BASE, framework="pt") as f:
        ctx = context(args.models, f, args.prompt)
        x, emb, lora = prelude(f, latent, sigma)
        rope = image_rope()
        for j in range(28):
            x = block(f, j, x, emb, lora, ctx, rope)
            if (j+1) % 7 == 0:
                print(j+1, time.perf_counter()-start, flush=True)
        expected = velocity(f, x, emb, lora).numpy().flatten()
    assert np.isfinite(expected).all() and expected.any()
    print("sigma", sigma, "elements", expected.size, "norm",np.linalg.norm(expected))
    expected.tofile(args.request / f"reference_{i}.raw")
    if not args.ref_only:
        actual = rd("out")
        assert actual.size == expected.size and np.isfinite(actual).all() and actual.any()
        print("velocity relL2", np.linalg.norm(actual-expected)/np.linalg.norm(expected),
              "cos", actual@expected/(np.linalg.norm(actual)*np.linalg.norm(expected)))


if __name__ == "__main__":
    main()
