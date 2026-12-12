"""Replay the four real Stage B Euler states through the CPU model for per-block calibration."""
import argparse
from pathlib import Path
import time
import torch
import numpy as np
from safetensors import safe_open
from anima_b_ref import D, T, BASE, block, image_rope, velocity


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('models', type=Path)
    parser.add_argument('samples', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    start = time.perf_counter()
    rope = image_rope()
    ys = []
    for i in range(4):
        folder = args.samples / f"cal{i}"
        def rd(key, rows):
            return torch.from_numpy(np.fromfile(folder / (key+'.raw'), '<f4').reshape(rows, -1)).T.contiguous()
        ys.append((rd('ref',D), rd('emb',D), rd('lora',3*D), rd('ctx',1024)))
    args.out.mkdir(exist_ok=True, parents=True)
    with safe_open(args.models / BASE, framework="pt") as f:
        for j in range(1,29):
            dest = args.out / str(j)
            dest.mkdir(exist_ok=True)
            for i, (x, emb, lora, ctx) in enumerate(ys):
                if not torch.isfinite(x).all() or not x.any():
                    raise ValueError((i,j))
                x.T.contiguous().numpy().tofile(dest / f"cal{i}.raw")
            (dest / "ready").write_text("4\n")
            print(f"inputs for layer {j} saved, elapsed={time.perf_counter()-start:.2f}s", flush=True)
            for i, (x, emb, lora, ctx) in enumerate(ys):
                if j == 28:
                    velocity(f, x, emb, lora).numpy().tofile(dest / f"velocity{i}.raw")
                else:
                    ys[i] = (block(f,j,x,emb,lora,ctx,rope),emb,lora,ctx)


if __name__ == '__main__':
    main()
