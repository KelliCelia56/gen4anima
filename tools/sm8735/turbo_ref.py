"""Generate real 4-step CFG=1 Euler activations for the v5 DiT calibration."""
from pathlib import Path
import argparse
import json
import os
import shutil
import time

import numpy as np
from PIL import Image
import torch
from safetensors import safe_open
import anima_b_ref as model
from lora_merge import Merge, TorchWeights

PROMPTS = [
    (model.PROMPT, 12345),
    (model.HOLDOUT, 24680),
    ("night city skyline, illuminated skyscrapers, rain reflections, anime illustration", 8877),
]
HOLDOUT = "bright yellow sunflowers in a blue ceramic vase, morning sunlight, anime illustration"


def read(folder, name):
    return np.fromfile(folder / (name+".bin"), "<f4")


def verify_schedule(root):
    s = np.array([read(root,f"t_{i}").item() for i in range(4)] + [0.])
    t = np.linspace(1,.001,4)
    delta = abs(s[:-1] - 3*t/(1+2*t)).max()
    print("sd-cli sigma",s,"flow shift=3 maxabs",delta)
    if delta > 2e-7:
        raise ValueError("sd-cli scheduler mismatch")
    for i in range(4):
        x = read(root,f"x_{i}") + (s[i+1]-s[i])*read(root,f"out_{i}")
        ref = read(root,f"x_{i+1}" if i < 3 else "vae/z")
        err = np.linalg.norm(x-ref)/np.linalg.norm(ref)
        print("sd-cli Euler",i,"relL2",err)
        if not err < 1e-6:
            raise ValueError("Euler or TAE latent mismatch")
    return s


@torch.inference_mode()
def run(args):
    os.environ["MODELS"] = str(args.models.resolve())
    import taehv_torch as vae
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    out = args.out
    schedule = out/"schedule"/"r0"
    sigmas = verify_schedule(schedule)
    for name in ("x_0.bin","t_0.bin"):
        shutil.copyfile(schedule/name, out/name)
    rope = model.image_rope()
    for j in range(28):
        (out/"cal"/str(j)).mkdir(exist_ok=True,parents=True)
    merge = Merge(args.models/model.BASE,args.lora)
    start = time.perf_counter()
    with safe_open(args.models/model.BASE,framework="pt") as stream:
        f = TorchWeights(stream,merge)
        for pi in range(args.start,args.stop):
            hold = pi == len(PROMPTS)
            prompt,seed = (HOLDOUT,455) if hold else PROMPTS[pi]
            ctx = model.context(args.models,f,prompt)
            z = (torch.from_numpy(read(schedule,"x_0").reshape(16,96,64)) if pi==0 else
                 torch.randn(16,96,64,generator=torch.Generator().manual_seed(seed)))
            for i, sigma in enumerate(sigmas[:-1]):
                name = "hold0" if hold else f"cal{4*pi+i}"
                folder = out/"samples"/name
                x, emb, lora = model.prelude(f,z,float(sigma))
                for j in range(28):
                    if not hold:
                        x.T.contiguous().numpy().tofile(out/"cal"/str(j)/(name+".raw"))
                    y = model.block(f,j,x,emb,lora,ctx,rope)
                    if j == 0:
                        model.dump(folder,x,emb,lora,ctx,y)
                        (folder/"input.json").write_text(json.dumps(dict(prompt=prompt,seed=seed,
                            step=i,sigma=sigma,steps=4,cfg=1,shift=3,sampler="euler",turbo="v5"),indent=2))
                        if hold:
                            break
                    x = y
                    if j%7==6:
                        print(name,"block",j,"elapsed",round(time.perf_counter()-start,2),flush=True)
                if hold:
                    break
                v = model.velocity(f,x,emb,lora)
                if not torch.isfinite(v).all() or not v.any():
                    raise ValueError(f"invalid velocity {name}")
                if pi==0:
                    v.numpy().tofile(out/f"reference_{i}.raw")
                z = z + float(sigmas[i+1]-sigma)*v
                print(name,"sigma",sigma,"velocity",v.norm().item(),"latent std",z.std().item(),flush=True)
            if not hold:
                merge.audit()
                z.numpy().tofile(out/f"z{pi}.raw")
                img = vae.decode(vae.load(),z[None])[0]
                rgb = (img.clamp(0,1)*255).round().byte().permute(1,2,0).numpy()
                if not np.isfinite(img.numpy()).all() or not rgb.std()>1:
                    raise ValueError("invalid reference decode")
                Image.fromarray(rgb).save(out/f"ref{pi}.png")
                print("decoded",pi,"RGB mean",rgb.mean((0,1)),"std",rgb.std(),flush=True)
    if args.stop == len(PROMPTS)+1:
        for j in range(28):
            folder = out/"cal"/str(j)
            for i in range(4*len(PROMPTS)):
                if (folder/f"cal{i}.raw").stat().st_size!=4*2048*1536:
                    raise ValueError(f"bad block {j} input {i}")
            (folder/"ready").write_text("12\n")
    print("FP32 complete s",time.perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--lora",required=True)
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int,default=4)
    run(p.parse_args())
