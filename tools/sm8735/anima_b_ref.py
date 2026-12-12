"""SM8735 Stage B: full-precision CPU sampling inputs and a held-out block-0 reference.

All 28 original layers run only on the CPU to advance Euler sampling. Only block 0
inputs/outputs are recorded. The QNN exporter has its own implementation of this block.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "export"))
import qwen3_torch as te

D, HEADS, HD, GH, GW = 2048, 16, 128, 48, 32
T = GH * GW
BASE = "anima-base-v1.0.safetensors"
LLM = "qwen_3_06b_base.safetensors"
PROMPT = "a red fox sitting under a pine tree, snow, soft sunlight, anime illustration"
HOLDOUT = "a small blue sailboat on a quiet lake at sunset, watercolor illustration"


def frequencies(pos, dim, base):
    return pos[:, None] * base ** (-torch.arange(0, dim, 2, dtype=torch.float64) / dim)


def image_rope():
    pos = torch.arange(T)
    theta = 10000 * 4 ** (42 / 40)
    phase = torch.cat([frequencies(torch.zeros(T), 44, 10000),
                       frequencies(pos // GW, 42, theta), frequencies(pos % GW, 42, theta)], -1)
    return phase.cos().float()[:, None, :], phase.sin().float()[:, None, :]


def rotate(x, tables):
    a, b = x.chunk(2, -1)
    c, s = tables
    return torch.cat((a*c - b*s, b*c + a*s), -1)


def norm(x, gain):
    return F.rms_norm(x, (x.size(-1),), gain, eps=1e-6)


def attention(q, k, v):
    # [tokens, heads, dim] -> [1, heads, tokens, dim]
    a = F.scaled_dot_product_attention(*(t.transpose(0, 1)[None] for t in (q, k, v)))
    return a[0].transpose(0, 1).reshape(q.shape[0], -1)


class Weights:
    """Convert one matrix at a time to FP32 and keep the original BF16 file mapped."""
    def __init__(self, stream, prefix=""):
        self.stream, self.prefix = stream, prefix

    def __getitem__(self, name):
        return self.stream.get_tensor(self.prefix + name).float()

    def linear(self, x, name, bias=False):
        return F.linear(x, self[name + ".weight"], self[name + ".bias"] if bias else None)

    def mod(self, emb, lora, name, chunks):
        h = self.linear(F.silu(emb), name + ".1")
        return (self.linear(h, name + ".2") + lora[:, :chunks*D]).chunk(chunks, -1)


def text_hidden(models, tokens):
    with safe_open(models / LLM, framework="pt") as f:
        p = Weights(f)
        x = f.get_tensor("model.embed_tokens.weight")[tokens].float()
        c, s = te.rope_tables(len(tokens))
        for i in range(te.NL):
            x = te.layer(p, i, x, c, s)
        return te.rms(x, p["model.norm.weight"])


def context(models, f, prompt):
    q = Tokenizer.from_file(str(models / "qwen-tokenizer.json")).encode(prompt, add_special_tokens=False).ids
    ids = Tokenizer.from_file(str(models / "t5-tokenizer.json")).encode(prompt).ids
    if not q or not ids or ids[-1] != 1 or len(ids) > 512:
        raise ValueError("Expected a non-empty prompt and T5 EOS")
    print("prompt", prompt, "Qwen", q, "T5", ids, flush=True)
    hidden = text_hidden(models, q)
    p = Weights(f, "net.llm_adapter.")
    x = f.get_tensor("net.llm_adapter.embed.weight")[ids].float()

    def tables(n):
        a = frequencies(torch.arange(n), 64, 10000)
        return a.cos().float()[:, None], a.sin().float()[:, None]

    qt, kt = tables(len(ids)), tables(len(q))
    for i in range(6):
        b = f"blocks.{i}."
        for site in ("self_attn", "cross_attn"):
            a = b + site + "."
            h = norm(x, p[b+"norm_"+site+".weight"])
            kv = h if site == "self_attn" else hidden
            qh = p.linear(h, a+"q_proj").reshape(-1, 16, 64)
            kh = p.linear(kv, a+"k_proj").reshape(-1, 16, 64)
            vh = p.linear(kv, a+"v_proj").reshape(-1, 16, 64)
            qh = rotate(norm(qh, p[a+"q_norm.weight"]), qt)
            kh = rotate(norm(kh, p[a+"k_norm.weight"]), qt if site == "self_attn" else kt)
            x = x + p.linear(attention(qh, kh, vh), a+"o_proj")
        h = norm(x, p[b+"norm_mlp.weight"])
        x = x + p.linear(F.gelu(p.linear(h, b+"mlp.0", True)), b+"mlp.2", True)
    h = norm(p.linear(x, "out_proj", True), p["norm.weight"])
    # Plain prompts have unit T5 weights.
    return F.pad(h, (0, 0, 0, 512-len(ids)))


def prelude(f, latent, sigma):
    p = Weights(f, "net.")
    a = sigma * torch.exp(-math.log(10000) * torch.arange(D//2) / (D//2))
    tp = torch.cat([a.cos(), a.sin()])[None]
    emb = norm(tp, p["t_embedding_norm.weight"])
    lora = p.linear(F.silu(p.linear(tp, "t_embedder.1.linear_1")), "t_embedder.1.linear_2")
    patch = F.pad(latent, (0, 0, 0, 0, 0, 1)).reshape(17, GH, 2, GW, 2)
    x = p.linear(patch.permute(1, 3, 0, 2, 4).reshape(T, 68), "x_embedder.proj.1")
    return x, emb, lora


def block(f, i, x, emb, lora, ctx, rope):
    p = Weights(f, f"net.blocks.{i}.")
    for site in ("self_attn", "cross_attn", "mlp"):
        shift, scale, gate = p.mod(emb, lora, "adaln_modulation_"+site, 3)
        h = F.layer_norm(x, (D,), eps=1e-6) * (1+scale) + shift
        if site == "mlp":
            out = p.linear(F.gelu(p.linear(h, "mlp.layer1")), "mlp.layer2")
        else:
            kv = h if site == "self_attn" else ctx
            q = p.linear(h, site+".q_proj").reshape(-1, HEADS, HD)
            k = p.linear(kv, site+".k_proj").reshape(-1, HEADS, HD)
            v = p.linear(kv, site+".v_proj").reshape(-1, HEADS, HD)
            q = norm(q, p[site+".q_norm.weight"])
            k = norm(k, p[site+".k_norm.weight"])
            if site == "self_attn":
                q, k = rotate(q, rope), rotate(k, rope)
            out = p.linear(attention(q, k, v), site+".output_proj")
        x = x + gate*out
    return x


def velocity(f, x, emb, lora):
    p = Weights(f, "net.final_layer.")
    shift, scale = p.mod(emb, lora, "adaln_modulation", 2)
    y = p.linear(F.layer_norm(x, (D,), eps=1e-6) * (1+scale) + shift, "linear")
    return y.reshape(GH, GW, 2, 2, 16).permute(4, 0, 2, 1, 3).reshape(16, 2*GH, 2*GW)


def dump(folder, x, emb, lora, ctx, ref):
    folder.mkdir(exist_ok=True, parents=True)
    for key, val in dict(x=x.T, emb=emb, lora=lora, ctx=ctx.T, ref=ref.T).items():
        if not torch.isfinite(val).all() or not val.any():
            raise ValueError(f"invalid {key}")
        val.contiguous().numpy().tofile(folder / (key + ".raw"))


@torch.inference_mode()
def sample(models, out, steps, seed, prompt, label, first_only):
    start = time.perf_counter()
    sigmas = [3*s/(1+2*s) for s in torch.linspace(1, .001, steps, dtype=torch.float64).tolist()]
    latent = torch.randn((16, 2*GH, 2*GW), generator=torch.Generator().manual_seed(seed))
    rope = image_rope()
    with safe_open(models/BASE, framework="pt") as f:
        ctx = context(models, f, prompt)
        print(f"TE+adapter {time.perf_counter()-start:.3f}s ctx_norm={ctx.norm():.6f}", flush=True)
        for i, sigma in enumerate(sigmas):
            x, emb, lora = prelude(f, latent, sigma)
            y = block(f, 0, x, emb, lora, ctx, rope)
            folder = out / (label+str(i))
            dump(folder, x, emb, lora, ctx, y)
            (folder/"input.json").write_text(json.dumps(dict(prompt=prompt, seed=seed, sigma=sigma,
                step=i, steps=steps, cfg=1, width=512, height=768, turbo=False), indent=2))
            print(f"{folder.name} sigma={sigma:.8f} delta_norm={(y-x).norm():.6g} "
                  f"elapsed={time.perf_counter()-start:.3f}s", flush=True)
            if first_only or i == steps-1:
                break
            for j in range(1, 28):
                y = block(f, j, y, emb, lora, ctx, rope)
                if j % 7 == 0:
                    print(f"CPU Euler step={i} layer={j} elapsed={time.perf_counter()-start:.3f}s", flush=True)
            latent = latent + (sigmas[i+1]-sigma) * velocity(f, y, emb, lora)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--steps", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    print("torch", torch.__version__, "threads", torch.get_num_threads(), flush=True)
    sample(args.models, args.out, args.steps, 24680, HOLDOUT, "hold", True)
    sample(args.models, args.out, args.steps, 12345, PROMPT, "cal", False)
    print("CPU reference complete", flush=True)
