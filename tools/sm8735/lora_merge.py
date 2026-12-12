"""Fail-closed Anima LoRA mapping shared by the FP32 oracle, ONNX exporter and small.bin."""
from collections import defaultdict
from pathlib import Path
import json
import math
import numpy as np

V5 = "anima_turbo_4step_v5.safetensors"
FINAL = "net.final_layer.linear.weight"


def parse_spec(value):
    path, sep, weight = value.rpartition(":")
    if sep and not (len(path) == 1 and path.isalpha()):
        return Path(path), float(weight)
    return Path(value), 1.0


def read_meta(path):
    with Path(path).open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n < 100_000_000:
            raise ValueError("invalid safetensors header length")
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, n + 8


class Merge:
    def __init__(self, model, spec):
        self.path, self.strength = parse_spec(spec)
        if not math.isfinite(self.strength):
            raise ValueError("non-finite LoRA strength")
        base, _ = read_meta(model)
        self.header, self.offset = read_meta(self.path)
        aliases = {}
        for k in base:
            if not k.endswith(".weight"):
                continue
            stem = k.removesuffix(".weight").removeprefix("net.")
            for name in ("lora_unet_"+stem.replace(".", "_"), "diffusion_model."+stem,
                         "diffusion_model.net."+stem, "net."+stem, stem):
                if aliases.setdefault(name, k) != k:
                    raise ValueError(f"ambiguous target {name}")
        groups = defaultdict(dict)
        bad = []
        suffixes = {".lora_down.weight":"a", ".lora_up.weight":"b", ".alpha":"alpha",
                    ".lora_A.weight":"a", ".lora_B.weight":"b"}
        for name in self.header:
            suffix = next((s for s in suffixes if name.endswith(s)), None)
            k = aliases.get(name[:-len(suffix)]) if suffix else None
            if not k or suffixes[suffix] in groups[k]:
                bad.append(name)
                continue
            groups[k][suffixes[suffix]] = name
        self.groups, self.used = dict(groups), set()
        print(f"LoRA tensors={len(self.header)} matched={sum(map(len,groups.values()))} "
              f"targets={len(groups)} strength={self.strength} final_linear={FINAL in groups}",flush=True)
        if bad or not groups:
            raise ValueError(f"Unmapped or duplicate LoRA weights: {bad}")
        self.v5 = self.path.name == V5
        if self.v5 and (Path(model).name != "anima-base-v1.0.safetensors" or
                        self.strength != 1.0 or len(self.header)!=1347 or len(groups)!=449 or FINAL not in groups):
            raise ValueError("v5 requires Anima Base v1.0, strength 1.0, 449 matrices including final_layer.linear")
        for k, g in groups.items():
            if not {"a", "b"} <= g.keys():
                raise ValueError(f"missing LoRA pair for {k}")
            def shape(role):
                dims = self.header[g[role]]["shape"]
                if len(dims)<2 or any(x!=1 for x in dims[2:]):
                    raise ValueError(f"expected linear or 1x1 weights for {k}")
                return dims[:2]
            (r, i), (o, r2) = shape("a"), shape("b")
            if r==0 or r!=r2 or [o,i]!=base[k]["shape"]:
                raise ValueError(f"LoRA shape mismatch {k}")
        self.data = np.memmap(self.path, mode="r", dtype="u1")

    def tensor(self, name):
        s = self.header[name]
        dtype = dict(BF16="<u2", F16="<f2", F32="<f4")[s["dtype"]]
        a, b = s["data_offsets"]
        x = self.data[self.offset+a:self.offset+b].view(dtype).reshape(s["shape"])
        if s["dtype"]=="BF16":
            return (x.astype("<u4") << 16).view("<f4")
        return x.astype("<f4")

    def factors(self, key):
        g = self.groups[key]
        a, b = (self.tensor(g[role]) for role in ("a", "b"))
        rank = a.shape[0]
        alpha = self.tensor(g["alpha"]).item() if "alpha" in g else rank
        if not math.isfinite(alpha):
            raise ValueError(f"invalid alpha {key}")
        self.used.add(key)
        return b.reshape(-1,rank), a.reshape(rank,-1), self.strength * alpha/rank

    def apply(self, key, weight):
        if key not in self.groups:
            return weight
        b,a,scale = self.factors(key)
        result = weight + (b @ a) * np.float32(scale)
        if not np.isfinite(result).all():
            raise ValueError(f"non-finite result {key}")
        return result

    def audit(self, scope=lambda k: True):
        wanted = {key for key in self.groups if scope(key)}
        if self.used != wanted:
            raise ValueError(f"missing or unexpected LoRA targets {sorted(wanted ^ self.used)}")
        n = sum(len(self.groups[k]) for k in self.used)
        print(f"LoRA fused_in_scope={n}/{sum(len(self.groups[k]) for k in wanted)} "
              f"total={len(self.header)} final_layer.linear={FINAL in self.used}",flush=True)


class TorchWeights:
    def __init__(self, stream, merge):
        self.stream, self.merge = stream, merge

    def get_tensor(self, key):
        import torch
        w = self.stream.get_tensor(key)
        if key not in self.merge.groups:
            return w
        b,a,scale = self.merge.factors(key)
        return torch.addmm(w.float(), torch.from_numpy(b), torch.from_numpy(a), alpha=scale)
