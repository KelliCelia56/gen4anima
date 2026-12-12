"""Packs the non-block weights (x_embedder, timestep MLPs, LLM adapter, final layer) of the DiT into a flat fp16 file for animad.
usage: python extract_small.py MODEL.safetensors small.bin     (format: u32 count; per tensor u32 namelen,name,u32 ndim,i64 dims[],fp16 data)"""
import argparse, struct, sys, json, numpy as np
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("src")
parser.add_argument("dst")
parser.add_argument("--lora", help="safetensors path[:strength]")
args = parser.parse_args()
src, dst = args.src, args.dst
merge = None
if args.lora:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools/sm8735"))
    from lora_merge import Merge
    merge = Merge(src, args.lora)
f = open(src, "rb"); n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n
keep = [k for k in hdr if k != "__metadata__" and "blocks." not in k.replace("llm_adapter.blocks.", "")]
out = open(dst, "wb"); out.write(struct.pack("<I", len(keep)))
for k in keep:
    m = hdr[k]; assert m["dtype"] in ("F16", "BF16"), (k, m["dtype"])
    f.seek(base + m["data_offsets"][0]); data = f.read(m["data_offsets"][1] - m["data_offsets"][0])
    if m["dtype"] == "BF16" or (merge and k in merge.groups):
        fp32 = ((np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4")
                if m["dtype"]=="BF16" else np.frombuffer(data, "<f2").astype("<f4"))
        if merge and k in merge.groups:
            fp32 = merge.apply(k, fp32.reshape(m["shape"]))
        with np.errstate(over="raise", invalid="raise"):
            data = fp32.astype("<f2").tobytes()
    name = k[4:] if k.startswith("net.") else k
    out.write(struct.pack("<I", len(name)) + name.encode() + struct.pack("<I", len(m["shape"])) + struct.pack(f"<{len(m['shape'])}q", *m["shape"]) + data)
    print(name, m["shape"])
out.close()
f.close()
if merge:
    merge.audit(lambda k: not k.startswith("net.blocks."))
