"""Verify unchanged Base tensors and independently recompute the final linear in FP64."""
import argparse
from hashlib import sha256
from pathlib import Path
import struct
import numpy as np
from lora_merge import read_meta, FINAL


def packed(path):
    with path.open("rb") as f:
        def integer():
            return struct.unpack("<I",f.read(4))[0]
        final = None
        digest = {}
        for _ in range(integer()):
            k = f.read(integer()).decode()
            n = integer()
            shape = struct.unpack(f"<{n}q", f.read(n*8))
            array = np.fromfile(f,"<f2",count=int(np.prod(shape))).reshape(shape)
            digest[k] = (shape,sha256(array).hexdigest())
            if k == "final_layer.linear.weight":
                final = array
        if f.read(1) or final is None:
            raise ValueError("invalid small.bin")
        return digest, final


def bf16(path,k):
    header,offset = read_meta(path)
    entry = header[k]
    if entry["dtype"] != "BF16":
        raise ValueError(entry)
    x = np.memmap(path,dtype="<u2",mode="r",offset=offset+entry["data_offsets"][0],
                  shape=tuple(entry["shape"]))
    return (x.astype("<u4") << 16).view("<f4").astype("f8")


def main():
    ap = argparse.ArgumentParser()
    for name in ("model","lora","base_small","turbo_small"):
        ap.add_argument(name,type=Path)
    args = ap.parse_args()
    base,old = packed(args.base_small)
    turbo,got = packed(args.turbo_small)
    diff = [k for k in base if base[k]!=turbo[k]]
    if base.keys()!=turbo.keys() or diff!=["final_layer.linear.weight"]:
        raise ValueError(diff)
    down,up,alpha = (bf16(args.lora,"lora_unet_final_layer_linear."+k)
                     for k in ("lora_down.weight","lora_up.weight","alpha"))
    ref = bf16(args.model,FINAL) + (up@down)*alpha.item()/down.shape[0]
    error = np.linalg.norm(got-ref)/np.linalg.norm(ref)
    print("packed",len(turbo),"changed",diff,"changed_values",np.count_nonzero(got!=old),
          "FP16 vs independent FP64 relL2",error,"maxabs",abs(got-ref).max())
    if not error<0.0005:
        raise ValueError("final layer mismatch")


if __name__=="__main__":
    main()
