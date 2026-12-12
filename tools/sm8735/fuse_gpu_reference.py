"""Streaming offline v5 control for Stage E. Never replaces the source or the APK's assets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lora_merge import Merge, V5, read_meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    base = args.models / "Anima-base-v1.0/anima-base-v1.0.safetensors"
    merge = Merge(base, str(args.models / "LoRAs" / V5))
    header, start = read_meta(base)
    order = sorted(header, key=lambda k: header[k]["data_offsets"][0])
    if len(order) != 685 or any(h["dtype"] != "BF16" for h in header.values()):
        raise ValueError("Expected all 685 Anima Base v1.0 BF16 tensors")
    # Same width. Keep offsets, fuse in FP32 and cast exactly once to F16.
    for item in header.values():
        item["dtype"] = "F16"
    data = json.dumps(header, separators=(",", ":")).encode("utf-8")
    data += b" " * (-len(data) % 8)
    with base.open("rb") as src, args.output.open("xb") as out:
        out.write(len(data).to_bytes(8, "little"))
        out.write(data)
        for key in order:
            h = header[key]
            lo, hi = h["data_offsets"]
            if out.tell() != 8 + len(data) + lo:
                raise ValueError("non-contiguous base weights")
            src.seek(start + lo)
            bits = np.fromfile(src, "<u2", (hi - lo) // 2).reshape(h["shape"])
            base_f32 = (bits.astype("<u4") << 16).view("<f4")
            fused = merge.apply(key, base_f32).astype("<f2")
            if not np.isfinite(fused).all():
                raise ValueError(f"non-finite F16 result in {key}")
            fused.tofile(out)
        merge.audit()
    with args.output.open("rb") as f:
        print("sha256", hashlib.file_digest(f, "sha256").hexdigest(), args.output.stat().st_size)


if __name__ == "__main__":
    main()
