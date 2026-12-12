"""Build one static standard ONNX Anima block for the 512x768 chainrun ABI."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

D, N, H, W, HD = 2048, 16, 48, 32, 128
SHAPES = {"x": [1, D, H, W], "emb": [1, D, 1, 1],
          "lora": [1, 3*D, 1, 1], "ctx": [1, 1024, 1, 512]}


class Block:
    def __init__(self, path, index=0, lora=None):
        if not 0 <= index < 28:
            raise ValueError(index)
        self.index = index
        self.path = path
        self.merge = None
        if lora:
            from lora_merge import Merge
            self.merge = Merge(path, lora)
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            self.header = json.loads(f.read(n))
            self.base = 8+n
        self.model = onnx.ModelProto()
        self.model.ir_version = 8
        self.model.opset_import.add(domain="", version=17)
        self.g = self.model.graph
        self.g.name = f"blk{index}"
        for name, shape in SHAPES.items():
            self.g.input.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
        self.g.output.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, SHAPES["x"]))
        self.const("one", 1.)
        self.const("epsilon", 1e-6)
        self.const("sqrt_d_inv", 1/math.sqrt(HD))
        self.const("sqrt2", math.sqrt(2))
        self.const("half", .5)
        # Split-half rotation. t=0 occupies 22 frequencies. The two spatial axes
        # occupy 21 each. Keep the phases independent of the torch oracle.
        coords = np.indices((H, W)).reshape(2, -1).T
        theta = 10000 * 4**(42/40)
        angles = np.zeros((H*W, HD//2), dtype=np.float64)
        angles[:, 22:] = (coords[:, :, None] / theta**(np.arange(21) / 21)).reshape(H*W, 42)
        self.const("cos", np.cos(angles)[None, :, None, :])
        self.const("sin", np.sin(angles)[None, :, None, :])

    def const(self, name, value, dtype=np.float32):
        self.g.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def weight(self, name, conv=False):
        key = f"net.blocks.{self.index}."+name+".weight"
        spec = self.header[key]
        if spec["dtype"] != "BF16":
            raise ValueError("Expected original BF16 Anima weights")
        raw = np.memmap(self.path, dtype="<u2", mode="r", shape=tuple(spec["shape"]),
                        offset=self.base + spec["data_offsets"][0])
        data = (raw.astype("<u4") << 16).view("<f4")
        if self.merge:
            data = self.merge.apply(key, data)
        if conv:
            data = data[:, :, None, None]
        return self.const("w_"+name, data)

    def op(self, kind, *inputs, out=None, **attrs):
        name = out or f"{kind}_{len(self.g.node)}"
        self.g.node.append(helper.make_node(kind, inputs, [name], name=name, **attrs))
        return name

    def split(self, x, axis, n):
        name = f"Split_{len(self.g.node)}"
        parts = [name+"_"+str(i) for i in range(n)]
        self.g.node.append(helper.make_node("Split", [x], parts, name=name, axis=axis))
        return parts

    def conv(self, x, key):
        return self.op("Conv", x, self.weight(key, True), kernel_shape=[1, 1])

    def reshape(self, x, shape):
        dims = self.const("shape_"+str(len(self.g.node)), shape, np.int64)
        return self.op("Reshape", x, dims)

    def permute(self, x, *perm):
        return self.op("Transpose", x, perm=list(perm))

    def projection(self, x, site, role):
        op = self.op
        n = 512 if site == "cross_attn" and role != "q" else H*W
        t = self.conv(x, site+"."+role+"_proj")
        t = self.reshape(self.permute(t, 0, 2, 3, 1), [1, n, N, HD])
        if role == "v":
            return self.permute(t, 0, 2, 1, 3)
        mean = op("ReduceMean", op("Mul", t, t), axes=[-1], keepdims=1)
        t = op("Div", t, op("Sqrt", op("Add", mean, "epsilon")))
        t = op("Mul", t, self.weight(site+"."+role+"_norm"))
        if role == "q":
            t = op("Mul", t, "sqrt_d_inv")
        if site == "self_attn":
            a, b = self.split(t, 3, 2)
            left = op("Sub", op("Mul", a, "cos"), op("Mul", b, "sin"))
            right = op("Add", op("Mul", b, "cos"), op("Mul", a, "sin"))
            t = op("Concat", left, right, axis=3)
        return self.permute(t, 0, 2, 3, 1) if role == "k" else self.permute(t, 0, 2, 1, 3)

    def build(self):
        op = self.op
        x = "x"
        silu = op("Mul", "emb", op("Sigmoid", "emb"))
        self.const("ln_gain", np.ones(D))
        self.const("ln_bias", np.zeros(D))
        for site in ("self_attn", "cross_attn", "mlp"):
            prefix = "adaln_modulation_"+site
            mod = self.conv(self.conv(silu, prefix+".1"), prefix+".2")
            shift, scale, gate = self.split(op("Add", mod, "lora"), 1, 3)
            z = op("LayerNormalization", self.permute(x, 0, 2, 3, 1),
                   "ln_gain", "ln_bias", axis=-1, epsilon=1e-6)
            z = op("Add", op("Mul", self.permute(z, 0, 3, 1, 2), op("Add", scale, "one")), shift)
            if site == "mlp":
                z = self.conv(z, "mlp.layer1")
                gelu = op("Mul", op("Mul", z, "half"), op("Add", op("Erf", op("Div", z, "sqrt2")), "one"))
                y = self.conv(gelu, "mlp.layer2")
            else:
                kv = z if site == "self_attn" else "ctx"
                q = self.projection(z, site, "q")
                k = self.projection(kv, site, "k")
                v = self.projection(kv, site, "v")
                scores = op("Softmax", op("MatMul", q, k), axis=-1)
                y = self.permute(op("MatMul", scores, v), 0, 2, 1, 3)
                y = self.reshape(y, [1, H, W, D])
                y = self.conv(self.permute(y, 0, 3, 1, 2), site+".output_proj")
            x = op("Add", x, op("Mul", gate, y), out="y" if site == "mlp" else None)
        if self.merge:
            self.merge.audit(lambda k: k.startswith(f"net.blocks.{self.index}."))
        return self.model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--lora", help="safetensors path[:strength]")
    args = ap.parse_args()
    start = time.perf_counter()
    model = Block(args.model, args.index, args.lora).build()
    args.dst.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.dst.with_suffix(".tmp.onnx")
    onnx.save(model, tmp)
    print("opset", model.opset_import[0].version, "nodes", len(model.graph.node),
          "domains", sorted(set(n.domain for n in model.graph.node)), flush=True)
    del model
    onnx.checker.check_model(str(tmp))
    tmp.replace(args.dst)
    print("check OK", args.dst.stat().st_size, "bytes", time.perf_counter()-start, "s")
