"""Write a little-endian GGUF v3 Qwen3 encoder. The input embeddings are a separate mmap."""
from pathlib import Path
from safetensors import safe_open
import struct
import json
import sys
import numpy as np

def string(s):
    return struct.pack("<Q",len(s))+s.encode("ascii")

SUFFIX={"input_layernorm":"attn_norm","post_attention_layernorm":"ffn_norm",
        "self_attn.q_norm":"attn_q_norm","self_attn.k_norm":"attn_k_norm",
        "self_attn.q_proj":"attn_q","self_attn.k_proj":"attn_k","self_attn.v_proj":"attn_v",
        "self_attn.o_proj":"attn_output","mlp.gate_proj":"ffn_gate","mlp.up_proj":"ffn_up","mlp.down_proj":"ffn_down"}
def tensors():
    for i in range(28):
        for src,dst in SUFFIX.items():
            yield f"model.layers.{i}.{src}.weight", f"blk.{i}.{dst}.weight"
    yield "model.norm.weight","output_norm.weight"

def main():
    src,out=map(Path,sys.argv[1:])
    target=out/"qwen3-encoder-q8_0.gguf"
    meta={"general.architecture":"qwen3","general.name":"Anima Qwen3 encoder (external embedding)",
          "qwen3.block_count":28,"qwen3.embedding_length":1024,"qwen3.feed_forward_length":3072,
          "qwen3.attention.head_count":16,"qwen3.attention.head_count_kv":8,"qwen3.context_length":512}
    weights=src/"qwen_3_06b_base.safetensors"
    with weights.open("rb") as f, (out/"bf16.offsets").open("w") as offsets:
        size=struct.unpack("<Q",f.read(8))[0]
        header=json.loads(f.read(size))
        for key,name in tensors():
            item=header[key]
            if len(item["shape"])==2:
                assert item["dtype"]=="BF16"
                print(name,8+size+item["data_offsets"][0],file=offsets)
    with safe_open(weights,framework="pt") as f, target.open("wb") as w:
        w.write(struct.pack("<4sIQQ",b"GGUF",3,len(list(tensors())),len(meta)))
        for key,v in meta.items():
            w.write(string(key)+(struct.pack("<I",8)+string(v) if isinstance(v,str) else struct.pack("<II",4,v)))
        offset=0
        for key,name in tensors():
            shape=f.get_slice(key).get_shape()
            count=int(np.prod(shape))
            w.write(string(name)+struct.pack("<I",len(shape)))
            for n in reversed(shape): w.write(struct.pack("<Q",n))
            w.write(struct.pack("<IQ",0 if len(shape)==1 else 8,offset))
            offset+=count*4 if len(shape)==1 else count//32*34
            assert offset%32==0
        w.write(bytes((-w.tell())%32))
        start=w.tell()
        for key,name in tensors():
            x=f.get_tensor(key).float().numpy()
            if x.ndim==1:
                w.write(x.tobytes())
            else:
                x=x.reshape(-1,32)
                d=np.max(np.abs(x),axis=1)/127
                encoded=np.empty((len(x),34),np.uint8)
                encoded[:,:2]=d.astype("<f2").view(np.uint8).reshape(-1,2)
                encoded[:,2:]=np.rint(x/np.where(d>0,d,1)[:,None]).astype(np.int8).view(np.uint8)
                w.write(encoded.tobytes())
        assert w.tell()-start==offset
        print("GGUF v3 Q8_0",w.tell())

if __name__=="__main__":
    main()
