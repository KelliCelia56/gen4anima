"""SM8735 Qwen slices. FP32 oracle using the published BF16 weights, real tokenizer, right padding."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"export"))
import qwen3_torch as q
from export_te import Slice

SM = 512
from stage_g_prompts import prompts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--slices",type=int,nargs="+",default=[0])
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(6)
    a.out.mkdir(exist_ok=True,parents=True)
    tok=Tokenizer.from_file(str(a.models/"qwen-tokenizer.json"))
    t5=Tokenizer.from_file(str(a.models/"t5-tokenizer.json"))
    ids={k:tok.encode(v,add_special_tokens=False).ids for k,v in prompts().items()}
    for k,v in ids.items():
        print(k,len(v),"T5",len(t5.encode(prompts()[k]).ids),flush=True)
        assert len(t5.encode(prompts()[k]).ids)<=512 and 0<len(v)<=SM
        np.asarray(v,np.int32).tofile(a.out/(k+".ids"))
    assert 300<=len(ids["long"])<=400
    (a.out/"lengths.json").write_text(json.dumps({k:len(v) for k,v in ids.items()}))
    p=q.load(a.models/"qwen_3_06b_base.safetensors")
    emb=p["model.embed_tokens.weight"].half()
    assert tuple(emb.shape)==(151936,1024)
    if 0 in a.slices:
        emb.numpy().tofile(a.out/"te_embed.f16")
    c,s=q.rope_tables(SM)
    for part in a.slices:
        dest=a.out/("te%d"%part)
        dest.mkdir(exist_ok=True)
        m=Slice(p,part*7,part*7+7,SM).eval()
        raw=[]
        for name,tokens in ids.items():
            if not part:
                x=emb[tokens+[151643]*(SM-len(tokens))].float()
            else:
                x=torch.from_numpy(np.fromfile(a.out/f"te{part-1}"/(name+".ref"),np.float32).reshape(SM,1024))
            x.numpy().tofile(dest/(name+".raw"))
            if name not in ("long","alt"):
                raw.append("x:="+name+".raw")
            for i in range(part*7,part*7+7):
                x=q.layer(p,i,x,c,s)
            if part==3: x=q.rms(x,p["model.norm.weight"])
            x.numpy().tofile(dest/(name+".ref"))
        (dest/"calibration.txt").write_text("\n".join(raw)+"\n")
        torch.onnx.export(m,torch.zeros(1,SM,1024),str(dest/f"te{part}.onnx"),
                          input_names=["x"],output_names=["y"],opset_version=13,dynamo=False)
        print("exported",dest,flush=True)

if __name__=="__main__":
    main()
