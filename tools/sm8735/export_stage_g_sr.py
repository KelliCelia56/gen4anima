"""RealESRGAN_x4plus_anime_6B. Independent PyTorch CPU FP32 full-frame reference."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(5):
            setattr(self,f"conv{i+1}",nn.Conv2d(64+32*i,32 if i<4 else 64,3,padding=1))
    def forward(self,x):
        h=[x]
        for i in range(4):
            h.append(F.leaky_relu(getattr(self,f"conv{i+1}")(torch.cat(h,1),),.2))
        return x+.2*self.conv5(torch.cat(h,1))

class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1=Dense()
        self.rdb2=Dense()
        self.rdb3=Dense()
    def forward(self,x):
        return x+.2*self.rdb3(self.rdb2(self.rdb1(x)))

class Anime(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(*(RRDB() for _ in range(6)))
        for name in ("first","body","up1","up2","hr","last"):
            setattr(self,"conv_"+name,nn.Conv2d(3 if name=="first" else 64,3 if name=="last" else 64,3,padding=1))
    def forward(self,image):
        x=self.conv_first(image.permute(0,3,1,2))
        x=x+self.conv_body(self.body(x))
        for conv in (self.conv_up1,self.conv_up2):
            x=F.leaky_relu(conv(F.interpolate(x,scale_factor=2,mode="nearest")),.2)
        x=self.conv_last(F.leaky_relu(self.conv_hr(x),.2))
        return x.permute(0,2,3,1).contiguous()

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("model",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--reference",action="store_true")
    a=ap.parse_args()
    root=Path(__file__).resolve().parents[2]/"docs/sm8735/stage-d"
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(6)
    assert hashlib.sha256(a.model.read_bytes()).hexdigest()=="f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da"
    net=Anime().eval()
    net.load_state_dict(torch.load(a.model,map_location="cpu",weights_only=True)["params_ema"],strict=True)
    net.to(memory_format=torch.channels_last)
    rgb=np.asarray(Image.open(root/"turbo-v5.png").convert("RGB"))
    rgb.tofile(out/"input.rgb")
    if a.reference:
        # Halo exceeds the network's low-resolution receptive field.
        ref=np.zeros((3072,2048,3),np.float32)
        for y in range(0,768,128):
            for x in range(0,512,128):
                y0,x0=max(0,y-104),max(0,x-104)
                im=rgb[y0:y+232,x0:x+232]
                z=net(torch.from_numpy(im.astype(np.float32)/255)[None]).clamp(0,1)[0].numpy()
                i,j=(y-y0)*4,(x-x0)*4
                ref[y*4:y*4+512,x*4:x*4+512]=z[i:i+512,j:j+512]
            print("reference rows",y+128,flush=True)
        for scale,z in [(4,ref),(2,ref.reshape(1536,2,1024,2,3).mean((1,3)))]:
            Image.fromarray((z*255+.5).astype(np.uint8)).save(out/f"ref{scale}.png")
        return
    lines=[]
    for k,s in enumerate(("base-d","turbo-fp32","base-c")):
        im=np.asarray(Image.open(root/(s+".png")).convert("RGB"))
        for x,y in ((0,0),(160,256),(300,570)):
            name=f"cal{len(lines)}.raw"
            (im[y:y+128,x:x+128].astype(np.float32)/255).tofile(out/name)
            lines.append("rgb:="+name)
    (out/"calibration.txt").write_text("\n".join(lines)+"\n")
    torch.onnx.export(net,torch.zeros(1,128,128,3),str(out/"kup_anime_v73_t128.onnx"),dynamo=False,
                      opset_version=13,input_names=["rgb"],output_names=["sr"])
    print("exported NHWC 128x128 -> 512x512")

if __name__=="__main__":
    main()
