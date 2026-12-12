"""Report float-domain decoder differences and save the direct RGB rendering for inspection."""
from pathlib import Path
import numpy as np
import sys
import re
from PIL import Image


def scores(a,b):
    e=a.astype("float64")-b.astype("float64")
    return -10*np.log10(np.mean(e*e)),np.mean(abs(e)),abs(e).max()


if __name__=="__main__":
    root=Path(sys.argv[1])
    names=["fox","boat","city","flower"]
    times=[]
    for i in [1,2]:
        text=(root/f"vae{i}.log").read_text()
        assert "setPowerConfig rc=0x0" in text and text.count("type=U16")==2
        r=re.findall(r"vaerun graphExecute rc=0x0 ms=([\d.]+) arm_in_ms=([\d.]+) arm_out_ms=([\d.]+)",text)
        assert len(r)==len(names) and "vaerun rc=0" in text
        times.append(np.array(r,dtype=float))
    ok=True
    for j,n in enumerate(names):
        def read(f):
            a=np.fromfile(root/n/f,"<f4").reshape(3,768,512).transpose(1,2,0)
            assert np.isfinite(a).all() and a.any()
            return a
        y=read("y1.raw")
        ref=read("vae_ref.bin")
        assert (root/n/"y1.raw").read_bytes()==(root/n/"y2.raw").read_bytes()
        psnr,mae,mx=scores(y,ref)
        display=scores(y.clip(0,1),ref.clip(0,1))
        cpu=re.search(r"decode_first_stage completed, taking ([\d.]+)s",(root/n/"sdcli.log").read_text())[1]
        ms=[t[j,0] for t in times]
        print(n, "CPU_s",cpu,"HTP_ms",*ms,"PSNR",psnr,"MAE",mae,"maxabs",mx,
              "clipped_PSNR",display[0],"RGB_bias",(y-ref).mean(axis=(0,1)),"identical=True")
        Image.fromarray(np.rint(y.clip(0,1)*255).astype("u1")).save(root/n/"npu.png")
        ok &= (psnr>=32 and max(ms)<1000)
    print("p50 graphExecute_ms",np.median(np.asarray(times)[:,:,0]),"p50 including conversions_ms",np.median(np.asarray(times).sum(axis=2)))
    if not ok:
        raise SystemExit(1)
