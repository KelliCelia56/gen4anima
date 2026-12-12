"""Export the original static decoder and check ONNX CPU on the captured Stage C latent."""
import argparse
from pathlib import Path
import sys
import os
import time
import numpy as np
import torch
import onnx
import onnxruntime as ort

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("models",type=Path)
    ap.add_argument("work",type=Path)
    args=ap.parse_args()
    os.environ["MODELS"]=str(args.models.resolve())
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"export"))
    from export_vae import Dec
    from taehv_torch import decode,load
    torch.set_num_threads(5)
    start=time.perf_counter()
    z=torch.from_numpy(np.fromfile(args.work/"fox/z.bin","<f4").reshape(1,16,96,64))
    path=args.work/"vae.onnx"
    m=Dec().eval()
    torch.onnx.export(m,z,str(path),input_names=["z"],output_names=["img"],opset_version=13,
                      dynamo=False,do_constant_folding=True)
    onnx.checker.check_model(str(path))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    sess=ort.InferenceSession(str(path),opt,providers=["CPUExecutionProvider"])
    assert sess.get_inputs()[0].shape==[1,16,96,64] and sess.get_outputs()[0].shape==[1,3,768,512]
    print("exported",path.stat().st_size,"bytes",time.perf_counter()-start,flush=True)
    ref=decode(load(),z).numpy()
    ref.tofile(args.work/"fox/torch.raw")
    for name,y in (("static",m(z).numpy()),("ort",sess.run(None,{"z":z.numpy()})[0]),
                   ("phone_cpu",np.fromfile(args.work/"fox/vae_ref.bin","<f4").reshape(ref.shape))):
        assert np.isfinite(y).all() and y.any()
        rel=np.linalg.norm(y-ref)/np.linalg.norm(ref)
        print(name,"relL2",rel,"maxabs",abs(y-ref).max(),"mae",abs(y-ref).mean(),
              "range",y.min(),y.max(),"elapsed",time.perf_counter()-start,flush=True)
        if name!="phone_cpu" and rel>1.e-4:
            raise ValueError("ONNX or static mismatch")

if __name__=="__main__":
    main()
